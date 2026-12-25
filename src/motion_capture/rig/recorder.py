"""Compressed-stream recorders.

Decoding MJPEG to BGR during capture costs about two cores per 1920x1200 @ 60
stream; copying the compressed stream to disk costs almost nothing (measured:
60 fps, 11.2 MB/s per camera). A recorder therefore owns the camera for the
duration of a recording — Windows grants one process exclusive access — so a
session either *observes* through :mod:`.sources` or *records* through this
module, never both on the same camera at once.

Timing lesson from the rig: a DirectShow device takes one to two seconds to
open inside ffmpeg, and stopping recorders one after another lets the last
one run longest. :func:`record_all` therefore starts every recorder, waits a
warm-up before the duration clock starts, and stops all of them together —
signal first, then reap — so the views cover the same interval as closely as
the hardware allows. The bundle still probes what actually landed on disk.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.shared.python.core.contracts import StateError, require
from src.shared.python.core.process_safety import managed_popen
from src.shared.python.logging_pkg.logging_config import get_logger

from .plan import CaptureMode, RigPlan

logger = get_logger(__name__)

STDERR_TAIL_CHARS = 600
STREAMING_BYTES = 4096  # more than a container header: frames are flowing
WARMUP_POLL_S = 0.25
DEFAULT_WARMUP_S = 2.0


@dataclass(frozen=True)
class RecordingResult:
    """Outcome of one camera's recording."""

    identity: str
    path: Path
    returncode: int | None
    bytes_written: int
    stderr_tail: str = ""  # last lines ffmpeg printed; the reason when it failed
    wall_s: float | None = None  # start() to stop() on the host clock

    @property
    def ok(self) -> bool:
        """Whether the recorder exited cleanly after writing some bytes."""
        return self.returncode == 0 and self.bytes_written > 0


class Recorder(Protocol):
    """Start / signal / stop lifecycle of one camera recording."""

    def bytes_written(self) -> int:
        """Bytes on disk so far (0 until the device delivers frames)."""

    def start(
        self,
        identity: str,
        device_ref: str,
        mode: CaptureMode,
        path: Path,
        *,
        live_preview: Path | None = None,
    ) -> None:
        """Open the device and begin writing the take to ``path``."""

    def signal_stop(self) -> None:
        """Ask the recorder to finish; returns immediately."""

    def stop(self) -> RecordingResult:
        """Wait for the recorder to finish and report."""


def require_pnp_instance_id(camera_instance_id: str) -> None:
    """The rig addresses cameras by PnP instance id (``USB\\VID_...\\6&...``).

    Never by a bare name or index: three identically named units must stay
    unambiguous. Raises ``ValueError`` (contract) for anything else.
    """
    require(
        "\\" in camera_instance_id, "expected a PnP instance id", camera_instance_id
    )


def dshow_device_ref(camera_instance_id: str) -> str:
    """DirectShow device path for a PnP camera instance id.

    ``USB\\VID_32E4&PID_5234&MI_00\\6&FADBF3B&0&0000`` becomes
    ``@device_pnp_\\\\?\\usb#vid_32e4&pid_5234&mi_00#6&fadbf3b&0&0000#{...}\\global``
    — the inverse of :func:`.topology.parse_dshow_listing`. The mapping is the
    shared camera layer's (Tools ``shared.python.camera``, ported from here and
    pinned there, #10204); this entry point adds the rig's stricter precondition.
    """
    # Resolved on call, not at import: the shared package is a
    # ``sidekick.lab.mocap`` consumer, which the root test process keeps
    # unresolvable by design (tests/conftest.py caches UpstreamDrift's own
    # Sidekick first); the launcher bootstrap serves it from the pinned tree.
    from shared.python.camera import dshow_device_ref as shared_dshow_device_ref

    require_pnp_instance_id(camera_instance_id)
    return shared_dshow_device_ref(camera_instance_id)


LIVE_PREVIEW_WIDTH = 480
LIVE_PREVIEW_FPS = 8
LIVE_PREVIEW_LOWRES = 2  # MJPEG decodes at 1/4 size: the copy is never starved
LIVE_RTBUFSIZE = "256M"  # absorbs decode jitter so no packet is dropped


@dataclass(frozen=True)
class LiveOptions:
    """What a take exposes while it runs: snapshots per view and an early stop.

    ``live_preview_dir/<view>.jpg`` is rewritten at a few frames per second
    by the recorder itself (the device cannot be opened twice), so a GUI
    keeps showing the cameras during the take. ``stop_file`` ends the take
    early the moment it appears; the recorder deletes it afterwards.
    """

    live_preview_dir: Path | None = None
    stop_file: Path | None = None

    def preview_path(self, view: str) -> Path | None:
        """Snapshot path for ``view``, or None when no preview dir is set."""
        if self.live_preview_dir is None:
            return None
        return self.live_preview_dir / f"{view}.jpg"


def ffmpeg_stream_copy_args(
    ffmpeg_exe: str,
    device_ref: str,
    mode: CaptureMode,
    path: Path,
    *,
    live_preview: Path | None = None,
) -> list[str]:
    """ffmpeg command that copies the camera's compressed stream to ``path``.

    With ``live_preview`` the same process also decodes the stream at reduced
    resolution (``-lowres``) and keeps rewriting that JPEG (480 wide, 8 fps,
    atomic) for a live view; a large real-time buffer keeps the stream copy
    lossless while the decoder works.
    """
    codec = "mjpeg" if mode.fourcc == "MJPG" else mode.fourcc.lower()
    outputs: list[str]
    live_input: list[str] = []
    if live_preview is None:
        outputs = ["-c:v", "copy", "-y", str(path)]
    else:
        live_input = [
            "-rtbufsize",
            LIVE_RTBUFSIZE,
            "-lowres:v",
            str(LIVE_PREVIEW_LOWRES),
        ]
        outputs = [
            "-map",
            "0:v",
            "-c:v",
            "copy",
            "-y",
            str(path),
            "-map",
            "0:v",
            "-vf",
            f"fps={LIVE_PREVIEW_FPS},scale={LIVE_PREVIEW_WIDTH}:-2",
            "-update",
            "1",
            "-atomic_writing",
            "1",
            "-f",
            "image2",
            "-y",
            str(live_preview),
        ]
    return [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "dshow",
        "-vcodec",
        codec,
        "-video_size",
        f"{mode.width}x{mode.height}",
        "-framerate",
        str(mode.fps),
        *live_input,
        "-i",
        f"video={device_ref}",
        *outputs,
    ]


class NullRecorder:
    """Records nothing; useful for dry runs and tests."""

    def bytes_written(self) -> int:
        """Nothing is ever written, so this is always 0."""
        return 0

    def __init__(self) -> None:
        self._identity: str | None = None
        self._path: Path | None = None
        self.live_preview: Path | None = None
        self.signalled = False

    def start(
        self,
        identity: str,
        device_ref: str,
        mode: CaptureMode,
        path: Path,
        *,
        live_preview: Path | None = None,
    ) -> None:
        """Remember the take this recorder pretends to write."""
        self._identity, self._path = identity, path
        self.live_preview = live_preview

    def signal_stop(self) -> None:
        """Mark the take as asked to stop."""
        self.signalled = True

    def stop(self) -> RecordingResult:
        """Report an empty take; refuses to run before ``start``."""
        if self._identity is None or self._path is None:
            raise StateError("stop() before start()")
        result = RecordingResult(self._identity, self._path, 0, 0)
        self._identity = self._path = None
        return result


class FfmpegStreamCopyRecorder:
    """Stream-copies one DirectShow camera with the bundled imageio-ffmpeg binary."""

    def __init__(
        self, ffmpeg_exe: str | None = None, *, stop_timeout_s: float = 10.0
    ) -> None:
        require(stop_timeout_s > 0, "stop_timeout_s must be positive", stop_timeout_s)
        self._ffmpeg = ffmpeg_exe
        self._stop_timeout = stop_timeout_s
        self._stack: ExitStack | None = None
        self._proc: Any = None
        self._identity: str | None = None
        self._path: Path | None = None
        self._signalled = False

    def _exe(self) -> str:
        if self._ffmpeg is None:
            import imageio_ffmpeg

            self._ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        return self._ffmpeg

    def start(
        self,
        identity: str,
        device_ref: str,
        mode: CaptureMode,
        path: Path,
        *,
        live_preview: Path | None = None,
    ) -> None:
        """Spawn ffmpeg for one take; refuses to start twice."""
        import subprocess

        if self._stack is not None:
            raise StateError(f"recorder already running for {self._identity}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if live_preview is not None:
            live_preview.parent.mkdir(parents=True, exist_ok=True)
        args = ffmpeg_stream_copy_args(
            self._exe(), device_ref, mode, path, live_preview=live_preview
        )
        stack = ExitStack()
        self._proc = stack.enter_context(
            managed_popen(
                args,
                timeout=self._stop_timeout,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
        self._stack, self._identity, self._path = stack, identity, path
        self._signalled = False
        self._started = time.perf_counter()
        logger.info("recording %s -> %s", identity, path)

    def signal_stop(self) -> None:
        """Send ffmpeg its graceful quit key once; later calls are no-ops."""
        proc = self._proc
        if self._signalled or proc is None or proc.stdin is None:
            return
        self._signalled = True
        try:
            proc.stdin.write("q\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            logger.warning("ffmpeg stdin already closed for %s", self._identity)

    def _drain_stderr(self) -> str:
        """Collect ffmpeg's stderr while waiting for it to exit (bounded)."""
        import subprocess

        proc = self._proc
        if proc is None:
            return ""
        try:
            _out, err = proc.communicate(timeout=self._stop_timeout)
        except subprocess.TimeoutExpired:
            return "ffmpeg did not exit within stop_timeout"
        return (err or "")[-STDERR_TAIL_CHARS:].strip()

    def bytes_written(self) -> int:
        """Size of the take file on disk so far, or 0 before it exists."""
        path = self._path
        return path.stat().st_size if path is not None and path.exists() else 0

    def stop(self) -> RecordingResult:
        """Stop ffmpeg, reap it and report what landed on disk."""
        if self._stack is None or self._identity is None or self._path is None:
            raise StateError("stop() before start()")
        self.signal_stop()
        tail = self._drain_stderr()
        self._stack.close()  # waits up to stop_timeout, then terminates
        size = self._path.stat().st_size if self._path.exists() else 0
        wall = time.perf_counter() - self._started
        result = RecordingResult(
            self._identity, self._path, self._proc.returncode, size, tail, wall
        )
        self._stack = self._proc = self._identity = self._path = None
        return result


def _wait_for_streams(
    recorders: list[Recorder], max_wait_s: float, sleep: Callable[[float], None]
) -> float:
    """Sleep in ``WARMUP_POLL_S`` steps until all stream or ``max_wait_s`` passes."""
    waited = 0.0
    while waited < max_wait_s:
        if all(r.bytes_written() > STREAMING_BYTES for r in recorders):
            return waited
        step = min(WARMUP_POLL_S, max_wait_s - waited)
        sleep(step)
        waited += step
    return waited


STOP_POLL_S = 0.1


def _announce_when_streaming(recorders: list[Recorder]) -> Callable[[float], None]:
    """A poll hook logging the streaming line once, when every camera delivers.

    The line is the operator's REC acknowledgement, so a warm-up timeout never
    emits it; a camera that starts late does, as soon as it delivers.
    """
    announced = False

    def poll(elapsed_s: float) -> None:
        nonlocal announced
        if announced or not all(r.bytes_written() > STREAMING_BYTES for r in recorders):
            return
        announced = True
        logger.info(
            "all %d recorders streaming after %.2f s", len(recorders), elapsed_s
        )

    return poll


def _run_clock(
    duration_s: float,
    stop_file: Path | None,
    sleep: Callable[[float], None],
    on_poll: Callable[[float], None] = lambda _slept: None,
) -> None:
    """Sleep out the take; with a stop file, poll for it and return early.

    A stop file already present when the clock starts is honoured, not
    discarded: it was requested during start-up (warm-up), and callers clear
    a file left by an interrupted take before launching the recorder.
    """
    if stop_file is None:
        sleep(duration_s)
        return
    slept = 0.0
    while slept < duration_s and not stop_file.exists():
        step = min(STOP_POLL_S, duration_s - slept)
        sleep(step)
        slept += step
        on_poll(slept)
    if stop_file.exists():
        logger.info("stop file %s seen after %.1f s; ending the take", stop_file, slept)
        stop_file.unlink()


def record_all(
    plan: RigPlan,
    device_refs: Mapping[str, str],
    duration_s: float,
    out_dir: Path,
    recorder_factory: Callable[[], Recorder],
    *,
    warmup_s: float = DEFAULT_WARMUP_S,
    sleep: Callable[[float], None] = time.sleep,
    live: LiveOptions | None = None,
) -> list[RecordingResult]:
    """Record every planned view together for ``duration_s`` seconds.

    Starts every recorder, waits until every one has written more than a
    container header (``STREAMING_BYTES``) or ``warmup_s`` has elapsed —
    whichever comes first — then runs the duration clock, then signals every
    recorder before reaping any, so all views stop within milliseconds of
    each other. Devices that never deliver are not waited on past
    ``warmup_s``; the bundle reports them as short or empty.
    Precondition: ``device_refs`` maps every plan view to a DirectShow device ref.
    With ``live.stop_file`` the clock polls for that file and ends the take
    early when it appears, including one written during warm-up (the file is
    removed); ``live.live_preview_dir`` gives every recorder a snapshot path.
    """
    require(duration_s > 0, "duration_s must be positive", duration_s)
    require(warmup_s >= 0, "warmup_s must be non-negative", warmup_s)
    missing = [c.view for c in plan.cameras if c.view not in device_refs]
    require(not missing, "device_refs missing views", missing)
    out_dir.mkdir(parents=True, exist_ok=True)
    live = live or LiveOptions()
    active: list[Recorder] = []
    for binding in plan.cameras:
        rec = recorder_factory()
        rec.start(
            binding.identity,
            device_refs[binding.view],
            binding.mode,
            out_dir / f"{binding.view}_{binding.identity}.mkv",
            live_preview=live.preview_path(binding.view),
        )
        active.append(rec)
    waited = _wait_for_streams(active, warmup_s, sleep)
    announce = _announce_when_streaming(active)
    announce(waited)
    _run_clock(
        duration_s, live.stop_file, sleep, lambda slept: announce(waited + slept)
    )
    for rec in active:
        rec.signal_stop()
    return [rec.stop() for rec in active]
