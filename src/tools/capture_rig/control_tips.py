"""Hover explanations for capture rig controls that had none (#16848, P2).

A control's placeholder text disappears once something is typed, and a bare
spin box says nothing about what it feeds. Each entry here states what the
control does and, where it matters, what leaving it empty means. The wording
is data: panels apply their map with :func:`apply_tips`, which also gives the
form's row label the same tooltip so hovering either one answers the question.
"""

from __future__ import annotations

from collections.abc import Mapping

from PyQt6.QtWidgets import QAbstractButton, QFormLayout, QLabel, QWidget

__all__ = [
    "ANGLE_TIP",
    "AUTO_EXPOSURE_TIP",
    "BANNER_TIPS",
    "CALIBRATE_TIPS",
    "CAPTURE_TIPS",
    "CHIP_TIPS",
    "CONNECT_TIP",
    "DETAILS_TIP",
    "JOURNEY_TIPS",
    "MATCH_TIPS",
    "NEXT_ASSIGN_TIP",
    "NEXT_CALIBRATE_TIP",
    "OVERLAY_TIPS",
    "PLAYBACK_TIPS",
    "PROCESS_TIPS",
    "SHELL_TIPS",
    "SOURCE_TIP",
    "STEP_TIPS",
    "VARIANT_TIP",
    "VIEW_TIP",
    "apply_tips",
    "describe",
    "explain",
    "tip_panels",
]

CAPTURE_TIPS: Mapping[str, str] = {
    "plan_edit": (
        "The rig plan: a JSON file naming each camera angle and the camera "
        "that films it. Camera Setup in the header writes one."
    ),
    "session_edit": (
        "Folder this take is written to. A new folder in your capture library "
        "is filled in for you; pick an existing one to keep working on it."
    ),
    "dry_run_check": (
        "Write the session bundle and show the commands without recording "
        "anything. Useful for checking a plan before a real take."
    ),
}

PROCESS_TIPS: Mapping[str, str] = {
    "estimator_combo": (
        "The pose detector that finds the golfer's joints in each frame. "
        "Unavailable ones say what to install."
    ),
    "separate_set_check": (
        "Save this detector's result in its own observation set instead of "
        "replacing the default one, so two detectors can be compared."
    ),
    "max_frames_spin": (
        "Stop detecting after this many frames. 'all' processes the whole "
        "recording; a small number is a quick trial."
    ),
    "exclude_edit": (
        "Joints to leave out of the 3-D build and the model fit, separated by "
        "commas. Reliability pre-fills the weak ones."
    ),
    "start_edit": (
        "Where the camera positions start from: intrinsics.json for the first "
        "take of a camera placement, or an earlier reconstruction.json."
    ),
    "board_edit": (
        "Inner corners of the calibration chessboard, columns x rows. A board "
        "with 10 x 7 squares has 9x6 inner corners."
    ),
    "square_spin": (
        "Side of one chessboard square in metres, measured on the printed "
        "board. It sets the scale of the lens calibration."
    ),
    "model_combo": (
        "The body model fitted to the 3-D joints. Hover an entry in the list "
        "for what it contains."
    ),
    "fit_lengths_check": (
        "Let the fit adjust the model's segment lengths to this golfer "
        "instead of keeping the measured or default lengths."
    ),
    "body_mass_spin": (
        "The golfer's body mass in kilograms. Joint torques scale with it, so "
        "enter the real value."
    ),
    "clip_speed_spin": (
        "Playback speed of exported clips: 1 is real time, 0.25 is quarter "
        "speed slow motion."
    ),
    "other_session_edit": (
        "Folder of the other take that Compare takes puts beside this one."
    ),
    "other_view_edit": (
        "Camera angle to use from the other take. Leave empty to use the "
        "angle with the same name."
    ),
    "align_combo": (
        "The swing event both takes are lined up on when they are compared: "
        "address, top of the backswing, peak hand speed or finish."
    ),
}

MATCH_TIPS: Mapping[str, str] = {
    "name_edit": (
        "Name for this combination of cameras and settings. Results of "
        "different names are kept side by side; empty is the default match."
    ),
    "set_combo": (
        "Which detector's joints this match uses. Each detector run saved as "
        "a separate set appears here."
    ),
    "triangulate_radio": (
        "Build 3-D joints by intersecting the same joint seen from two or "
        "more camera angles."
    ),
    "image_radio": (
        "Fit the model to the 2-D joints directly, borrowing camera positions "
        "from an existing match. Works with a single camera angle."
    ),
    "cameras_combo": (
        "The existing match whose camera positions an image-space fit borrows."
    ),
}

JOURNEY_TIPS: Mapping[str, str] = {
    "retry_button": "Run the step that just failed again with the same settings.",
    "details_button": (
        "Show which steps of this capture are done, which are blocked and why."
    ),
    "help_button": ("Open the step-by-step workflow guide, with what each step needs."),
    "log_button": "Open the log of every command this window has run.",
}

# Rows and checkboxes that are not named attributes of their panel: the last two
# are created for each camera angle or match when a session loads.
SOURCE_TIP = (
    "How the match gets its joint positions: by triangulating several camera "
    "angles, or by fitting the model to the 2-D joints directly."
)
VIEW_TIP = "Use this camera angle in the match. Untick one that tracked poorly."
VARIANT_TIP = "Draw this match over the video, so matches can be compared by eye."

OVERLAY_TIPS: Mapping[str, str] = {
    "joint_torques": (
        "Draw joint torques on the model overlay. Needs a Joint Torques "
        "result for the ticked match."
    ),
    "forces": "Draw the forces on the model overlay when the match has them.",
    "torques": "Draw the torques on the model overlay when the match has them.",
    "legend": "Show a legend naming what each overlay colour and arrow means.",
    "scale_slider": "Size of the force and torque drawings on the overlay.",
}

PLAYBACK_TIPS: Mapping[str, str] = {
    "slider": "Drag to move through the recording; each step is one frame.",
}

# -- Simple mode ------------------------------------------------------------------
SHELL_TIPS: Mapping[str, str] = {
    "toggle": (
        "Switch between the guided five-step Simple mode and the full Advanced "
        "window. The cameras keep running."
    ),
}

#: One per Simple step, in step order.
STEP_TIPS: tuple[str, ...] = (
    "Step 1: start the cameras and check that each one shows a live picture.",
    "Step 2: say which angle each camera films, so the right plan is chosen.",
    "Step 3: see whether this camera setup is calibrated for 3-D measurement.",
    "Step 4: record a swing. Closed while the calibration is failing.",
    "Step 5: replay the swing just recorded. Opens once a take has finished.",
)

CONNECT_TIP = "Start the live picture from every camera in the rig plan."
NEXT_ASSIGN_TIP = "Go on to Step 2. Opens once a camera shows a live picture."
NEXT_CALIBRATE_TIP = "Go on to Step 3. Opens once every camera has an angle."
ANGLE_TIP = (
    "Where this camera stands. The set of angles you choose decides which "
    "capture plan records the swing."
)
AUTO_EXPOSURE_TIP = (
    "A note of your preference, not used when recording: takes use the exposure "
    "set in the camera plan or in Advanced mode."
)

CHIP_TIPS: Mapping[str, str] = {
    "rescan": (
        "Look for the cameras again. Check first that they are plugged in and "
        "not open in another program."
    ),
}

CALIBRATE_TIPS: Mapping[str, str] = {
    "continue_button": (
        "Go on to Record. Until this setup has a passing calibration, takes are "
        "marked preview only. Unavailable while the calibration is failing."
    ),
}

DETAILS_TIP = "The recent command output behind each message shown above."
BANNER_TIPS: Mapping[str, str] = {
    "details_button": "Show the recent command output behind this message.",
    "dismiss_button": (
        "Hide this message and clear its details. It stays until you do."
    ),
}


def _form_label(widget: QWidget) -> QWidget | None:
    """The label of the form row holding ``widget``, or ``None``.

    A field that shares its row with a button sits in a plain ``QWidget``; the
    row belongs to that container, so the search steps through such wrappers
    and stops at the first real panel.
    """
    field, holder = widget, widget.parentWidget()
    while holder is not None:
        form = holder.layout()
        if isinstance(form, QFormLayout):
            return form.labelForField(field)
        if type(holder) is not QWidget:
            return None
        field, holder = holder, holder.parentWidget()
    return None


def describe(widget: QWidget, text: str, *, name: str = "") -> None:
    """Set ``widget``'s tooltip and screen-reader description to ``text``.

    Replaces what was there, so a control whose explanation changes stays in
    step in both places. ``name`` is what a screen reader calls a control that
    shows no caption of its own. Raises ``ValueError`` when ``text`` is blank.
    """
    if not text.strip():
        raise ValueError("empty tooltip")
    if widget.toolTip() != text:  # some callers repaint several times a second
        widget.setToolTip(text)
    if widget.accessibleDescription() != text:
        widget.setAccessibleDescription(text)
    if name:
        widget.setAccessibleName(name)


def explain(widget: QWidget, text: str) -> None:
    """Give ``widget`` its tooltip and the same words for a screen reader.

    Whatever the widget already says in either place is kept. Raises
    ``ValueError`` when ``text`` is blank.
    """
    if not text.strip():
        raise ValueError("empty tooltip")
    if not widget.toolTip():
        widget.setToolTip(text)
    if not widget.accessibleDescription():
        widget.setAccessibleDescription(widget.toolTip())


def apply_tips(owner: object, tips: Mapping[str, str]) -> None:
    """Give each named control of ``owner`` its tooltip, and its row label too.

    The row label also becomes the name a screen reader gives the field, unless
    the field already has one or is a button with its own caption.

    Precondition: every key names a ``QWidget`` attribute of ``owner`` and
    every tooltip is non-empty; anything else is a programming error and
    raises. A control that already explains itself is left alone, so a panel's
    own richer tooltip always wins.
    """
    for name, text in tips.items():
        if not text.strip():
            raise ValueError(f"empty tooltip for {name!r}")
        widget = getattr(owner, name)
        if not isinstance(widget, QWidget):
            raise TypeError(f"{name!r} is not a widget on {type(owner).__name__}")
        explain(widget, text)
        label = _form_label(widget)
        if label is not None and not label.toolTip():
            label.setToolTip(widget.toolTip())
        captioned = isinstance(widget, QAbstractButton)
        if isinstance(label, QLabel) and not (captioned or widget.accessibleName()):
            widget.setAccessibleName(label.text())


def tip_panels(capture: object, process: object) -> None:
    """Explain the capture and processing forms of the Advanced window."""
    apply_tips(capture, CAPTURE_TIPS)
    apply_tips(process, PROCESS_TIPS)
