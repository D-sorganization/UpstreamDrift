"""Serve only the bundled viewer and configured references on a random local URL."""

import base64
import json
import os
import secrets
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LIMIT = 32 * 1024 * 1024


def library(folder: Path) -> tuple[dict[str, Path], str]:
    """Expose opaque slots only. Never return filenames or follow links."""
    try:
        paths = sorted(
            p
            for p in folder.iterdir()
            if p.suffix.lower() in {".rw3", ".c3d"}
            and not p.is_symlink()
            and p.is_file()
        )
    except OSError:
        return {}, "Reference folder missing or unreadable. Using synthetic samples."
    slots = {f"{i}{p.suffix.lower()}": p for i, p in enumerate(paths, 1)}
    return slots, "" if slots else "No RW3 or C3D files found. Using synthetic samples."


def session_page(page: Path, folder: Path) -> bytes:
    """Embed only opaque slots and encoded bytes in the no-store response."""
    slots, message = library(folder)
    captures: dict[str, str | None] = {}
    for key, path in slots.items():
        captures[key] = None
        try:
            if not path.is_symlink():
                with path.open("rb") as stream:
                    data = stream.read(LIMIT + 1)
                if 0 < len(data) <= LIMIT:
                    captures[key] = base64.b64encode(data).decode("ascii")
        except OSError:
            continue
    payload = json.dumps({"captures": captures, "message": message}).encode()
    block = b'<body><script id="localLibrary" type="application/json">'
    return page.read_bytes().replace(b"<body>", block + payload + b"</script>", 1)


def serve(page: Path, folder: Path, *, launch: bool = True) -> None:
    """Serve one local session. Stop with Ctrl+C or close the launcher."""
    prefix = "/" + secrets.token_urlsafe(24) + "/"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass  # Never log local URLs.

        def do_GET(self) -> None:
            """Return the viewer without exposing separate file endpoints."""
            if self.headers.get("Host") != address or self.path != prefix:
                self.send_error(404)
                return
            try:
                content = session_page(page, folder)
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        address = f"127.0.0.1:{server.server_port}"
        url = f"http://{address}{prefix}#library"
        if launch:
            webbrowser.open(url)
        else:
            sys.stdout.write(url + "\n")
            sys.stdout.flush()
        server.serve_forever()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    serve(
        root / "SwingLab_Viewer.html",
        Path(os.environ.get("SWINGLAB_REFERENCES") or root / "references"),
        launch="SWINGLAB_HEADLESS" not in os.environ,
    )
