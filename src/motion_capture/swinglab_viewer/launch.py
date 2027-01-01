"""Serve only the bundled viewer and configured references on a random local URL."""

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


def serve(page: Path, folder: Path, *, launch: bool = True) -> None:
    """Serve one local session. Stop with Ctrl+C or close the launcher."""
    slots, message = library(folder)
    prefix = "/" + secrets.token_urlsafe(24) + "/"
    manifest = json.dumps({"slots": list(slots), "message": message}).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass  # Never log local URLs.

        def do_GET(self) -> None:
            if self.headers.get("Host") != address or not self.path.startswith(prefix):
                self.send_error(404)
                return
            key = self.path[len(prefix) :]
            mime = "application/octet-stream"
            try:
                if not key:
                    content = page.read_bytes().replace(
                        b"connect-src 'none'", b"connect-src 'self'", 1
                    )
                    mime = "text/html; charset=utf-8"
                elif key == "library":
                    content = manifest
                    mime = "application/json"
                elif key in slots and not slots[key].is_symlink():
                    with slots[key].open("rb") as stream:
                        content = stream.read(LIMIT + 1)
                    if len(content) > LIMIT:
                        self.send_error(413)
                        return
                else:
                    self.send_error(404)
                    return
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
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
