"""Standalone entry point for the Motion Capture Converter panel (#17901)."""

from __future__ import annotations

import sys


def main() -> int:
    """Run the converter panel standalone; return the Qt event-loop exit code."""
    from PyQt6.QtWidgets import QApplication

    from src.tools.motion_capture_converter.gui import MotionCaptureConverterWidget

    app = QApplication.instance() or QApplication(sys.argv)
    widget = MotionCaptureConverterWidget()
    widget.setWindowTitle("Motion Capture Converter")
    widget.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
