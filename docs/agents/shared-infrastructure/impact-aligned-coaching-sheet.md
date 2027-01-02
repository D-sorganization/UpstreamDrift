## Impact-Aligned Coaching Sheet

`src/shared/python/swing_comparison/coach_report.py` renders a single offline
HTML document from the existing `ComparisonReport`. Use `report.to_html()`
or the package function `comparison_to_html`. The sheet uses each swing's
estimated impact time and suppresses comparisons across different thorax
proxies. See the [usage and timing conventions](../../motion_capture/coach_report.md).
