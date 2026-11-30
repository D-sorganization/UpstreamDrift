"""Five-keyframe visual/physics QC gate and certified end-of-day report
package (epic #16082 PR-C2, panel th_f5086f9eb4f5). Public façade."""

from src.shared.python.qc.gate import (
    KEYFRAME_CHECKS,
    CheckOutcome,
    QcGateResult,
    QcStatus,
    QcTolerances,
    run_five_keyframe_qc,
)
from src.shared.python.qc.keyframes import (
    KEYFRAME_ORDER,
    KeyframeName,
    KeyframeObservation,
)
from src.shared.python.qc.report import (
    REPORT_SCHEMA,
    assemble_end_of_day_report,
    verify_package_sha256,
    write_report_package,
)
