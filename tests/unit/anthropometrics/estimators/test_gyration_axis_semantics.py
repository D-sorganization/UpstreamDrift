"""#17074 (UD-K-02): pin the anatomical meaning of the gyration axes.

de Leva (1996) Table 4, following Zatsiorsky, reports the "sagittal" radius of
gyration about the anteroposterior axis (front to back) and the "transverse"
radius about the mediolateral axis. The repository documented the two the
other way round, which is refutable from the table's own numbers: a trunk is
wider than it is deep, so the radius about the anteroposterior axis must be
the larger of the two.

The segment frame is ``+z`` along the long axis from the proximal end, ``+x``
anterior and ``+y`` to the subject's right in the anatomical position, so
``inertia_tensor[0, 0]`` is the moment about the anteroposterior axis.
"""

from __future__ import annotations

import numpy as np
import pytest

from anthropometrics.estimators import DeLevaEstimator
from body_segment_parameters.de_leva_1996 import table4_rows

pytestmark = pytest.mark.unit

_TRUNK_PART_ROWS = ("upt_cerv_xyph", "mpt_xyph_omph", "lpt_omph_midh")
_TRUNK_ROWS = ("trunk_supr_midh", "trunk_cerv_midh", "trunk_mids_midh")


@pytest.mark.parametrize("sex", ["male", "female"])
def test_trunk_rows_are_wider_than_deep(sex: str) -> None:
    """The sagittal radius exceeds the transverse one on every trunk row.

    Mediolateral mass spread is ``(I_ap + I_long - I_ml) / 2``, so
    ``r_sagittal > r_transverse`` is the same statement as "the trunk is
    wider than it is deep", which holds for every printed trunk row.
    """
    rows = {row.row_id: row for row in table4_rows(sex)}
    for row_id in (*_TRUNK_ROWS, *_TRUNK_PART_ROWS):
        row = rows[row_id]
        sagittal, transverse = row.radii[0], row.radii[1]
        assert sagittal > transverse, (
            f"{sex} {row_id} reports sagittal {sagittal} <= transverse "
            f"{transverse}; the sagittal radius must be the front-to-back one"
        )


def test_thorax_tensor_is_larger_about_the_anteroposterior_axis() -> None:
    """In the documented frame side bend (AP axis) outweighs flexion for the thorax."""
    subject = DeLevaEstimator().estimate(
        subject_id="ud-k-02",
        height_m=1.741,
        mass_kg=73.0,
        sex="M",
        age_years=None,
    )
    thorax = dict(subject.segments)["thorax"]
    inertia = np.asarray(thorax.inertia_tensor)
    assert inertia[0, 0] > inertia[1, 1]
