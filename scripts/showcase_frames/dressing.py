"""How showcase golfers are dressed (#18318).

The mesh export passes its model spec through :func:`showcase_spec` before the
scene is built, so the shirt sits on the slim body instead of the default one.
"""

from __future__ import annotations

import json

from src.shared.python.model_appearance.body_skin_fit import load_fit_settings

PROFILE = "showpiece"


def showcase_spec(spec: str, profile: str = PROFILE) -> str:
    """``spec`` (model spec JSON) asking for ``profile`` unless it names one.

    Raises ``ValueError`` for an unknown profile or a spec that is no object.
    """
    load_fit_settings(profile=profile)
    data = json.loads(spec)
    if not isinstance(data, dict):
        raise ValueError("the model spec must be a JSON object")
    data.setdefault("subject", {}).setdefault("body_skin_profile", profile)
    return json.dumps(data)
