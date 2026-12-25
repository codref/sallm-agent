"""LiteLLM, imported when it is first needed."""

from __future__ import annotations

import os
import sys


def load_litellm():
    """Import LiteLLM, which takes about a second.

    It downloads a price list from GitHub when imported. This library works offline and does not
    use prices, so the list that comes with LiteLLM is taken, unless the host has set
    ``LITELLM_LOCAL_MODEL_COST_MAP`` or imported LiteLLM already.
    """
    if "litellm" not in sys.modules:
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    return litellm
