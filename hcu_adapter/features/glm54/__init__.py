# SPDX-License-Identifier: Apache-2.0
"""Lazy, opt-in GLM Loop integration for vLLM 0.33."""
import os


def register():
    # General plugins run even when vLLM is inspecting an unrelated model.
    if os.environ.get("HCU_ADAPTER_GLM54_W4A8") != "1":
        return
    from .plugin import register as register_glm54

    register_glm54()
