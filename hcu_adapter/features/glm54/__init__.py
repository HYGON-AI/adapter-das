# SPDX-License-Identifier: Apache-2.0
"""GLM Loop integration for the GLM-5.4 vLLM 0.33 branch."""


def register():
    from .plugin import register as register_glm54

    register_glm54()
