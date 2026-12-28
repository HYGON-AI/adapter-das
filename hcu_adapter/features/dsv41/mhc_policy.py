# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""DSV4.1 mHC routing policy shared by the host and device implementations."""

MEGA_MIN_ROWS = 64


def boundary_available(provider, split_k):
    """Static prerequisites for the shifted boundary, before tensor checks."""
    return (split_k == 'auto' and provider is not None
            and provider.project is not None and provider.tilelang_enabled
            and provider.tilelang_pre is not None)
