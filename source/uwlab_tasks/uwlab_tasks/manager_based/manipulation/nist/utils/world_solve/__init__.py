# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Per-world block constraint solve: ``installed(m, d, "world")`` patches MJWarp's solve while the scope is open."""

from .fused import installed, unsupported  # noqa: F401
