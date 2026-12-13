# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rectangular-peg insertion variant for the partial-observability (POMDP) study."""

from isaaclab.utils import configclass

from .rectangular_peg_env_cfg import NISTRectangularPeg16RelOSCSim2RealEnvCfg


@configclass
class NISTRectangularPeg16PomdpEnvCfg(NISTRectangularPeg16RelOSCSim2RealEnvCfg):
    """Starts identical to the published rectangular-peg recipe; POMDP changes are layered on here."""
