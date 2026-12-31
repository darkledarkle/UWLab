# SPDX-License-Identifier: BSD-3-Clause
"""Single-key insertion and a round control using the rectangular POMDP observation and control stack.

Both tasks sample the endpoint flange wrench by default. To measure the effect of a policy-step
mean, set `average_wrist_wrench=True` before constructing the environment or pass
`--average_wrist_wrench` to the NIST trainer. Use the same mode for both sides of a comparison.
"""

from pathlib import Path

from isaaclab.utils import configclass

from uwlab_assets import UWLAB_ASSETS_DATA_DIR

from .assembly_keypoints import KEYED_PEG, KEYED_PEG_BOARD, PLAIN_PEG
from .keyed_peg_resets import make_keyed_peg_reset_positioning
from .mdp.keyed_peg import keyed_peg_progress
from .rectangular_peg_pomdp_env_cfg import BOARD_RANGE, NISTRectangularPeg16PomdpEnvCfg
from .rectangular_peg_pomdp_rgb_env_cfg import NISTRectangularPeg16PomdpRGBEnvCfg
from .task_board_env_cfg import make_task_board_progress_context

# The mat ends at world y=0.2704 m. At 15 degrees the square projects 0.09186 m
# past its centre, leaving at least 3.5 mm of mat under the far edge.
_KEYED_BOARD_RANGE = {**BOARD_RANGE, "y": (0.0, 0.175)}
_ASSETS = Path(UWLAB_ASSETS_DATA_DIR) / "Props/NIST/KeyedPeg"


def _configure_geometry(cfg, plain):
    variant = "plain" if plain else "keyed"
    held = PLAIN_PEG if plain else KEYED_PEG
    cfg.scene.nistboard.spawn.usd_path = str(_ASSETS / f"board_{variant}.usda")
    # Match the rectangular spawning heights in world coordinates. This board uses
    # its top face as origin, and the rod uses its midpoint instead of its tip.
    x, y, z = cfg.scene.nistboard.init_state.pos
    cfg.scene.nistboard.init_state.pos = (x, y, z + 0.030)
    cfg.scene.rod.prim_path = "{ENV_REGEX_NS}/Peg"
    cfg.scene.rod.spawn.usd_path = str(_ASSETS / f"rod_{variant}.usda")
    x, y, z = cfg.scene.rod.init_state.pos
    cfg.scene.rod.init_state.pos = (x, y, z - held.bottom_offset.pos[2])
    cfg.events.reset_board.params["bottom_offset"] = (0.0, 0.0, -0.030)
    cfg.events.reset_positioning = make_keyed_peg_reset_positioning(
        held, KEYED_PEG_BOARD, plain=plain, rectangular_term=cfg.events.reset_positioning,
    )
    cfg.terminations.progress_context = make_task_board_progress_context(held, KEYED_PEG_BOARD)
    cfg.terminations.progress_context.func = keyed_peg_progress
    cfg.terminations.rod_oob.params["tip_offset_z"] = held.bottom_offset.pos[2]


@configclass
class KeyedPegEnvCfg(NISTRectangularPeg16PomdpEnvCfg):
    """State observation task and reset-bank collector."""

    plain: bool = False

    def __post_init__(self):
        _configure_geometry(self, self.plain)
        super().__post_init__()
        self.events.reset_board.params["pose_range"] = _KEYED_BOARD_RANGE


@configclass
class KeyedPegRGBEnvCfg(NISTRectangularPeg16PomdpRGBEnvCfg):
    """Two-camera task with ten vision conditions and one grasp on the machined flats."""

    plain: bool = False

    def __post_init__(self):
        _configure_geometry(self, self.plain)
        super().__post_init__()
        self.events.reset_board.params["pose_range"] = _KEYED_BOARD_RANGE
        term = getattr(self.events, "randomize_warp_colors", None)
        if term is not None:
            surfaces = term.params["surfaces"]
            # Retain the rectangular surface order and colour ranges. The generated
            # key and slot have their own authored materials, and the board has no bolts.
            replacements = {
                r"NistBoard/visuals/(nist_board|backstop)$": r"NistBoard/visuals/board$",
                r"RectangularPeg16MM/.*/visuals": r"Peg/visuals/rod$",
            }
            term.params["surfaces"] = {
                replacements.get(pattern, pattern): value for pattern, value in surfaces.items()
                if pattern != r"NistBoard/visuals/(bolt_|screw_)"
            }


@configclass
class PlainRoundPegEnvCfg(KeyedPegEnvCfg):
    """Round bore and round rod with the same machined grip flats."""

    plain: bool = True


@configclass
class PlainRoundPegRGBEnvCfg(KeyedPegRGBEnvCfg):
    plain: bool = True
