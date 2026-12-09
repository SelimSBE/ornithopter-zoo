"""Leading-edge panel of the hand: from the wrist to the tip, enclosing
the hand spar; folds with the hand."""

from .. import geom as G
from .. import params as P
from ._panel import panel

META = dict(name="le_panel_hand", material="LW-PLA", layer=0.2, walls=1, infill=0,
            supports="none", qty=2, mirrored=True, time_class="M",
            notes="Mirrored pair. 235 mm long: lay it diagonally on the bed.")
PRINT_ROT = (0, 0, 0)


def make():
    r0 = P.WRIST_R + 9.0
    r1 = P.SEMI_SPAN - 2.0
    clips = [b["clip_r"] for b in G.blades() if b["hand"]]
    return panel(r0, r1, P.HAND_SPAR[0], clips)
