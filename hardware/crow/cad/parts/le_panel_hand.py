"""Leading-edge panel of the hand: from the spar bend (r = WRIST_R, butting on
le_panel_arm) past the spar end to HAND_PANEL_END, enclosing the swept hand
spar, the hand socket of the spar splice and the sleeve of the spar-end
fitting. One piece (the rigid wing has no wrist gap and no tip panel)."""

from .. import geom as G
from .. import params as P
from ._panel import panel

META = dict(name="le_panel_hand", material="LW-PLA", layer=0.2, walls=1, infill=0,
            supports="none", qty=2, mirrored=True, time_class="M",
            notes="Mirrored pair. Follows the swept hand and the drawn leading edge (bulge at the bend). "
                  "Butt-glue to le_panel_arm at the bend over the splice (10 mm film strap).")
PRINT_ROT = (0, 0, 0)


def make():
    r0 = P.WRIST_R
    r1 = P.HAND_PANEL_END
    clips = [b for b in G.blades() if b["hand"] and not b["socket"]]
    return panel(r0, r1, P.HAND_SPAR[0], clips, splice=True, fitting=True)
