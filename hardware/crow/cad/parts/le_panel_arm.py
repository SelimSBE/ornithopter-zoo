"""Leading-edge panel of the arm: the slim solid front of the wing from
the yoke to the wrist, enclosing the arm spar (it is glued to the spar, so
it pitches with it). Notched under each blade clip."""

from .. import geom as G
from .. import params as P
from ._panel import panel

META = dict(name="le_panel_arm", material="LW-PLA", layer=0.2, walls=1, infill=0,
            supports="none", qty=2, mirrored=True, time_class="M",
            notes="Mirrored pair. Print lying flat, foaming LW-PLA at the vendor's "
                  "low-density temperature, 1 perimeter (vase-like), no infill.")
PRINT_ROT = (0, 0, 0)


def make():
    r0 = G.PANEL_Y0 - P.HINGE_Y
    r1 = P.WRIST_R - 9.0
    clips = [b["clip_r"] for b in G.blades() if not b["hand"] and r0 < b["clip_r"] < r1]
    return panel(r0, r1, P.ARM_SPAR[0], clips)
