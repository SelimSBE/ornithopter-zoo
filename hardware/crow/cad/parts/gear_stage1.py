"""Stage-1 gear: 96 T, module 0.5, on the intermediate shaft between the
plates (driven by the 12 T steel motor pinion). Redesign (F11): the gear
turns FREELY on the D-flatted (DD) intermediate shaft and drives it through a
friction slip clutch: two fibre washers (CLUTCH r_in..r_out) on the gear's
hub faces and two DD-keyed steel washers (M5 washers filed to the shaft's
flats), clamped by a small disc-spring stack, the whole stack between two
e-clips in shaft grooves (params.py, CLUTCH), set on the bench to slip at
CLUTCH slip_torque_crank_Nm at the crank (BUILD.md bench step B13). A jam or a
crash no longer puts the rotor's kinetic energy into the teeth.
Candidate B: a machined 7075-T6 m0.5 96 T gear, hard anodised, with a flat
1.2 mm web; the clutch washers bear directly on the web faces (r 8..14), so
there is no thick hub (the POM gear failed the contact and life targets;
DESIGN.md 13.3)."""

from .. import params as P
from ..util import cyl_x, gear
from ..util import bd

META = dict(name="gear_stage1", material="AL-7075", made="machined", layer=0, walls=0, infill=100,
            supports="none", qty=1, mirrored=False, time_class="M",
            notes="7075-T6 m0.5 96T spur gear (gear service: hobbed or wire-cut), hard anodised, "
                  "flat 1.2 mm web (the fibre clutch washers bear on its faces at r 8-14), bored "
                  "5.1 mm (runs free on the shaft, greased). The POM gear missed contact and life "
                  "targets (STRUCTURAL.md).")
PRINT_ROT = (0, 90, 0)


def make():
    x0, x1 = P.GEARBOX_X["stage1"]
    g = gear(P.Z_STAGE1, P.MOD1, x1 - x0, P.SHAFT_D + 0.1, hub_r=P.SHAFT_D / 2 + 2.0,
             hub_len=0.0, web=1.2, lighten=False)
    y, z = P.gear_centres()["inter"]
    g = bd.Pos(x0, y, z) * (bd.Rot(0, 90, 0) * g)
    return g
