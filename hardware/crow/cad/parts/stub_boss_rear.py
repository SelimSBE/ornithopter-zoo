"""Rear hinge-stub boss (F4): aluminium 6061-T6 (turned + milled flange) sleeve on the front face of the carbon gearbox front
plate, holding the 5 mm steel stub (19 mm: plate + boss + yoke bearing) square;
bolted to the plate with two M2."""

from .. import geom as G
from .. import params as P
from ..util import box, cyl_x

META = dict(name="stub_boss_rear", material="AL-6061", made="machined", layer=0.12, walls=5, infill=100,
            supports="none", qty=2, mirrored=True, time_class="S",
            notes="Mirrored pair. aluminium 6061-T6 (turned + milled flange). Print standing on the flange (stub axis vertical): the "
                  "hoop stress round the stub lies in the layers. Two M2 bolts through the plate.")
PRINT_ROT = (0, 90, 0)


def make():
    hy, hz = P.HINGE_Y, P.HINGE_Z
    x0, x1 = G.REAR_STUB_BOSS_X
    flange = (x0, x0 + 2.5)                       # against the plate
    b = cyl_x(x0, x1, hy, hz, 6.0) + box(flange[0], flange[1], hy - 4.5, hy + 4.5, hz - 9.0, hz + 9.0)
    b = b - cyl_x(x0 - 1, x1 + 1, hy, hz, G.STUB_D / 2 - 0.02)
    for dz in (-6.0, 6.0):
        b = b - cyl_x(x0 - 1, x1 + 1, hy, hz + dz, 1.1)
    return b
