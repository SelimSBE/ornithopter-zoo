"""Eye ends of the push-pull flap-spring cartridge (F1, calc/flapspring.py), one on each
yoke's 3 mm horn pin, 3.9 mm thick between the horn lugs.

LEFT (make): boss r 4 on the pin, a 3.9 mm web, and a round neck (d 5.5, 5.6 .. 9.5 mm
off the pin, outside the lugs' r 5 bosses) into which the 3.5 x 2.6 steel tube is bonded
and cross-pinned (1 mm pin); a 2.6 mm bore continues to 3 mm from the pin so the inner rod
of the right eye can run in at full shortening.
RIGHT (make_right): boss r 4 only, tapped M2.5 from its inboard face through to the pin
hole: the 2.5 mm inner rod is screwed in until it bottoms on the pin (locked with
threadlocker). No neck: the left tube's tip collar comes within ~1.6 mm of this boss at
full shortening.

Round 2 of the fit check (DESIGN.md 8.2): replaces the 21 mm cartridge caps, whose disc,
tube and plunger ran into the yoke beams."""

from .. import params as P
from ..util import box, cyl_x, cyl_y, mirror_y

META = dict(name="cartridge_cap", material="AL-7075", made="machined", layer=0, walls=0, infill=100,
            supports="none", qty=2, mirrored=True, time_class="S",
            notes="Pair: the left eye end (with the neck for the tube) and the right one (tapped "
                  "M2.5 for the inner rod). 7075-T6, turned + milled (or 3D-printed PA-CF as a fit "
                  "mock-up only).")
PRINT_ROT = (0, 90, 0)


def _eye(neck: bool):
    hy, hz = P.HINGE_Y, P.HINGE_Z
    x = 0.5 * sum(P.FLAP_HORN_X)
    z = hz - P.FLAP_HORN_R
    e = P.FLAP_EYE
    t, r = e["t"], e["r"]
    c = cyl_x(x - t / 2, x + t / 2, hy, z, r)
    if neck:
        n0, n1 = e["neck"]
        c = c + box(x - t / 2, x + t / 2, hy - n0 - 0.5, hy, z - 0.5 * e["neck_d"], z + 0.5 * e["neck_d"])
        c = c + cyl_y(hy - n1, hy - n0, x, z, 0.5 * e["neck_d"])
        c = c - cyl_y(hy - n1 - 1.0, hy - n0 - 0.5, x, z, 0.5 * P.FLAP_ROD_TUBE[0] + 0.025)   # tube socket
        c = c - cyl_y(hy - n0 - 1.0, hy - 3.0, x, z, 0.5 * P.FLAP_ROD_TUBE[1])                # inner-rod run-in
        c = c - cyl_x(x - 4.0, x + 4.0, hy - 0.5 * (n0 + n1) - 0.25, z, 0.5)                  # 1 mm cross pin
    else:
        c = c - cyl_y(hy - r - 1.0, hy, x, z, 0.5 * P.FLAP_ROD_WIRE_D)                        # M2.5, to the pin
    return c - cyl_x(x - 3, x + 3, hy, z, 0.5 * P.FLAP_PIN_D + 0.05)


def make():
    """The LEFT eye end (on the left yoke's horn pin)."""
    return _eye(True)


def make_right():
    """The RIGHT eye end, in assembly position on the right yoke's horn pin."""
    return mirror_y(_eye(False))


def placements():
    """Left as drawn; the right is its own part (make_right), not the left's mirror."""
    return [lambda s: s, lambda s: make_right()]
