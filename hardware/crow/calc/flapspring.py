"""F1 flap spring: one centring spring cartridge between the two yokes, and
the F11 slip-clutch spring (pure Python; no CAD kernel).

Geometry (front view, left wing): each yoke carries a horn pointing straight
down from the flap axis, FLAP_HORN_R = a long. A cartridge joins the two horn
tips; its pin-to-pin length is

    d(phi) = 2 (HINGE_Y + a sin phi)        (mirror-image wings)

so it lengthens on the upstroke and shortens on the downstroke. It is a
PUSH-PULL cartridge (round 2 of the fit check, DESIGN.md 5.6): one
music-wire compression spring between two floating washers on the centre line;
the left pin's rod (a steel tube) pushes the left washer and pulls the right one
(a collar at its tip), the right pin's rod (a steel rod running inside the tube)
pushes the right washer and pulls the left one (cross pins in slots of the
tube). So the spring is compressed further whichever way the length changes from
its neutral d0 = d(phi0), and, the wings being mirror images, the coil never
moves sideways: only the slender rods and the eye ends enter the yokes. Spring force F = k_c (x_p + |d - d0|), x_p the preload.
Moment on each wing (restoring): M = -sign(d - d0) F a cos phi.

Spring rate and stress: Shigley (memory_shigley)
    k_c = G d^4 / (8 D^3 n),  tau = K_W 8 F D / (pi d^3),
    K_W = (4C - 1)/(4C - 4) + 0.615/C,  C = D/d.
Fatigue: Zimmerli unpeened music wire, infinite life when the stress point
(tau_a, tau_m) lies under the Goodman line through Ssa = 241, Ssm = 379 MPa and
Ssu = 0.67 Sut (memory_shigley)."""

from __future__ import annotations

import math

from ..cad import params as P
from . import materials as MAT

G_STEEL = 79.3e3          # MPa (memory_shigley)
RHO_STEEL = 7.85e-3       # g/mm^3


def spring_rate(d=None, D=None, n=None):
    s = P.FLAP_SPRING
    d = s["wire_d"] if d is None else d
    D = s["coil_D"] if D is None else D
    n = s["n_active"] if n is None else n
    return G_STEEL * d ** 4 / (8 * D ** 3 * n)          # N/mm


def wahl(C):
    return (4 * C - 1) / (4 * C - 4) + 0.615 / C


def d_of_phi(phi):
    return 2.0 * (P.HINGE_Y + P.FLAP_HORN_R * math.sin(phi))


def stroke_range(phi_min, phi_max):
    """Cartridge travel (mm) from its neutral: (shortening, lengthening) >= 0."""
    d0 = d_of_phi(math.radians(P.FLAP_SPRING_PHI0_DEG))
    return d0 - d_of_phi(phi_min), d_of_phi(phi_max) - d0


def moment(phi, k_c=None):
    """Restoring moment (N m) on ONE wing at flap angle phi (rad); vectorised."""
    import numpy as np
    k = spring_rate() if k_c is None else k_c
    a = P.FLAP_HORN_R
    phi = np.asarray(phi, float)
    dd = 2.0 * a * (np.sin(phi) - math.sin(math.radians(P.FLAP_SPRING_PHI0_DEG)))
    F = k * (P.FLAP_SPRING["preload_mm"] * np.tanh(dd / 0.2) + dd)     # tanh: smooth preload step (0.2 mm)
    return -F * a * np.cos(phi) * 1e-3


def horn_force(phi, k_c=None):
    """Cartridge force (N, + = compression pushes the horn tips apart) at phi."""
    import numpy as np
    k = spring_rate() if k_c is None else k_c
    a = P.FLAP_HORN_R
    dd = 2.0 * a * (np.sin(np.asarray(phi, float)) - math.sin(math.radians(P.FLAP_SPRING_PHI0_DEG)))
    return -k * (P.FLAP_SPRING["preload_mm"] * np.tanh(dd / 0.2) + dd)


def k_equivalent():
    """Small-angle rotational stiffness per wing at the neutral (N m/rad)."""
    phi0 = math.radians(P.FLAP_SPRING_PHI0_DEG)
    return 2 * spring_rate() * P.FLAP_HORN_R ** 2 * math.cos(phi0) ** 2 * 1e-3


COLLAR = 1.3               # mm, collar at the tube tip / cross-pin boss on the inner rod


def cartridge_layout(L_pre=None, short=None):
    """Push-pull cartridge along y, distances u from its own eye pin towards the other pin
    (at the neutral, pins d0 apart): washers' outer faces at d0/2 -/+ s_w, the tube from the
    left eye's socket (u = neck[0] + 0.5) to its tip collar outboard of the RIGHT washer,
    the inner rod from the right eye's pin hole to its cross pin outboard of the LEFT washer.
    Clearances at full shortening (pins d0 - short apart): tube tip to the right eye boss,
    inner-rod tip to the bottom of the left eye's bore, and the coil (at its longest, the
    neutral) to the left eye's neck."""
    if L_pre is None or short is None:
        d = design()
        return {k: d[k] for k in d if k.startswith(("rod_", "washer_", "tube_", "clear_", "cart_"))}
    e = P.FLAP_EYE
    wd, wt = P.FLAP_WASHER
    d0 = d_of_phi(math.radians(P.FLAP_SPRING_PHI0_DEG))
    s_w = 0.5 * L_pre + wt
    u_tip = 0.5 * d0 + s_w + COLLAR
    u_tube0 = e["neck"][0] + 0.5
    u_wire0 = 0.5 * P.FLAP_PIN_D + 0.05
    d_min = d0 - short
    to, ti = P.FLAP_ROD_TUBE
    m_tube = RHO_STEEL * math.pi / 4 * (to ** 2 - ti ** 2) * (u_tip - u_tube0)
    m_wire = RHO_STEEL * math.pi / 4 * P.FLAP_ROD_WIRE_D ** 2 * (u_tip - u_wire0)
    m_wash = 2 * RHO_STEEL * math.pi / 4 * (wd ** 2 - 4.0 ** 2) * wt
    return dict(cart_d0_mm=d0, washer_face_mm=s_w, tube_u_mm=(u_tube0, u_tip), rod_u_mm=(u_wire0, u_tip),
                tube_len_mm=u_tip - u_tube0, rod_len_mm=u_tip - u_wire0,
                tube_mass_g=m_tube, rod_mass_g=m_wire, washer_mass_g=m_wash,
                clear_tube_tip_to_eye_mm=d_min - u_tip - e["r"],
                clear_rod_tip_to_bore_mm=d_min - u_tip - 3.0,
                clear_coil_to_neck_mm=(0.5 * d_min - e["neck"][1]) - s_w)


def design(phi_min=math.radians(-38.0), phi_max=math.radians(33.5)):
    """Spring and cartridge numbers at the stroke ends (flap angle range of the linkage)."""
    s = P.FLAP_SPRING
    d, D, n, nt = s["wire_d"], s["coil_D"], s["n_active"], s["n_total"]
    k = spring_rate()
    short, long_ = stroke_range(phi_min, phi_max)
    x_max = max(short, long_) + s["preload_mm"]
    F_max = k * x_max
    F_pre = k * s["preload_mm"]
    C = D / d
    Kw = wahl(C)
    tau_max = Kw * 8 * F_max * D / (math.pi * d ** 3)
    tau_pre = Kw * 8 * F_pre * D / (math.pi * d ** 3)
    sut = MAT.music_wire_uts(d)
    ssu = 0.67 * sut
    # each half-beat the spring goes from the preload to the stroke-end load and back
    ta, tm = 0.5 * (tau_max - tau_pre), 0.5 * (tau_max + tau_pre)
    # Zimmerli point (241, 379) -> Goodman line to (0, Ssu): allowable amplitude at tm
    Sse = 241.0 / (1 - 379.0 / ssu)
    ta_allow = Sse * (1 - tm / ssu)
    L_solid = nt * d
    L_free = L_solid + x_max + 0.15 * x_max + s["preload_mm"] + 0.5 * n   # 15 % clash allowance + coil gaps
    L_pre = L_free - s["preload_mm"]
    wire_len = math.pi * D * nt
    m_spring = RHO_STEEL * math.pi / 4 * d * d * wire_len
    lay = cartridge_layout(L_pre, short)
    d0 = d_of_phi(math.radians(P.FLAP_SPRING_PHI0_DEG))
    return dict(
        k_c_N_mm=k, k_eq_per_wing_Nm_rad=k_equivalent(), horn_r_mm=P.FLAP_HORN_R,
        phi0_deg=P.FLAP_SPRING_PHI0_DEG, d0_mm=d0, stroke_short_mm=short, stroke_long_mm=long_,
        x_max_mm=x_max, F_max_N=F_max, F_preload_N=F_pre, C=C, K_W=Kw, tau_max_MPa=tau_max,
        tau_preload_MPa=tau_pre, tau_a_MPa=ta, tau_m_MPa=tm, Sut_MPa=sut, Ssy_static_MPa=0.45 * sut,
        SF_static=0.45 * sut / tau_max, SF_fatigue_amplitude=ta_allow / ta, infinite_life=ta <= ta_allow,
        L_solid_mm=L_solid, L_free_mm=L_free, L_preloaded_mm=L_pre, spring_mass_g=m_spring,
        coil_OD_mm=D + d, coil_ID_mm=D - d, **lay,
        L_free_over_D=L_free / D,
        buckling_note="L_free / D = %.2f < 5.2 (squared and ground ends, both ends on flat "
                      "washers): no buckling; the rods inside only centre it" % (L_free / D),
        min_pin_to_pin_mm=d0 - short, max_pin_to_pin_mm=d0 + long_,
        material=s["material"],
        sources="memory_shigley (rate, Wahl, Zimmerli, Ssy 0.45 Sut), astm_a228_excerpt (Sut, "
                "extrapolated beyond 1.0 mm)")


def clutch():
    """F11: stage-1 gear clamped between two friction washers on its web.
    Slip torque at the intermediate shaft T = mu F_ax r_eff n_faces; the crank
    torque at slip = T x (Z_OUT / Z_PINION2) x stage efficiency."""
    c = P.CLUTCH
    r_eff = 2.0 / 3.0 * (c["r_out"] ** 3 - c["r_in"] ** 3) / (c["r_out"] ** 2 - c["r_in"] ** 2)
    T_crank = c["slip_torque_crank_Nm"]
    T_inter = T_crank / (P.Z_OUT / P.Z_PINION2) / P.GEAR_EFF_STAGE
    F_ax = T_inter * 1e3 / (c["mu"] * r_eff * c["faces"])
    # A coil spring for this force does not fit in the 10 mm between the plates (it was
    # tried: 1.6 mm wire, 9 mm coil, ~14 mm long). The clamp force comes from a short
    # stack of disc springs for 5 mm shafts between the DD pressure plate and a DD collar:
    # their load-deflection table was NOT opened, so the stack is chosen from the maker's
    # table for >= this force at about half its flat deflection.
    return dict(mu=c["mu"], r_eff_mm=r_eff, faces=c["faces"], slip_torque_crank_Nm=T_crank,
                slip_torque_inter_Nm=T_inter, axial_force_N=F_ax,
                spring="disc-spring stack for a 5 mm shaft, chosen from the maker's table for the "
                       "axial force above (table not opened in this design)",
                note="mu 0.25 for a fibre washer on steel/POM is an estimate (memory_misc): the slip "
                     "torque is SET and MEASURED on the bench (BUILD.md, bench test B13) with shims "
                     "under the disc springs")


if __name__ == "__main__":
    import json
    print(json.dumps(design(), indent=1, default=str))
    print(json.dumps(clutch(), indent=1, default=str))
