"""Material data for the crow structural analysis (calc/structural.py).

Every number carries a source key; SOURCES says what the source is and
whether it was OPENED during this analysis (the number transcribed from
the page) or is quoted FROM MEMORY (not re-checked). FDM properties
scatter widely with printer and settings: each property is a range
(low, nominal, high) and the analysis uses the low end unless it says so.

Units: MPa, GPa, N, degC.
"""

from __future__ import annotations

import math

import numpy as np

SOURCES = {
    "martins2024": dict(
        ref="R.F. Martins, R. Branco, M. Martins et al., 'Mechanical Properties of Additively "
            "Manufactured Polymeric Materials - PLA and PETG - For Biomechanical Applications', "
            "Polymers 16(13):1868, 2024, doi:10.3390/polym16131868 (PMC11243948)",
        opened=True,
        notes="Table 1: PETG FFF tensile, XY 32.9 +/- 1.77 MPa, E 1109.6 MPa; YZ 40.9 +/- 1.64 MPa, "
              "E 1290.7 MPa (both in-plane loading, 0 deg raster). Table 2: PETG tension fatigue, "
              "R = 0.2, 7 Hz, XY orientation, +/-45 deg raster, 100 % infill (XCT porosity 12 %), "
              "sigma_max 20.4 / 15.3 / 10.2 MPa -> N = 12132, 12496, 15483 / 17040, 41250, 35140 / "
              "79271, 124889, 193323 cycles. DSC: Tg = 73.46 +/- 0.78 degC."),
    "amza2021": dict(
        ref="C.G. Amza, A. Zapciu et al., 'Enhancing Mechanical Properties of Polymer 3D Printed "
            "Parts', Polymers 13(4):562, 2021, doi:10.3390/polym13040562 (PMC7918060)",
        opened=True,
        notes="Table 2, PETG control group (not heat treated): horizontal 31.3 +/- 0.2 MPa, "
              "E 1648 MPa; vertical (load across the layers) 15.3 +/- 0.4 MPa, E 1601 MPa. "
              "Compressive strength of 10 mm control cubes 41.3 - 98.4 MPa."),
    "prusament_petg_secondary": dict(
        ref="Prusament PETG datasheet values x 47 +/- 2, y 50 +/- 1, z 30 +/- 5 MPa, as quoted "
            "by a secondary source in a web-search excerpt",
        opened=False,
        notes="Search-result excerpt only, datasheet not opened; used only as the optimistic end "
              "of the interlayer range."),
    "easycomp_8x6": dict(
        ref="Easy Composites, product page '8mm (6mm) Pultruded Carbon Fibre Tube' "
            "(easycomposites.co.uk/8mm-pultruded-carbon-fibre-tube)",
        opened=True,
        notes="Specification table: UD pultrusion, epoxy, standard-modulus fibre; tensile "
              "strength lengthways 400 - 500 MPa, tensile modulus 28 - 40 GPa, Tg onset (DMA) "
              "80 degC, HDT 80 degC, 0.036 kg per 1 m."),
    "easycomp_tds_secondary": dict(
        ref="Easy Composites TDS 'Carbon Fibre Pultrusions' (flexural strength 250 - 400 MPa, "
            "flexural modulus 20 - 30 GPa), as given in a web-search excerpt",
        opened=False,
        notes="PDF not opened (no downloads); excerpt only."),
    "nsk_mr85": dict(
        ref="NSK online catalogue, part MR85ZZMC3 (oss.nsk.com/mr85zzmc3-apn.html)",
        opened=True,
        notes="5 x 8 x 2.5 mm, Cr 305 N, C0r 131 N, grease 53000 min^-1."),
    "skd_mr128": dict(
        ref="Distributor page skdin.com/products/productid-MR128zz",
        opened=True,
        notes="Radial dynamic load rating 104 lbf (463 N), static 49 lbf (218 N). Distributor "
              "data, not a maker's catalogue."),
    "nsk_catalogue": dict(
        ref="NSK online catalogue product pages oss.nsk.com/<part>-apn.html, opened 2026-12-09 "
            "for 685ZZMC3, F685ZZMC5, F695ZZMC5, 694ZZMC3, F694ZZMC3, MR148ZZMC3, MF148ZZMC3, "
            "MR105ZZMC3, F684ZZMC5",
        opened=True,
        notes="Basic load ratings Cr / C0r (N): 685ZZ (5 x 11 x 5) 790 / 281, mass 1.96 g; F685ZZ "
              "(flange 12.5 x 1) 790 / 281; F695ZZ (5 x 13 x 4, flange 15 x 1) 1190 / 430; 694ZZ "
              "(4 x 11 x 4) 1050 / 345, mass 1.75 g; MR148ZZ (8 x 14 x 4) 900 / 385, mass 2.16 g; "
              "MR105ZZ (5 x 10 x 4) 475 / 168; F684ZZ (4 x 9 x 4) 705 / 225. Distributor pages for "
              "685ZZ (INA/FAG data via RS, Kramp) give C0r 283 N."),
    "memory_sheet": dict(
        ref="Quasi-isotropic carbon/epoxy sheet (hobby 'CF plate'): in-plane tensile ~400-600 MPa, "
            "bearing (pin in hole) strength ~300-500 MPa, E ~45-60 GPa, density ~1.5-1.6; G10/FR4 "
            "glass-epoxy sheet: tensile ~250-300 MPa, bearing ~200-300 MPa, density ~1.85; brass "
            "(CZ121 class) yield ~250-350 MPa",
        opened=False, notes="from memory, not re-checked"),
    "astm_a228_excerpt": dict(
        ref="ASTM A228/A228M (music spring quality steel wire), tensile table: 0.80 mm "
            "2250 - 2500 MPa, 1.00 mm 2150 - 2400 MPa, as given in a web-search excerpt of the "
            "standard's preview",
        opened=False,
        notes="Standard not opened; numbers from the search-result excerpt; intermediate sizes "
              "interpolated as the standard allows."),
    "memory_shigley": dict(
        ref="Budynas & Nisbett, Shigley's Mechanical Engineering Design, 9th/10th ed.: Marin "
            "factors, Se' = 0.5 Sut (<= 700 MPa) for steel, Goodman line, Zimmerli spring data "
            "(unpeened Ssa = 241 MPa, Ssm = 379 MPa), torsion-spring bending Sr = Ssr / 0.577, "
            "Lewis form factors, Hertz contact for spur gears",
        opened=False, notes="from memory, not re-checked"),
    "memory_peterson": dict(
        ref="Pilkey & Pilkey, Peterson's Stress Concentration Factors, 3rd ed.: pin-loaded lug "
            "(d/W ~ 0.5-0.6) Kt,net ~ 2.5-3.5; plate with a hole Kt ~ 3 (gross ~ 2.5 net); "
            "shoulder fillet r/d ~ 0.05 Kt ~ 2",
        opened=False, notes="from memory, not re-checked"),
    "memory_polymer_gears": dict(
        ref="Plastic gear allowables (VDI 2736 / maker design guides): moulded POM tooth-root "
            "bending strength about 35 MPa at 1e6 cycles and about 22 MPa at 1e8 cycles, room "
            "temperature, greased; strength falls to ~0.7-0.8 x at 60 degC; idler gears loaded on "
            "both flanks ~0.7 x; POM E ~2.8-3.1 GPa, nu 0.35; contact allowable ~40-60 MPa; POM "
            "compressive strength ~100 MPa, long-term bearing (creep) allowable ~15-25 MPa; dry steel-on-"
            "POM single-tooth-pair mesh stiffness ~ steel value (~14 N/(mm um)) x E_POM / E_steel",
        opened=False,
        notes="from memory, not re-checked. A web-search excerpt quoted '22 N/mm^2 for Delrin "
              "POM at 1e8 cycles, 20 degC' from an unverified table."),
    "memory_polymers": dict(
        ref="General thermoplastic data: PETG HDT (0.45 MPa) ~68-70 degC, PETG creep modulus "
            "falls ~30-50 % over 1000 h at 10-20 % of UTS and much faster above ~50 degC; POM "
            "continuous service ~90-100 degC, melt 165-175 degC; PA6 printed (dry) in-plane "
            "UTS 50-70 MPa, PA-CF 60-90 MPa in-plane, ~30-45 MPa interlayer, E 3-6 GPa, HDT "
            ">100 degC; dry thermoplastic plain bearings PV limit ~0.05-0.2 MPa m/s (POM ~0.1-0.2, "
            "PETG not a bearing grade: take 0.05)",
        opened=False, notes="from memory, not re-checked"),
    "memory_cfrp": dict(
        ref="UD carbon/epoxy fatigue: tension-tension strength at 1e7 cycles ~0.6-0.7 of static; "
            "reversed bending ~0.5; pultruded tube hoop (transverse) tensile strength ~30-50 MPa; "
            "good roll-wrapped / pultruded hobby tubes reach 1000-1500 MPa flexural, E 100-130 GPa; "
            "1 mm pultruded rod ~1500-2000 MPa flexural, E ~110-140 GPa",
        opened=False, notes="from memory, not re-checked"),
    "memory_bearings": dict(
        ref="Miniature bearing catalogues: 683ZZ (3x7x3) Cr ~560 N, C0r ~180 N; MR105ZZ "
            "(5x10x4) Cr ~430 N, C0r ~170 N",
        opened=False, notes="from memory, not re-checked"),
    "memory_misc": dict(
        ref="Air density 1.225 kg/m^3; flat-plate added mass rho pi c^2 / 4 per unit span "
            "(normal motion); low-aspect-ratio lift slope a = 2 pi AR / (AR + 2); flat-plate "
            "normal-force coefficient at 90 deg ~1.8-2.0; 7x7 0.8 mm steel cable breaking load "
            "~300-450 N; 22xx outrunner thermal resistance in light airflow ~5-10 K/W",
        opened=False, notes="from memory, not re-checked"),
    "memory_metals": dict(
        ref="Aluminium 6061-T6 typical handbook values: Sut 310 MPa, Sy 276 MPa, fatigue strength "
            "~96 MPa at 5e8 cycles (rotating bending), E 69 GPa, 2.70 g/cm^3",
        opened=False, notes="from memory, not re-checked; used with a 0.7 knock-down on Se"),
    "memory_metals_7075": dict(
        ref="Aluminium 7075-T6 typical handbook values: Sut 572 MPa, Sy 503 MPa, fatigue strength "
            "~159 MPa at 5e8 cycles (rotating bending), E 71.7 GPa, 2.81 g/cm^3, ~150 HB",
        opened=False, notes="from memory, not re-checked (the material-data page did not open on 2026-12-09)"),
    "memory_agma": dict(
        ref="AGMA 2001-type allowables for through-hardened steel, grade 1: bending St = 0.533 HB + 88 MPa, "
            "contact Sc = 2.22 HB + 200 MPa at 1e7 cycles; stress-cycle factors approximated",
        opened=False, notes="from memory, not re-checked"),
    "nsk_f696_f688": dict(
        ref="NSK online catalogue product pages www.nsk.com/engineering/f696zz1mc3p6-apn.html and "
            "www.nsk.com/engineering/f688azz1mc3-apn.html, opened 2026-12-09",
        opened=True,
        notes="F696ZZ: 6 x 15 x 5, flange 17 x 1.2, Cr 1910 N, C0r 670 N, 4.26 g. F688AZZ: 8 x 16 x 5, "
              "flange 18 x 1.1, Cr 1770 N, C0r 710 N, 4.47 g."),
    "nsk_6800": dict(
        ref="NSK online catalogue product page www.nsk.com/engineering/6800zzcm-apn.html, opened 2026-12-09",
        opened=True, notes="6800ZZCM: 10 x 19 x 5 mm, Cr 1890 N, C0r 840 N, ~0.005 kg, 34000 min^-1 grease."),
    "tmotor_at2308": dict(
        ref="Maker's product page for the AT2308 long-shaft outrunner (uav-en.tmotor.com/2019/Motors_0226/210.html), "
            "opened 2026-12-09",
        opened=True,
        notes="KV1450: 12N14P, internal resistance 90 mOhm, idle current 0.8 A at 10 V, 47 g with cable, "
              "max power 250 W (180 s), peak current 23 A (180 s), 4 mm shaft, 28.8 x 40.5 mm, 2-4S; "
              "test table at ~11 V: 50 % throttle 5.78 A / 65 W / 6699 rpm, 100 % 19.07 A / 209 W / 9858 rpm; "
              "motor surface 53 degC after 3 min at 100 % throttle with an 8x6 propeller."),
    "design": dict(ref="this repository: DESIGN.md, cad/params.py, cad/parts/*.py, BOM", opened=True,
                   notes="geometry, masses, print settings"),
}


# --- PETG, FDM ---------------------------------------------------------------------
# Martins 2024 Table 2 (R = 0.2): sigma_max (MPa) and cycles to failure.
PETG_SN_DATA = [(20.4, 12132), (20.4, 12496), (20.4, 15483),
                (15.3, 17040), (15.3, 41250), (15.3, 35140),
                (10.2, 79271), (10.2, 124889), (10.2, 193323)]
PETG_SN_R = 0.2
PETG_UTS_XY = 32.9           # martins2024, specimens of the same series as the S-N data
PETG = dict(
    E_GPa=(1.11, 1.40, 1.65),                    # martins2024 1.11-1.29, amza2021 1.60-1.65
    uts_inplane=(31.3, 32.9, 40.9),              # amza2021 31.3; martins2024 32.9 (XY), 40.9 (YZ)
    uts_interlayer=(15.3, 15.3, 30.0),           # amza2021 15.3 (vertical); prusament (secondary) 30
    comp_strength=(41.3, 41.3, 98.4),            # amza2021 cube range (lower bound used)
    Tg_C=73.5,                                   # martins2024 DSC
    density=1.27,
    src=("martins2024", "amza2021", "prusament_petg_secondary"),
)
# interlayer / in-plane strength ratio: 15.3/31.3 (amza2021, same printer) .. 30/48.5 (prusament)
K_INTERLAYER = (15.3 / 31.3, 30.0 / 48.5)
# long-term allowable bearing pressure on printed PETG (creep + cyclic): engineering judgement
# = 0.25 x the lower-bound compressive strength (amza2021 41.3 MPa).
PETG_BEARING_ALLOW = 0.25 * 41.3


def _fit_basquin(data, R, uts):
    """Fit log10 N = A + B log10 sigma_ar to fatigue data at load ratio R, where
    sigma_ar is the fully-reversed equivalent amplitude (Goodman with the UTS):
    sigma_ar = sigma_a / (1 - sigma_m / uts). Returns (A, B)."""
    s = np.array([d[0] for d in data])
    n = np.array([d[1] for d in data], float)
    sa = s * (1 - R) / 2
    sm = s * (1 + R) / 2
    sar = sa / (1 - sm / uts)
    B, A = np.polyfit(np.log10(sar), np.log10(n), 1)
    return float(A), float(B)


PETG_BASQUIN = _fit_basquin(PETG_SN_DATA, PETG_SN_R, PETG_UTS_XY)
PETG_SN_RANGE = (min(d[1] for d in PETG_SN_DATA), max(d[1] for d in PETG_SN_DATA))


def petg_life(sigma_a, sigma_m, interlayer=False, k_inter=None, temp_factor=1.0, scatter=1.0):
    """Cycles to failure of printed PETG at amplitude sigma_a, mean sigma_m (MPa).

    Basis: Martins 2024 R = 0.2 tension data refitted on the Goodman-equivalent
    fully reversed amplitude (Goodman with the same series' UTS). Interlayer:
    strengths (amplitude AND the Goodman UTS) scaled by k_inter (default the
    conservative 15.3/31.3 of Amza 2021). temp_factor scales strength for
    temperature. scatter divides the life (e.g. 3 for a ~95 % design curve).
    Compressive mean stress gets no credit (sigma_m < 0 treated as 0).
    Extrapolation beyond 2e5 cycles has no test support: flagged by the caller."""
    k = (K_INTERLAYER[0] if k_inter is None else k_inter) if interlayer else 1.0
    k *= temp_factor
    uts = PETG_UTS_XY * k
    sm = max(sigma_m, 0.0)
    if sigma_a <= 0:
        return math.inf
    if sm + sigma_a >= uts:
        return 1.0
    sar = sigma_a / (1 - sm / uts) / k
    A, B = PETG_BASQUIN
    return 10 ** (A + B * math.log10(sar)) / scatter


# --- POM (moulded gears) --------------------------------------------------------------
POM = dict(E_GPa=2.9, nu=0.35, gear_root_1e6=35.0, gear_root_1e8=22.0, temp_factor_60C=0.75,
           idler_factor=0.7, contact_allow=(40.0, 60.0), uts=65.0, density=1.41, bearing_allow=20.0,
           src=("memory_polymer_gears",))


def pom_gear_life(sigma_peak, temp_factor=1.0, reversed_=False):
    """Cycles to tooth-root failure of a moulded POM gear at peak root stress (MPa),
    on a Basquin line through 35 MPa @ 1e6 and 22 MPa @ 1e8 (memory_polymer_gears)."""
    s1 = POM["gear_root_1e6"] * temp_factor * (POM["idler_factor"] if reversed_ else 1.0)
    s2 = POM["gear_root_1e8"] * temp_factor * (POM["idler_factor"] if reversed_ else 1.0)
    b = math.log10(s1 / s2) / 2.0            # sigma = s1 (N/1e6)^-b
    if sigma_peak <= 0:
        return math.inf
    return 1e6 * (s1 / sigma_peak) ** (1.0 / b)


# --- printed PA / PA-CF (alternative) -------------------------------------------------
PA_CF = dict(uts_inplane=(60.0, 75.0, 90.0), uts_interlayer=(30.0, 35.0, 45.0), E_GPa=(3.0, 4.5, 6.0),
             HDT_C=100.0, src=("memory_polymers",))


def pacf_life(sigma_a, sigma_m, interlayer=False):
    """Printed PA-CF: no S-N data opened. Assumption (labelled): same normalised
    S-N shape as the PETG fit, scaled by the UTS ratio (low ends)."""
    k = (PA_CF["uts_interlayer"][0] if interlayer else PA_CF["uts_inplane"][0]) / PETG_UTS_XY
    return petg_life(sigma_a / k, sigma_m / k)


# --- carbon --------------------------------------------------------------------------
CFRP_TUBE = dict(
    E_GPa=(28.0, 70.0, 120.0),             # easycomp_8x6 28-40 (low); 70 used by structures.py; memory high
    flex_strength=(250.0, 400.0, 1200.0),  # easycomp TDS excerpt 250-400; memory_cfrp high
    tensile_strength=(400.0, 500.0, 1500.0),
    hoop_strength=30.0,                    # memory_cfrp (pultruded, matrix dominated)
    fatigue_ratio_1e7=0.5,                 # memory_cfrp, reversed bending
    Tg_C=80.0, density=1.55,
    src=("easycomp_8x6", "easycomp_tds_secondary", "memory_cfrp"),
)
CF_ROD_1MM = dict(E_GPa=(40.0, 110.0, 140.0), flex_strength=(400.0, 1500.0, 2000.0),
                  fatigue_ratio_1e7=0.5, src=("memory_cfrp", "easycomp_8x6"))
# Pultruded UD carbon rod in torsion: in-plane shear modulus G12 ~4-5 GPa, shear strength
# ~50-70 MPa (memory_cfrp, from memory, not re-checked; low end used).
CF_ROD_SHEAR = dict(G_GPa=(3.5, 4.5, 5.5), shear_strength=50.0, src=("memory_cfrp",))
# Structural two-part epoxy on abraded carbon / aluminium, lap shear (from memory, not
# re-checked): 15-25 MPa at room temperature; 10 MPa taken (low end, thick bond, ageing).
EPOXY_LAP_SHEAR = dict(tau_allow=10.0, src=("memory_misc",))


def cfrp_life(sigma_a, sigma_m, strength):
    """UD carbon/epoxy: log-linear S-N, S/Su = 1 - 0.0714 log10 N (falls to 0.5 at 1e7:
    memory_cfrp), Goodman on the static strength for the mean."""
    if sigma_a <= 0:
        return math.inf
    sar = sigma_a / max(1e-9, 1 - max(sigma_m, 0) / strength)
    r = sar / strength
    if r >= 1:
        return 1.0
    return 10 ** ((1 - r) / 0.0714)


# --- steels ---------------------------------------------------------------------------
STEEL_PIN = dict(Sut=(1500.0, 1800.0, 2000.0), Sy=(1200.0, 1400.0, 1600.0), E_GPa=200.0,
                 src=("memory_shigley",))


def steel_endurance(Sut, ka=0.9, kb=1.0, kf_fretting=1.0):
    """Shigley: Se = ka kb Se', Se' = 0.5 Sut capped at 700 MPa; fretting at press
    fits handled by dividing by kf_fretting (assumed 2)."""
    return ka * kb * min(0.5 * Sut, 700.0) / kf_fretting


def steel_life(sigma_a, sigma_m, Sut, Se):
    """Basquin between 0.9 Sut @ 1e3 and Se @ 1e6 (Shigley), Goodman mean correction,
    infinite life below Se."""
    sar = sigma_a / max(1e-9, 1 - max(sigma_m, 0) / Sut)
    if sar <= Se:
        return math.inf
    f = 0.9 * Sut
    b = -math.log10(f / Se) / 3.0
    a = f * f / Se
    if sar >= f:
        return 1e3
    return (sar / a) ** (1 / b)


def music_wire_uts(d_mm):
    """Minimum tensile strength (MPa) of music wire, interpolated in log d through the
    ASTM A228 values quoted (0.80 mm 2250, 1.00 mm 2150): astm_a228_excerpt."""
    # power law through the two points
    m = math.log(2250 / 2150) / math.log(1.0 / 0.8)
    return 2150.0 * (d_mm / 1.0) ** (-m)


def torsion_spring_endurance(d_mm):
    """Fully reversed bending endurance amplitude (MPa) of an unpeened music-wire torsion
    spring: Zimmerli torsion point (Ssa 241, Ssm 379) converted to bending by /0.577
    (Shigley), then Goodman to R = -1 with Sut (memory_shigley)."""
    sut = music_wire_uts(d_mm)
    sa, sm = 241 / 0.577, 379 / 0.577
    return sa / (1 - sm / sut)


def spring_life(sigma_a, sigma_m, d_mm):
    """Music wire in bending: Basquin from 0.75 Sut @ 1e3 to the endurance @ 1e7
    (assumed knee), Goodman mean correction."""
    sut = music_wire_uts(d_mm)
    se = torsion_spring_endurance(d_mm)
    sar = sigma_a / max(1e-9, 1 - max(sigma_m, 0) / sut)
    if sar <= se:
        return math.inf
    f = 0.75 * sut
    if sar >= f:
        return 1e3
    b = math.log10(se / f) / 4.0
    return 1e3 * (sar / f) ** (1 / b)


def compression_spring_life(tau_a, tau_m, d_mm):
    """Music-wire compression spring (shear, Wahl-corrected stresses, MPa): infinite
    life under the Zimmerli/Goodman line (Ssa 241, Ssm 379, Ssu = 0.67 Sut); above
    it a Basquin line from 0.9 Ssu at 1e3 to that endurance at 1e7 (assumed knee).
    memory_shigley."""
    ssu = 0.67 * music_wire_uts(d_mm)
    sse = 241.0 / (1 - 379.0 / ssu)
    sar = tau_a / max(1e-9, 1 - max(tau_m, 0) / ssu)
    if sar <= sse:
        return math.inf
    f = 0.9 * ssu
    if sar >= f:
        return 1e3
    b = math.log10(sse / f) / 4.0
    return 1e3 * (sar / f) ** (1 / b)


BEARINGS = {  # (Cr, C0r) N, source
    "MR85ZZ": (305.0, 131.0, "nsk_mr85"),
    "MR128ZZ": (463.0, 218.0, "skd_mr128"),
    "683ZZ": (560.0, 180.0, "memory_bearings"),
    "MR105ZZ": (475.0, 168.0, "nsk_catalogue"),
    "685ZZ": (790.0, 281.0, "nsk_catalogue"),
    "F685ZZ": (790.0, 281.0, "nsk_catalogue"),
    "F695ZZ": (1190.0, 430.0, "nsk_catalogue"),
    "694ZZ": (1050.0, 345.0, "nsk_catalogue"),
    "F694ZZ": (1050.0, 345.0, "nsk_catalogue"),
    "MR148ZZ": (900.0, 385.0, "nsk_catalogue"),
    "F684ZZ": (705.0, 225.0, "nsk_catalogue"),
    "F696ZZ": (1910.0, 670.0, "nsk_f696_f688"),
    "F688ZZ": (1770.0, 710.0, "nsk_f696_f688"),
    "6800ZZ": (1890.0, 840.0, "nsk_6800"),
}
BEARING_MASS_G = {"F695ZZ": 2.6, "F685ZZ": 2.1, "685ZZ": 1.96, "694ZZ": 1.75, "MR148ZZ": 2.16,
                  "MR105ZZ": 1.3, "F696ZZ": 4.26, "F688ZZ": 4.47, "6800ZZ": 5.0}   # NSK page masses where given (685, 694, MR148); flanged +0.1-0.2 g est.

# --- sheet materials and brass (memory_sheet) -------------------------------------------
CF_PLATE = dict(uts=400.0, bearing=300.0, E_GPa=45.0, density=1.55, src=("memory_sheet",))
G10 = dict(uts=250.0, bearing=200.0, E_GPa=18.0, density=1.85, src=("memory_sheet",))
BRASS = dict(Sy=250.0, src=("memory_sheet",))
# printed PA-CF long-term bearing pressure: same judgement as PETG (0.25 x compressive), with
# the compressive strength taken equal to the low in-plane UTS (memory_polymers): 0.25 x 60
PACF_BEARING_ALLOW = 0.25 * 60.0


def source_list():
    return {k: dict(v) for k, v in SOURCES.items()}


# --- aluminium 6061-T6 (memory_metals: from memory, not re-checked) ----------------------
AL6061 = dict(Sut=310.0, Sy=276.0, Se_5e8=96.0, E_GPa=69.0, density=2.70, src=("memory_metals",))


def al_life(sigma_a, sigma_m, Sut=AL6061["Sut"], Se=AL6061["Se_5e8"] * 0.7):
    """Aluminium has no endurance limit: Basquin between 0.9 Sut @ 1e3 and Se @ 5e8
    (Se x 0.7 for a machined surface, judgement), Goodman mean correction."""
    sar = sigma_a / max(1e-9, 1 - max(sigma_m, 0) / Sut)
    if sar <= 0:
        return math.inf
    f = 0.9 * Sut
    if sar >= f:
        return 1e3
    b = math.log10(Se / f) / math.log10(5e8 / 1e3)
    return 1e3 * (sar / f) ** (1 / b)


# --- aluminium 7075-T6 and through-hardened gear steel (from memory, not re-checked) ------
# The material-data pages tried on 2026-12-09 did not open; these are handbook values
# from memory and are marked so in every check row that uses them.
AL7075 = dict(Sut=572.0, Sy=503.0, Se_5e8=159.0, E_GPa=71.7, density=2.81, HB=150,
              bearing_allow=0.6 * 503.0, src=("memory_metals_7075",))


def al7075_life(sigma_a, sigma_m):
    """al_life with the 7075-T6 numbers (Se x 0.7 machined surface, judgement)."""
    return al_life(sigma_a, sigma_m, Sut=AL7075["Sut"], Se=AL7075["Se_5e8"] * 0.7)


# Through-hardened alloy steel spur gear (e.g. 4140 / 42CrMo4 Q&T ~300 HB), AGMA-style
# allowables from memory: bending St ~ 0.533 HB + 88 MPa (grade 1), contact
# Sc ~ 2.22 HB + 200 MPa (grade 1), both at 1e7 cycles, 99 % reliability.
STEEL_GEAR = dict(HB=300.0, St=0.533 * 300 + 88.0, Sc=2.22 * 300 + 200.0, E_GPa=206.0, density=7.85,
                  Sut=1000.0, src=("memory_agma",))


def steel_gear_life(sigma_peak, St=STEEL_GEAR["St"]):
    """Cycles to tooth-root failure: St at 1e7, slope of the AGMA YN curve (N^-0.0178
    beyond 1e7, N^-0.1 between 1e3 and 1e7: approximate, from memory)."""
    if sigma_peak <= 0:
        return math.inf
    if sigma_peak <= St * (1e10 / 1e7) ** -0.0178:
        return math.inf
    if sigma_peak <= St:
        return 1e7 * (sigma_peak / St) ** (-1 / 0.0178)
    return max(1e3, 1e7 * (sigma_peak / St) ** (-1 / 0.1))
