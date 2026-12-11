"""Shared pieces of the crow-hardware flight study (tools/crow_hw_flight/).

* ``load_spec(mass)``: the candidate model ``crow_hw/model.yaml`` (the crow
  hardware as now designed), with the mass as a parameter.
* ``make_sim(spec, aero, tip)``: a :class:`ornizoo.sim.Simulation` of it with

  - ``aero`` "quasi_steady" (the official default) or "unsteady"
    (``ornizoo.unsteady`` with the wing-inertia term off: the hardware's wing
    inertia and flap spring are already in the drivetrain's battery-power map
    below, so counting them again in the air power would double them);
  - ``tip`` "ideal" (the simulator's prescribed feathering on all 8 strips)
    or "asbuilt" (the three outer strips, blades 6-8 beyond the spar end,
    do not feather: they take the net twist the hardware analysis predicts,
    -2.0 / -7.6 / -8.0 deg at the cruise feather amplitude of 20 deg, i.e.
    gains -0.10 / -0.38 / -0.40 instead of +1.09 / +1.25 / +1.42;
    hardware/crow/DESIGN.md 6.4);
  - the power governor set to the drive's full-throttle air power instead of
    the zoo's 100 W/kg fairness rule.

  Nothing in ``ornizoo/`` is changed: the per-strip gain is set on this
  Simulation's own kinematics object after it is built.
* ``battery_power(p_air)`` and ``endurance_min(p_batt)``: the drivetrain's
  time-domain results (hardware/crow/data/drivetrain_td.json, read-only)
  turned into a map from the mean aerodynamic power to battery power, and
  the pack's usable energy into minutes.
* ``tunnel(...)``: a wind-tunnel average like ``ornizoo.sim.wind_tunnel`` but
  on a Simulation from ``make_sim`` (so the as-built tip is honoured).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

from ornizoo.controller import Command, CommandIndex as C
from ornizoo.spec import ModelSpec
from ornizoo.unsteady import AeroOptions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_DIR = HERE / "crow_hw"
MODEL_YAML = MODEL_DIR / "model.yaml"
DRIVE_JSON = ROOT / "hardware" / "crow" / "data" / "drivetrain_td.json"

G = 9.81
DEG = math.pi / 180.0
MASS = 0.75

# Firmware flap-rate cap and the drive's full-throttle rate (drivetrain_td.json).
F_CAP = 5.6
F_BURST = 7.5
# Blades 6-8 (the 3 outer strips): net twist / 20 deg of feather amplitude.
ASBUILT_OUTER_GAIN = (-2.0 / 20.0, -7.6 / 20.0, -8.0 / 20.0)
# Unsteady model as used here: everything on except the wing inertia.
UNSTEADY_NO_INERTIA = AeroOptions(inertia=False)


def load_spec(mass: float = MASS) -> ModelSpec:
    data = yaml.safe_load(MODEL_YAML.read_text(encoding="utf-8"))
    data["mass"] = float(mass)
    return ModelSpec.from_dict(data, MODEL_DIR)


def apply_tip(sim, tip: str) -> None:
    """Per-strip feather gain: "ideal" keeps the yaml's, "asbuilt" replaces the
    three outer strips' gains by the hardware's (wrong-sign) net twist."""
    if tip == "ideal":
        return
    if tip != "asbuilt":
        raise ValueError(f"tip must be 'ideal' or 'asbuilt', got {tip!r}")
    kin = sim.kin
    gain = kin.gain.copy()
    gain[:, -3:] = np.array(ASBUILT_OUTER_GAIN)[None, :]
    kin.gain = gain
    kin.twisted = True


def _drive_points():
    d = json.loads(DRIVE_JSON.read_text(encoding="utf-8"))
    res = d["cases"]["design"]["results"]
    pts = []
    for case in res.values():
        for key in ("held", "full_throttle"):
            h = case.get(key)
            if isinstance(h, dict) and "P_air_W" in h:
                pts.append((h["P_air_W"], h["P_batt_W"], h["freq"]))
    pts.sort()
    return d, np.array(pts)


_DRIVE, _PTS = _drive_points()
# Battery power = a + b * air power: a straight-line fit through the
# drivetrain's six design points (cruise, cap and full throttle at 8 and 10 m/s).
_B, _A = np.polyfit(_PTS[:, 0], _PTS[:, 1], 1)
P_AIR_FULL_THROTTLE = float(_PTS[:, 0].max())     # W of air power the drive can deliver
_END = _DRIVE["endurance"]
V_PACK = _END["P_batt_drive_W"] / _END["I_batt_drive_A"]        # V, mean pack voltage
I_AUX = _END["I_batt_total_A"] - _END["I_batt_drive_A"]         # A, servos + avionics
USABLE_AH = _END["usable_Ah"]


def battery_power(p_air: float) -> float:
    """Battery power of the flap drive (W) for a mean aerodynamic power (W)."""
    return 0.0 if p_air <= 0 else float(_A + _B * p_air)


def endurance_min(p_batt: float) -> float:
    """Minutes on the usable pack capacity, servos and avionics included."""
    return 60.0 * USABLE_AH / (p_batt / V_PACK + I_AUX)


def make_sim(spec: ModelSpec, aero: str = "quasi_steady", tip: str = "ideal", wind=None,
             record: bool = True, power_limit: float | None = None):
    from ornizoo.sim import Simulation
    model = UNSTEADY_NO_INERTIA if aero == "unsteady" else "quasi_steady"
    sim = Simulation(spec, wind=wind, record=record, aero_model=model)
    apply_tip(sim, tip)
    sim._power_limit = P_AIR_FULL_THROTTLE if power_limit is None else power_limit
    return sim


def tunnel(spec: ModelSpec, command: Command, V: float, pitch: float, aero="quasi_steady",
           tip="ideal", cycles: int = 4, settle_beats: int = 3):
    """Body held at ``pitch`` (rad) moving level at ``V`` (m/s) through still
    air. Returns (world-frame force without gravity (3,), body torque (3,),
    mean air power W)."""
    from ornizoo.kinematics import quat_from_euler
    import mujoco
    sim = make_sim(spec, aero, tip, record=False)
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, quat_from_euler(0.0, pitch, 0.0))
    R = R.reshape(3, 3)
    sim.reset(vel=(V, 0.0, 0.0), euler=(0.0, pitch, 0.0))
    target = np.clip(command.to_array(spec.defaults), sim._lo, sim._hi)
    sim._set_filtered_command(target)
    f = target[C.FREQ]
    n_settle = round(settle_beats / f / sim.dt) if f > 0 else round(0.6 / sim.dt)
    n_avg = round(cycles / f / sim.dt) if f > 0 else round(0.2 / sim.dt)
    for n, keep in ((n_settle, False), (n_avg, True)):
        wrench = np.zeros(6)
        e0 = sim.energy_used
        done = 0
        while done < n:
            chunk = min(sim.substeps, n - done)
            wrench += sim._advance(target, chunk, integrate=False)
            done += chunk
    wrench /= n_avg
    return R @ wrench[:3], wrench[3:], (sim.energy_used - e0) / (n_avg * sim.dt)


def trim_table(rows, bias=None) -> dict:
    """Controller trim table from trim.py results: per airspeed the converged
    point of least air power (or the one at ``bias`` deg if given)."""
    out = {"V": [], "freq": [], "pitch_deg": [], "elevator_deg": [], "bias_deg": [], "p_air": []}
    for V in sorted({r["V"] for r in rows if "V" in r}):
        cand = [r for r in rows if r.get("V") == V and r.get("converged")]
        if bias is not None:
            cand = [r for r in cand if abs(r["bias_deg"] - bias) < 1e-6]
        if not cand:
            continue
        best = min(cand, key=lambda r: r["p_air"])
        for k in ("freq", "pitch_deg", "elevator_deg", "bias_deg", "p_air"):
            out[k].append(best[k])
        out["V"].append(V)
    return out
