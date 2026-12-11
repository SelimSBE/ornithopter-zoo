# Physics model

This page describes exactly what the simulator computes, for contributors who
want to understand it or improve it. Everything here is taken from the code:

| Topic | File |
|---|---|
| Model file, fairness rules, derived quantities | `ornizoo/spec.py` |
| Wing kinematics, attitude conventions | `ornizoo/kinematics.py` |
| Blade-element aerodynamics, tail, fuselage, power | `ornizoo/aero.py` |
| Optional unsteady aerodynamic model | `ornizoo/unsteady.py`, `ornizoo/aero_validation.py` |
| Optional cross-check against Ptera Software | `ornizoo/reference/ptera_bridge.py`, `tools/ptera_runner.py`, `tools/ptera_compare.py` |
| Engine: MuJoCo body, actuator filter, governor, battery | `ornizoo/sim.py` |
| Wind fields | `ornizoo/wind.py` |

If this page and the code disagree, the code is right. Please open an issue so
the page can be fixed.

## Contents

1. [Overview](#overview)
2. [Frames and angle conventions](#frames-and-angle-conventions)
3. [Time stepping and the actuator filter](#time-stepping-and-the-actuator-filter)
4. [Wing kinematics](#wing-kinematics)
5. [Blade-element aerodynamics](#blade-element-aerodynamics)
6. [Induced velocity](#induced-velocity)
7. [Wing mechanisms](#wing-mechanisms)
8. [Tail and fuselage](#tail-and-fuselage)
9. [Power accounting](#power-accounting)
10. [Power governor](#power-governor)
11. [Battery](#battery)
12. [Wind](#wind)
13. [Measuring forces: the wind tunnel](#measuring-forces-the-wind-tunnel)
14. [Fairness rules on model.yaml](#fairness-rules-on-modelyaml)
15. [Unsteady aerodynamic model (optional)](#unsteady-aerodynamic-model-optional)
16. [Reference solver: 2-D discrete-vortex method (offline)](#reference-solver-2-d-discrete-vortex-method-offline)
17. [Reference solver: Ptera Software, 3-D unsteady vortex lattice (optional, offline)](#reference-solver-ptera-software-3-d-unsteady-vortex-lattice-optional-offline)
18. [Upstroke wing folding (study, larger-wing crow)](#upstroke-wing-folding-study-larger-wing-crow)
19. [Slow flight, hover and landing (study, 750 g crow)](#slow-flight-hover-and-landing-study-750-g-crow)
20. [Known limitations and what higher fidelity would add](#known-limitations-and-what-higher-fidelity-would-add)

For designing wings with these mechanisms, see the contributor guide
[wing-design.md](wing-design.md).

## Overview

MuJoCo integrates **one free rigid body**, the fuselage. Its origin is the
centre of mass (CoM), and it carries the model's whole `mass` and diagonal
inertia. Above a ground plane, gravity is `9.81 m/s²` and the integrator is
`implicitfast`.

The **wings are massless and kinematically prescribed**: they move exactly as
the filtered command says, whatever the loads. At every physics step, the
engine computes the aerodynamic force and torque from the wings, the tail
surfaces and the fuselage. It applies them to the body as an external wrench
(`data.xfrc_applied`) and calls `mj_step`. The wings in the viewer are mocap
bodies with no collision. They are only drawings, like the rest of the
visual model (`ornizoo/visuals.py`, chosen by the optional `visual:` block of
`model.yaml`): meshes without mass or contacts on the fuselage, which itself
collides with the ground through an invisible capsule of `body.length` and
`body.radius`.

Why massless, prescribed wings? A single rigid body keeps the simulation fast
and simple, and it lets controllers command wing motion directly. The cost is
that wing inertia and the power needed to accelerate the wings are ignored
(see [limitations](#known-limitations-and-what-higher-fidelity-would-add)).

The episode counts as a **crash** after any physics step in which the fuselage
capsule touches the ground (`ncon > 0`), the altitude is not finite, or MuJoCo
raises its "bad acceleration" warning.

## Frames and angle conventions

- **World frame:** z up, gravity along -z. Metres, seconds.
- **Body frame:** x forward (nose), y left, z up, origin at the CoM.
- **Units:** angles are radians in Python and degrees in `model.yaml`. `freq` is
  in Hz.
- **Attitude:** `R` is the body-to-world rotation matrix, and its columns are
  the body axes expressed in the world frame. The Euler angles in
  `Observation.euler` are

  ```
  roll  = atan2(R[2,1], R[2,2])   > 0 = right wing down
  pitch = asin(R[2,0])            > 0 = nose UP
  yaw   = atan2(R[1,0], R[0,0])   > 0 = nose turned left of world +x
  R = Rz(yaw) @ Ry(-pitch) @ Rx(roll)
  ```

- **Angular velocity** `Observation.omega` is in the body frame, and its signs
  follow the right-hand rule about the body axes:

  ```
  omega[0] > 0  rolls the right wing down      (same sign as roll rate)
  omega[1] > 0  pitches the nose DOWN          (OPPOSITE sign to pitch rate)
  omega[2] > 0  yaws the nose left             (same sign as yaw rate)
  ```

  Torques `T` use the same convention. `T_y > 0` is a nose-down torque.
- **Airspeed** `Observation.airspeed = R.T @ (vel - wind)` is the body velocity
  relative to the local air, in the body frame. Flying forward in still air
  gives `airspeed[0] > 0`.

## Time stepping and the actuator filter

The controller runs at `control_rate` Hz. By default this is `4 * f_max`,
clamped to the range 100–500 Hz. Each control period is split into `substeps`
physics steps:

```
dt_max     = min(1 ms, 1 / (40 * f_max))
substeps   = ceil((1 / control_rate) / dt_max)
physics_dt = 1 / (control_rate * substeps)
```

So the physics step is never longer than 1 ms or 1/40 of the fastest wingbeat,
and it divides the control period exactly.

**Command processing**, once per control step:

1. Fields left as `None` take their `defaults:` value. Then every field is
   clipped to the model's `limits:`. Signed fields are clipped to ±limit,
   `freq` to `[0, f_max]` and `stroke_amp` to `[0, stroke_amp_max]`.
   `elevator` and `rudder` are clipped to 0 when the model has no such surface,
   and `fore_aft_amp_diff` is clipped to 0 with only one wing pair.
2. Every field passes through a first-order low-pass filter with time constant
   `actuator_tau` (default and minimum `1 / (2 f_max)`). It is integrated
   exactly per physics step `k` of the period:

   ```
   cmd_k = target + (cmd_0 - target) * exp(-k * dt * r / actuator_tau)
   ```

   `r = 1` for most fields. For the fields that move the wing strips
   (`stroke_amp`, `stroke_amp_diff`, `stroke_offset`, `stroke_offset_diff`,
   `stroke_plane`, `fore_aft_amp_diff`) `r = g`, the power-governor factor
   (see [Power governor](#power-governor)), so a power-limited model also
   moves those more slowly. With `g = 1` (power below the limit) every field
   uses the same filter.

3. The wingbeat phase advances with the filtered frequency times the governor
   factor `g` (see [Power governor](#power-governor)):

   ```
   f_eff,k = cmd_k[freq] * g
   phase_k = phase_0 + 2 pi * dt * sum_{j<=k} f_eff,j      (mod 2 pi)
   ```

Because the target command is constant over a control period, the whole wing
motion for that period is computed in advance (vectorised). Only the
body-state-dependent part of the aerodynamics is evaluated step by step.

## Wing kinematics

A model has one or two wing **pairs**. The geometry in `model.yaml` describes
the left wing, and the right wing is its mirror image in the body x-z plane.
In the formulas below, `s = +1` for a left wing and `s = -1` for a right one.
`y` is the body y axis.

### Per-wing parameters from the command

The "_diff" fields are always **left minus right**, so each wing gets ±diff/2.
`fore_aft_amp_diff` is **front pair minus rear pair**. `p = +1` for the first
(front) pair and `-1` for the second, and it is ignored with one pair.

```
amplitude    A     = stroke_amp + s * stroke_amp_diff / 2 + p * fore_aft_amp_diff / 2
                     (then clipped to [0, stroke_amp_max])
offset       phi0  = stroke_offset + s * stroke_offset_diff / 2
feather bias theta_b = feather_neutral + feather_bias + s * feather_bias_diff / 2
feather amp  theta_a = feather_amp + s * feather_amp_diff / 2
stroke plane beta  = stroke_plane_deg (model.yaml) + stroke_plane (command)
```

### Stroke plane

```
t = ( cos beta, 0, sin beta)     in-plane "forward/up" axis
n = (-sin beta, 0, cos beta)     stroke-plane normal
```

`beta = 0` is a horizontal stroke plane, where the wings sweep fore and aft as
in a hovering hummingbird. `beta = 90°` means the wings beat up and down, as in
a bird in cruise.

### Stroke and feather angles

The wing's phase is `ph = phase + phase_offset_deg` of its pair. Then

```
phi(t)   = phi0 + A * sin(ph)
theta(t) = theta_b + theta_a * tanh(k * cos(ph)) / tanh(k)       k = flip_sharpness
```

At `ph = 0` the stroke is at its centre and increasing. At `ph = pi/2` it is at
its maximum, and that is where the feather term passes through zero: the wing
"flips" at stroke reversal. A large `k` (for example 3) gives a quick,
insect-like flip with a nearly constant angle mid-stroke. A small `k` (for
example 0.1) gives sinusoidal feathering. `Observation.phase` is `phase`
without the pair offset. The optional wing key `feather_phase_deg` (±90,
default 0) replaces `cos(ph)` by `cos(ph + feather_phase)`: the flip leads
the stroke reversal by that angle (advanced rotation) or lags it when
negative; the stroke itself is unchanged.

### Wing frame

```
span direction   s_hat = cos(phi) * s*y + sin(phi) * t
sweep direction  e_phi = -sin(phi) * s*y + cos(phi) * t        (= d s_hat / d phi)
chord direction  c_hat = cos(theta) * e_phi + sin(theta) * n   (trailing edge -> leading edge)
wing normal      n_hat = cos(theta) * n - sin(theta) * e_phi
```

`phi > 0` swings both tips towards `+t`, that is forward (horizontal stroke) or
up (vertical stroke). `(s_hat, c_hat, n_hat)` is orthonormal, and
`n_hat = s * (c_hat x s_hat)`, so the two wings are exact mirror images.
Symmetric commands produce no side force, roll or yaw.

Typical settings:

- **Hover (hummingbird style):** `feather_neutral = 90°`,
  `feather_amp = -(90° - alpha_mid)`. Mid-stroke, the chord lies along the
  sweep direction with the leading edge raised by `alpha_mid`, and it flips at
  each reversal.
- **Bird style:** `feather_neutral = -90° + incidence` (chord along +x).
  `feather_amp` then acts as a twist that changes sign between downstroke and
  upstroke.

### Flapping velocity

The position `p_i` of every strip centre is computed at every physics step.
Its flapping velocity `w_i` is the backward finite difference of `p_i`
between consecutive physics steps, so it includes every motion of the strip,
whatever caused it: the wingbeat, changes of `stroke_amp`, `stroke_offset`,
`stroke_plane` and their differentials, and the fold of a hand (see
[Wing mechanisms](#wing-mechanisms)), including the swing of a folded hand
when the wing feathers. On a straight (unfolded) wing the strip centres lie
on the span axis through the hinge, `p_i = root + r_i s_hat`, and
`w_i = r_i d s_hat/dt`. Rotation about the span axis (feathering of a
straight wing) gives those points no velocity: the feathering rate itself
produces no aerodynamic force and does no work (see
[Power accounting](#power-accounting) and the limitations).

## Blade-element aerodynamics

Each wing is divided into `strips` equal-width spanwise strips (default 8,
allowed 2–32). Strip `i` sits at `r_i = (i + 1/2) / N * span`, and its area is
`c(r_i) * span / N`. The local chord `c(r)` keeps the given mean chord `c_bar`:

```
linear      c(r) = c_root * (1 + (taper - 1) * r / span),   c_root = 2 c_bar / (1 + taper)
elliptical  c(r) = (4 c_bar / pi) * sqrt(1 - (r / span)^2)           (taper ignored)
```

### Air velocity at a strip

```
air  = R.T @ (wind(CoM) - vel)                       body frame, air relative to the CoM
u_i  = air + v_i - omega x p_i - w_i                 v_i: induced velocity (wing strips only)
u_c  = u . c_hat        u_n = u . n_hat              (the spanwise component is discarded)
|u|  = sqrt(u_c^2 + u_n^2)
```

Here `u` is the velocity of the air relative to the strip. It includes the
body's translation and rotation, the wind, the flapping motion and the
wings' own downwash `v_i` (see [Induced velocity](#induced-velocity)).

### Flat-plate force

```
alpha = atan2(u_n, -u_c)                              angle of attack
CL    = CL_max * sin(2 alpha)
CD    = CD0 + (CD_max - CD0) * sin^2(alpha)
l_hat = (u_n * c_hat - u_c * n_hat) / |u|             perpendicular to u
dF    = 1/2 * rho * |u|^2 * c dr * (CL * l_hat + CD * u_hat),     rho = 1.225 kg/m^3
```

Air arriving at the leading edge with a small positive `alpha` (`u_n > 0`, so
the air hits the `-n_hat` face) gives a force mostly along `+n_hat`. Drag acts
along the air velocity. Lift and drag both lie in the `(c_hat, n_hat)` plane.

`CL_max`, `CD_max` and `CD0` come from the `aero:` section of `model.yaml`
(defaults 1.8, 3.0 and 0.05). A wing pair may override `CD0`. These are the
usual flat-plate curve shapes of simple flapping-wing models. They are defined
for every angle of attack, including the very high ones near stroke reversal.
The model authors choose the coefficients within physically motivated bounds
(`CL_max` ≤ 1.8, `CD_max` ≥ 2.0 and ≥ `CL_max`, `CD0` ≥ 0.03; see
[Fairness rules](#fairness-rules-on-modelyaml)), so the leaderboards compare
designs under each author's stated assumptions, within the same limits.

This is the `rigid` surface without camber. Cambered, membrane and
feathered surfaces modify it (see [Wing mechanisms](#wing-mechanisms)).

The strip forces are summed into a force and a torque about the CoM, using
`p_i x dF_i`, in the body frame. Internally, the air velocity
is linear in the body state, so the code precomputes one matrix per physics
step. The module docstring of `aero.py` explains this optimisation.

## Induced velocity

The wings accelerate the air they push on. The engine models this with one
uniform **induced velocity** `v_i` (body frame) that is added to the air seen
by every wing strip (not by the tail or the fuselage). It follows Glauert's
momentum theory, so the same equations give the actuator-disc downwash in
hover and the elliptic-wing downwash (Prandtl induced drag) in forward
flight. At every physics step, with `F` the total force of the wing strips:

```
1. cycle filter      F_bar += a (F - F_bar),  a = 1 - exp(-dt * 2 max(f, 5 Hz))
                     (half a wingbeat; 0.1 s when not flapping)
2. disc              T = |F_bar|,  d = -F_bar / T           (direction of the downwash)
3. momentum          v_h^2 = T / (2 rho A)
                     V_c = air . d,  V_p = |air - V_c d|    (through-flow, edgewise flow)
                     v_ss = v_h * u(V_c / v_h, V_p / v_h), with u from
                     u^2 ((x + u)^2 + p^2) = 1             (x >= 0: normal working state)
4. lag (Pitt-Peters) v_i += (1 - exp(-dt / tau)) (v_ss d - v_i),
                     tau = 0.42 R / max(|air + v_ss d|, 0.2 m/s),  R = sqrt(A / pi)
5. clamp             |v_i| <= 50 m/s
```

**Momentum area `A`**, computed once per control period for each wing pair:

```
A_pair = Phi R_tip^2 (1 - w) + pi R_span^2 w,   w = J^2 / (0.3^2 + J^2),  >= the pair's exposed planform
  Phi    = min(pi, 2 * stroke_amp)              swept angle (peak to peak)
  R_tip  = |root_y| + hinge-to-tip distance     (shorter when the hand folds)
  R_span = |root_y| + lateral reach of the wing (b/2 for a spread wing)
  J      = V_edge / (4 f stroke_amp R_tip)      advance ratio; w = 1 when not flapping
```

In hover (J = 0) `A` is the area swept by the wings; in fast forward flight
or gliding it is the Prandtl disc `pi b^2 / 4` over the wingspan `b`, which
gives exactly the elliptic induced drag `L^2 / (q pi b^2)`. Two wing pairs
share their air: `A` is the area of the union of their two discs (centres at
the pair hinges), so tandem pairs get less than twice the area.

**Descent through the own wake.** For `x = V_c / v_h < 0` (air coming up
through the disc) momentum theory has no valid solution between `x = -2` and
0 (vortex-ring state). The engine holds `u = 1` (the hover value) there and
uses the windmill-brake root `u = -x/2 - sqrt(x^2/4 - 1)` below `x = -2`,
taking the smaller of that and the edgewise solution, so `u` is continuous
and never NaN. At `T -> 0` the downwash decays to 0 with the lag; `V -> 0`
is regular.

Every coefficient: `0.3` (J at which the area is half-way between swept area
and span disc) is the advance ratio at which flapping-wing and rotor wakes
change from a hover-like to a forward-flight-like structure (J ≈ 0.1–0.5 in
the literature); `0.42 R / V` is the Pitt-Peters apparent-mass time
constant `8 R / (3 pi V)`; the half-wingbeat cycle filter removes the
within-stroke force reversal of hover wings (a disc carries the mean
thrust); 5 Hz floor = 0.1 s, a wing's wake settles within a few chord
lengths in glide; 50 m/s clamp is never reached in normal flight (it only
guards pathological states).

**Validation** (`tests/test_mechanisms.py`, `pytest -s`):

| Check | Simulation | Theory |
|---|---|---|
| Induced drag of the test bird (0.66 m span, 12 m/s glide) at equal lift, α = 3° | 0.0097 N | `L^2/(q pi b^2)` = 0.0099 N (e = 1.03) |
| same at α = 5° | 0.0279 N | 0.0274 N (e = 0.98) |
| Hover downwash of the 19 g test hoverer (137 cm² swept) | 2.06 m/s | `sqrt(T / 2 rho A)` = 2.09 m/s |
| Its induced power `T v_i` | 0.303 W | actuator disc `T^1.5 / sqrt(2 rho A)` = 0.308 W |
| Its total hover power, figure of merit | 1.15 W, FM 0.27 | (flat plates with CD_max = 3 have a large profile power) |
| Autorotation sink, hummingbird (stopped flat wings, spinning, still air) | 3.97 m/s (old engine 2.46) | ≈ 1.8 `v_h` = 3.5 m/s on the span disc |
| Autorotation sink, dragonfly | 2.91 m/s (old engine 1.85) | ≈ 2.7 m/s |

The sink rates are slightly above the ideal momentum value, as they should
be with profile losses. Cost: roughly 10-25 % more time per physics step
(measured on the crow, 290-335 µs without and 325-415 µs with, on a busy
machine; the area is computed once per control period).

## Wing mechanisms

Every wing pair may declare optional mechanisms (keys of a `wings:` entry,
all optional; the defaults give the plain rigid flat wing). Commands that
drive them are part of `Command` (see `ornizoo/controller.py` for the sign
table). One table of what they cost:

| Mechanism | Keys (bounds) | Command | Aerodynamic cost | Mass floor (added to `min_mass`) |
|---|---|---|---|---|
| plain rigid wing | `surface: rigid`, `camber_deg` (±10) | – | – | 0.30 kg/m² of wing |
| membrane | `surface: membrane`, `camber_deg` (0..10, billow at full load) | – | CD0 + 0.01; camber lags the load | 0.30 kg/m² of wing |
| feathers with valves | `surface: feathered`, `permeability` (0..0.8), `valve_from` (0..0.95, default 0) | – | CL_max × (1 − 0.2 p), CD0 + 0.02 p | 0.38 kg/m² + 0.2 g per wing |
| static twist | `twist_root_deg`, `twist_tip_deg` (±30) | – | – | – |
| spanwise feather gain | `feather_root_gain`, `feather_tip_gain` (0..1.5) | – | – | – |
| feather-flip phase | `feather_phase_deg` (±90, default 0) | – | – | – |
| stroke deviation | `stroke_deviation_deg` (0..40, peak-to-peak), `stroke_deviation_phase_deg` (±180) | – | the motion is paid for like any strip motion (not counted in the tip-speed limit) | – |
| folding wrist | `wrist` (0.2..0.8 of the span), `fold_max_deg` (≤ 75), `fold_rate_max_deg_s` (≤ 3000, default 600) | `fold`, `fold_diff`, `fold_stroke` | the fold motion is paid for like any strip motion | 0.5 g per wing + 0.06 kg/m² of wing |
| fanning tail | `tail.fan_min` (≥ 0.5), `tail.fan_max` (≤ 2.5) | `tail_fan` | – (the tail's force scales with its area) | 0.3 g + 0.3 kg/m² × h_area × (fan_max − fan_min) |
| hinge springs | `spring.flap_stiffness`, `spring.feather_stiffness` (≥ 0), rest angles, `spring.loss` (≥ 0.05) | – | unsteady model only: a hinge torque storing and returning wing energy, with losses ([spring rule](#elastic-recovery-the-spring-rule)) | largest storable energy / 1000 J/kg |

`mass ≥ min_mass` is checked at load time; with plain wings it is the old
wing-loading rule (0.3 kg/m²). The densities: 0.3 kg/m² is the lightest wing
structure of the zoo's size range (insect and small-bird wings are 0.1–0.5
kg/m² of planform); feather vanes overlap 2–3 times and carry shafts (+27 %);
a wrist hinge and its drive are ~0.5 g at this scale, and the longer, stiffer
hand spar adds 20 % of the wing structure; a tail fan needs extra feathers or
ribs for the extra area plus a spreading mechanism.

### Camber, membrane, feather valves

The surface force generalises the flat plate (all three use the same
`CL_max`, `CD_max`, `CD0`):

```
CL = CL_max * k * sin(2 alpha + 2 delta)
CD = CD0 + (CD_max - CD0) * sin^2(alpha + delta)
k  = 1 + 0.4 * sin(2 delta) * l          peak factor, l = load side in [-1, 1]
```

- **Rigid camber** `delta = camber_deg`: the zero-lift angle moves to
  `-delta`; the lift peak is higher on the cambered side (l > 0) and lower on
  the other. `0.4`: a 9 % cambered plate reaches about 1.3× the flat plate's
  peak lift at low Reynolds numbers.
- **Membrane** `delta = camber_deg * l_m`: the membrane billows towards the
  loaded side, `l_m -> tanh(sin(alpha) / sin 15°)`, with a lag of 2 chord
  lengths of travel (`a = 1 - exp(-dt |u| / (2 c))` per step). So it is
  symmetric (no preferred side, unlike rigid camber), gives more lift per
  angle of attack on both strokes, and costs CD0 + 0.01 (flutter and the
  loose trailing edge). 15°: membrane wings reach their full billow at
  moderate angles of attack; 2 chords: the membrane's response time is of
  the order of the convective time.
- **Feathers with valves** (`permeability p`): when air presses on the upper
  surface (`alpha < 0`, the upstroke of a bird) the feathers separate and let
  it through. The pressure forces (lift and the `CD_max` part of drag; not
  the skin friction) are multiplied by `1 - p * open`,
  `open = (1 - tanh(sin(alpha) / sin 3°)) / 2`, smooth over a few degrees.
  Closed valves are not perfect: `CL_max × (1 − 0.2 p)` and `CD0 + 0.02 p`
  (gaps and shafts). Measured on the test bird gliding at ±6°: lift
  +2.20 N vs −0.79 N with p = 0.8 (rigid ±2.57 N). `valve_from` (span
  fraction, default 0 = the whole wing) restricts the valves and their closed-valve
  leakage to the strips whose centre lies
  at or outboard of it: one-way outer feathers (slats) on an otherwise
  rigid wing (the mass floor still counts the whole wing as feathered). At
  0 the numbers are unchanged.

### Twist

The feather angle of strip `i` is `theta(phase) + twist(r_i)` with the
feather amplitude scaled by `gain(r_i)`; both are linear from root
(`twist_root_deg`, `feather_root_gain`) to tip (`twist_tip_deg`,
`feather_tip_gain`). Washout (`twist_tip < twist_root`) unloads the tips; a
tip gain > 1 twists the wing more at the tip, where it heaves (bird) or
sweeps (hover) fastest. Like feathering, twist moves no strip centre, so it
does no work in the model. It needs no extra mass: torsionally compliant
wings twist this way passively in insects and birds.

### Stroke deviation

`stroke_deviation_deg` (peak-to-peak, at most 40) and
`stroke_deviation_phase_deg` per wing pair move the span axis out of the
stroke plane by `eps = -(E/2) cos(2 phase + psi)`: the whole wing rotates
about the sweep direction. `psi = 0` is the "U-shaped" tip path of hovering
flies: Fry et al. (2005, full text) report a roughly sinusoidal tip
deviation at twice the stroke frequency, "peak-to-peak amplitude of over
25°", up at both reversals. The motion moves the strips,
so the aerodynamics see it and the power pays for it (finite differences,
as for the fold). Default 0: existing models are unchanged.

### Folding wrist

The hand (strips outboard of `wrist × span`, the wrist is a strip boundary)
rotates about the wrist, about the arm's normal, by the fold angle `psi`
(sweeping the hand back over the body):

```
s_hand  = cos(psi) s_hat - sin(psi) c_hat_wrist        hand span direction
area    = hand strip area * cos(psi)                    projected (overlapping) area
psi     = clip(fold + s fold_diff/2 + fold_stroke (1 + cos phase)/2, 0, fold_max)
```

`fold_stroke` peaks at mid-upstroke (phase 0). The fold of each wing is
rate-limited to `fold_rate_max_deg_s` and filtered like the other commands;
the momentum area shrinks with the fold (shorter `R_tip`, smaller reach). The
hand's motion when folding, and the swing of a folded hand when the wing
feathers, are strip motions: they are paid for (power) and slowed by the
governor.

### Rules that keep the mechanisms honest

- Every strip motion costs energy, whatever drives it (wingbeat, fold,
  feathering of a folded hand): `P = sum max(0, -dF_i . w_i)`.
- The power governor slows every strip-moving field, the fold fields
  included (and the feather fields of folding wings).
- After the battery is empty, the wingbeat stops and the strip fields are
  frozen; the fold creeps at most at 20 °/s and, on folding wings, the
  feather fields at 30 °/s, so the remaining motion cannot pump energy into
  the flight. `test_no_free_work_after_the_battery_is_empty` waggles every
  still-active command after the battery is empty and checks that the mean
  thrust does not rise by more than 0.5 % of the weight (measured: it
  falls, by 10 % of the weight in drag).

## Tail and fuselage

**Tail surfaces** are optional. Each is a single flat plate (one strip) with
the same `CL_max`, `CD_max` and the global `aero.CD0`. It sits on the body x
axis behind the CoM:

| Surface | Position | Span axis `a` | Command |
|---|---|---|---|
| horizontal tail (`h_area` × `tail_fan`) | `(-h_arm, 0, 0)` | `z` | `elevator`, `tail_fan` |
| vertical fin (`v_area`) | `(-v_arm, 0, 0)` | `y` | `rudder` |

For a deflection `d`:

```
c_hat = cos(d) * x - sin(d) * a
n_hat = cos(d) * a + sin(d) * x
```

Positive elevator means trailing edge up, which gives a nose-up moment.
Positive rudder means trailing edge left, which gives a nose-left moment. The
air velocity at the tail includes `omega x position`, so the tail damps pitch
and yaw rates. The fin is drawn above the fuselage in the viewer, but its
aerodynamic position is on the x axis. Each surface is all-moving, with no
separate fixed part.

**Fuselage drag** is applied at the CoM, so it produces no torque:

```
F_body = 1/2 * rho * CdA * |air| * air
```

The same `CdA` is used for every direction of the airflow. The tail and the
fuselage see the free stream: no wing downwash reaches them.

## Power accounting

The aerodynamic power the wings put into the air, at each physics step, is

```
P = sum over wing strips of  max(0, -dF_i . w_i)          w_i: strip flapping velocity
```

- Only the wing motion relative to the body counts, and ALL of it: the
  wingbeat and every other motion of a strip centre (stroke amplitude,
  offset, stroke plane and their differentials, the fold, the swing of a
  folded hand). The body's own motion does not count.
- Strips where the air does work on the wing (negative terms) are clipped to
  zero, so no energy is recovered.
- Feathering, the tail surfaces and the fuselage cost no power: in this model
  they move no force point (the strips and tail surfaces rotate about their
  own span axis), so they do no work. This is exact within the model, but see
  the limitations: a real feathering wing does need some power.
- Wings are massless, so there is no inertial power. There is also no motor,
  gearbox or efficiency model. `P` is purely aerodynamic.

Energy is `E += P * dt` at every physics step. `Simulation.mean_power` is
`E / t`.

Consequence, checked by the tests (`test_every_strip_motion_is_paid_for`): in
still air, the mechanical energy the body gains (height, speed, rotation)
never exceeds the energy counted in `E`. The air does net negative work on
any plate moving through still air (the drag term always opposes the
relative velocity), so the only energy source is the paid-for wing motion.
In wind, energy can legitimately be taken from the moving air (that is what
soaring is).

## Power governor

The limit is `P_max = 100 W/kg * mass`. The governor first low-pass filters the
power:

```
a   = 1 - exp(-dt * f_max / 2)            time constant 2 / f_max (two wingbeats at f_max)
P_f = P_f + a * (P - P_f)
```

Then, at every physics step, it updates the frequency scale factor `g`, which
starts at 1:

```
wanted = min(1, g * (P_max / P_f)^(1/3))     if P_f > 0, else 1
g      = g + a * (wanted - g)
```

The cube root comes from aerodynamic power growing roughly as the cube of the
wing speed. `g` slows **every** wing-strip motion: the effective frequency is
`f_eff = filtered freq * g`, and the strip-moving fields (stroke amplitude,
offset, stroke plane and their differentials) approach their targets with the
time constant `actuator_tau / g` instead of `actuator_tau`, and so do the
fold fields (and the feather fields of folding wings) (see [Time
stepping](#time-stepping-and-the-actuator-filter)). So power from moving the
wings without flapping (for example square-waving `stroke_offset` at
`freq = 0`) is capped too (`test_governor_limits_non_flapping_strip_motion`).
`g` is read when each control period is planned, so it acts with up to one
control period of delay. Because the power is filtered, the instantaneous
power can exceed `P_max` for a short time, for example during the first
wingbeats after launch. It is the average power that converges to the limit.
The governor never changes the commanded values themselves, only how fast the
wings move towards them; feathering and the tail are not slowed (they do no
work).

## Battery

Only the soaring challenge sets a battery (`battery_J = 100 J/kg * mass`).
`Observation.battery_frac` is `max(0, 1 - E / battery_J)`, and it is 1.0 when
there is no battery. The check (`Simulation.battery_empty`) runs at the start
of each control step. Once the battery is empty:

- The filtered frequency is set to 0 immediately, so the wingbeat phase
  freezes.
- Every field that moves the wing strips (`stroke_amp`, `stroke_amp_diff`,
  `stroke_offset`, `stroke_offset_diff`, `stroke_plane`, `fore_aft_amp_diff`)
  is **frozen at its filtered value**: commands for them are ignored. The
  span directions, and so every strip, stay exactly where they are, so no
  wing motion can push on the air for free (`test_empty_battery_freezes_the_wing_strips`).
- The feather fields (`feather_bias`, `feather_amp` and their differentials)
  and the tail (`elevator`, `rudder`, `tail_fan`) still work: they only
  rotate surfaces about their own span axis, which does no work in this
  model. The model becomes a glider that can still steer and set its wing
  incidence.
- The fold (`fold`, `fold_diff`, `fold_stroke`) and, on wings with a wrist,
  the feather fields (which swing a folded hand) only creep, at 20 °/s and
  30 °/s; that slow motion is still counted, but it cannot pump energy into
  the flight (see [Wing mechanisms](#rules-that-keep-the-mechanisms-honest)).
- Energy is still counted; it is 0 (or negligible, from the creeping
  fold) from then on.

So a controller must put its wings where it wants them for gliding (stroke
angle, amplitude 0, stroke plane, dihedral via `stroke_offset`) **before** the
battery runs out, while that motion can still be paid for. The starter
models switch to gliding with some battery left for this reason.

The check runs once per control step, so the energy used can overshoot the
battery slightly within the last period (at most one control period of
flapping; a control period is at most 10 ms).

## Wind

A wind field is any callable `wind(pos_world, t) -> (3,)` in m/s, in the world
frame. The engine evaluates it **once per physics step, at the CoM**. Every
wing strip, the tail and the fuselage see that same wind. The challenges use:

- `GustField` (gust challenge): spatially uniform turbulence, a seeded sum of 8
  sinusoids with a ramping intensity.
- `RibbonUpdraft` (soaring challenge): vertical wind
  `peak * exp(-((y - y_c(x)) / width)^2)` along a sinusoidal centreline.

The exact parameters are in [challenges.md](challenges.md).

## Measuring forces: the wind tunnel

`ornizoo.wind_tunnel(spec, command, airspeed=(u, v, w), euler=..., omega=...,
cycles=10)` holds the body fixed. It moves the body through still air at the
given body-frame `airspeed` (same convention as `Observation.airspeed`),
applies the command without the filter, lets the downwash, membranes and
governor settle (3 wingbeats, at least 0.3 s; 0.6 s when not flapping) and
averages the force, torque, power and induced velocity over `cycles`
wingbeats. The governor is active, as in flight. `induced=False` switches
the downwash off for A/B comparisons. Gravity is
**not** included, so compare `force[2]` with `weight`. This is the tool for
measuring control derivatives. See CONTRIBUTING.md for an example.

## Fairness rules on model.yaml

`ornizoo/spec.py` checks these when a model is loaded (constants at the top
of the file). Each closes a way to buy performance that the simulation would
not otherwise charge for.

| Rule | Why |
|---|---|
| 0.5 g ≤ mass ≤ 2 kg | keeps models in the ornithopter range |
| mass ≥ `min_mass` = wing area × areal density of the surface type + mechanism masses ([table](#wing-mechanisms)); with plain wings: wing loading ≥ 0.3 kg/m² | very large, weightless wings and free mechanisms would fly on nothing |
| mechanism parameters within their bounds ([table](#wing-mechanisms)) | each bound is the physical range of the mechanism |
| peak tip speed `2π f_max stroke_amp_max span` ≤ 30 m/s per pair; `stroke_amp_max` ≤ 80° | bounds the wingbeat |
| every other angle limit in `limits:` and the tail ≤ 90° | bounds wing motion the tip-speed rule does not see (offset, stroke plane) |
| `CL_max` ≤ 1.8, `CD_max` ≥ 2.0 and ≥ `CL_max`, `CD0` ≥ 0.03 (also per wing pair, and ≤ `CD_max`) | the coefficients are otherwise free parameters: a flat plate's lift peaks at about 1.2–1.8 (the top of that range with a leading-edge vortex), its drag broadside to the flow is about 2, never below its peak lift, and skin friction alone gives about 0.02–0.03 at these Reynolds numbers |
| body `CdA` ≥ 0.1 · π · radius² | a well-streamlined body of revolution has Cd ≈ 0.05–0.1 on its frontal area, bird bodies 0.1–0.4 |
| mass / fuselage capsule volume ≤ 2000 kg/m³ | all the mass sits in the fuselage, so the fuselage (and with it the drag floor above) cannot be shrunk at will |
| a given `body.inertia` ≥ 0.5 × the default estimate, per axis | lighter-than-physical inertia makes attitude control easier for free |
| wing hinges within half the body length of the CoM | hinges far from the body would be free lever arms |
| tail `h_area × fan_max + v_area` ≤ 0.5 × wing area, tail arms ≤ body length | tail surfaces have no mass and no power cost in the model |
| `control_rate` in [100, 500] Hz; `actuator_tau` ≥ `1 / (2 f_max)` | a faster controller or actuator than the default is free performance; slower is allowed |
| `launch.speed` ≤ 1.2 × `cruise_speed`; \|`launch.pitch_deg`\| ≤ 30 | the launch speed is free kinetic energy in soaring and agility, so it is tied to the speed the model cruises at |
| `name:` = folder name (folders not starting with `_`) | results files and leaderboards must agree on the model's name |

**Honest cruise speed.** `cruise_speed` must be a speed the model really holds
in level flight. The engine cannot check that from the file alone; the gust
challenge does: its pace target moves at `cruise_speed`, and a model that
cannot keep up during the calm first 5 s is not gust-qualified (so it is not
ranked in featherweight, and the soaring and agility leaderboards flag it as
"NOT gust-qualified"). Reviewers do not merge models whose cruise speed is
not honest.

## Unsteady aerodynamic model (optional)

Everything above describes the default model, `quasi_steady`, which produces
all published scores. A second model, `unsteady`
(`ornizoo/unsteady.py`), can be selected instead:

```
ornizoo fly models/crow --aero unsteady          # also: view, run (run --json is refused)
Simulation(spec, aero_model="unsteady")          # or an AeroOptions(...) for single terms
with ornizoo.use_aero_model("unsteady"): ...     # every Simulation inside, challenges included
```

It is **not** used for any score. It uses the same strips, induced flow,
tail, fuselage, governor and battery as the default model. Only the wing-strip
forces, the power count and the feathering rules change. Its comparison with
measurements is under [Validation](#validation-against-measurements) below.

### Shared interface; the quasi-steady model as a limit

`UnsteadyAeroModel` subclasses `aero.AeroModel` and keeps its interface:
`prepare()` once per control period (all prescribed-motion quantities are
precomputed there) and `wrench()` once per physics step. Every term can be
switched off with `AeroOptions`. With every term off and `polar="plate"`
(`unsteady.QUASI_STEADY_LIMIT`), it reproduces `AeroModel` to round-off: all
four zoo models fly the same trajectories, with the same energy (test
`test_quasi_steady_limit_reproduces_the_default_model`). The default model
has no feature that the unsteady model lacks. Camber, membrane billow,
valves, twist, folding and two pairs all work in both.

### Equations

Per wing strip: chord `c`, width `dr`. The feather (pitch) axis is at
`x0 = c/4` behind the leading edge. `u_c`, `u_n` and `|u|` are the air
velocity at the axis, as in [Air velocity at a strip](#air-velocity-at-a-strip).
The pitch rate of the plate relative to the air is
`r = omega . (c_hat x n_hat) + r_f`, with the feathering rate
`r_f = (dc_hat/dt) . n_hat` (finite difference over a physics step, from the
prescribed geometry). Below, `alpha` is the angle of attack (folded into
[0, 90] deg for the fits), `Re = |u| c / nu` and `nu = 1.5e-5 m^2/s`.

**1. Translational force: two polars blended by regime.**

```
separated / LEV:  pressure force |F| = CN90(Re) sin(alpha + delta), along the plate normal
                  leaned towards the leading edge by
                  gamma = kappa delta_load sin(1.5 alpha),  |kappa delta_load| <= 2/3 rad
                  + skin friction CD0_eff along the flow
CN90(Re)= 3.20 at Re <= 1e2  ->  1.75 at Re >= 1e4, smoothstep in log10 Re     [fit: D99, K14 upright]
kappa   = 3.3 (LEV_TILT_PER_CAMBER)                                             [fit: K14 upright]
attached:         CL_a = pi sin(2 alpha_e)  (= 2 pi alpha_e at small angles)  [thin airfoil]
                  CD_a = CD0_eff
CD0_eff = max(CD0 of the yaml, 2.656 / sqrt(Re))       laminar skin friction, both sides [Blasius]
force   = (1 - W) * separated + W * attached,   W = w_Re(Re) * f
w_Re    = smoothstep of log10 Re from 0 at Re 1e4 to 1 at Re 1e5               [see below]
f_ss    = 1 / (1 + exp((|alpha_e| - 12 deg) / 2 deg))   attached fraction       [modelling choice]
df/ds   = (f_ss - f) / 3                                 s: semichords travelled [Leishman-Beddoes type]
```

`delta` is the camber of the strip as a zero-lift angle shift (the yaml's
`camber_deg`; a circular arc of camber h/c has delta = 2 h/c rad). On a
rigid wing it is fixed; on a membrane wing it follows the load, so the
wing is cambered towards the loaded side on both half-strokes, as in
aero.py. `delta_load` is the camber seen from the loaded side: positive
when the concave side is loaded (upright wing), negative when the convex
side is (a rigid cambered wing flown upside down).

**One formula, signed camber.** At `delta = 0` the force is a pure normal
force plus friction. Sane & Dickinson (2001, full text) found on their
flat robotic wing that "the net aerodynamic force is nearly perpendicular
to the wing surface throughout the stroke"; Usherwood & Ellington (2002,
abstract) explain it by the loss of leading-edge suction when the flow
separates. A cambered wing with a leading-edge vortex is different: on the
upright Calypte anna wing of Kruyt et al. (2014) the resultant (friction
removed) leans 18-31 deg *forward* of the plate normal from 20 to 75 deg
(a leading-edge thrust: CD 0.56 at CL 1.55, 45 deg, where a normal force
would give CD 1.55). Camber does two things in the model: it shifts the
angle (`sin(alpha + delta)`, as before) and it leans the force forward by
`gamma`. `gamma` is zero at zero angle, peaks at 60 deg and is kept below
`alpha`, so the pressure force never leans ahead of the flow normal (no
negative pressure drag). With the sign of the camber flipped, the same
formula leans the force backwards and lowers the magnitude.

**What each constant is fitted to, and what is held out.**

- Re ~ 1e2, `CN90 = 3.20`: the Dickinson et al. (1999) fits for a flat
  robotic fly wing (checked against their reproduction as eqs 5-6 in
  Sane & Dickinson 2001). Their normal force `CL cos a + CD sin a`, least
  squares over 0-90 deg, gives `CN / sin a = 3.47`; the model's own
  friction at Re 1e2 (0.27) is subtracted.
- Re ~ 1e4, `CN90 = 1.75`, `kappa = 3.3` and the camber of the test wing,
  9 deg: least squares over CL and CD, 5-90 deg, on the **upright**
  Kruyt wing, through the simulated spinner with momentum inflow (grid over
  delta 7-15 deg and kappa 2-5; delta 9-15 deg with kappa delta ~ 0.5 rad
  fit about equally, rms 0.11-0.12; 9 deg was kept because it is the
  measured camber of a hovering hummingbird wing: Maeda et al. 2017, h/c
  7.7 % mean over the downstroke, 2 h/c = 8.8 deg). The camber of Kruyt's
  dried wing is not given in the paper; the Re of the tests is not in the
  main text (1e4 is an assumption).
- Held out: the inverted Kruyt wing (the same formula with delta = -9 deg),
  the robotic-wing traces, all hover cases, both glide cases.

**How much the inverted-wing miss matters in the zoo (stage A3).** Only
rigid cambered strips loaded on their convex side use the sign-flipped
formula. Membranes never do (they camber towards the load). In the zoo
that is the crow alone (rigid, 3 deg camber); the hummingbird and dragonfly
are flat and the swift is a membrane. In the wind tunnel at default
flapping (governor off), strips under reversed loading are 28 % of the
crow's strip-steps and 16 % of its wing force magnitude at 7 m/s, 19 % and
12 % at 9 m/s. The crow's whole camber effect (3 deg against 0) is +32 %
lift at both speeds, so the reversed-camber formula decides at most a
fraction of that. No formulation was found that predicts the inverted wing
without being fitted to it: making the camber act only when the concave
side is loaded would reproduce it (the model's flat plate is within 0.31),
but that rule would be read off the inverted data, which would then no
longer be held out.

**The inverted wing is a miss.** The sign-flipped formula predicts CL
0.35 / 0.01 at 45 / 60 deg against the measured 1.12 / 1.02. The real
inverted wing still leans its force slightly *forward* (5-9 deg from 20 to
75 deg) and is close to a flat plate: the model at `delta = 0` is within
0.31 of it in CL and CD at every angle. A real wing is not a rigid arc: it
is thin, its leading edge is sharp on both sides, and it deforms under
load. The model uses the sign-flipped rigid camber only where a model
declares a rigid cambered wing and flies it upside down; membrane wings
(and the hover validation) camber towards the loaded side.

**The Reynolds ramp of CN90.** Lentink & Dickinson (2009, full text)
measured one fly-wing shape at Re 110, 1,400 and 14,000. Their Fig. 7
caption: the force polars at Re 1,400 and 14,000 "overlap for angles of
attack lower than 45°", and at Re 110 both lift and drag are lower
(damped). So on one wing the
coefficients do not fall with Re between 1e2 and 1.4e4; if anything they
rise. The numeric polars are only in figures and were not transcribed
(no values could be read from the text). The two anchors here differ by
1.8x (3.20 flat at Re 1e2, 1.75 at Re 1e4) in the opposite direction, so
the ramp is **not a Reynolds-number effect**: it stands for a difference
of wing and rig (flat robotic plate in oil, D99, against a dried bird wing
on a spinner, Kruyt), indexed by Re because insect wings live at low Re
and bird wings at high Re. A constant would miss one anchor by 40-80 %.
This is the least certain constant of the model; an independent
measurement on one wing across Re 1e2-1e4 with transcribable numbers is
what would settle it.

**Attached flow (`w_Re`).** The band is 1e4-1e5. At Re ~ 1e4 the revolving
hummingbird wing shows no attached flow with leading-edge suction (low-angle
drag of a normal force, CD 0.15 at CL 0.47, 10 deg), and Lentink & Dickinson
(2009) found the leading-edge vortex of a revolving wing stable up to Re
14,000, the highest they tested. The upper edge, 1e5, is where smooth
airfoils start to behave conventionally (Lissaman 1983, Annu Rev Fluid Mech
15:223; from memory, not re-checked). **It was set without looking at the
glide checks**, which are now held out (stage A had lowered it to 3e4 after
the jackdaw check). The stall angle (12 deg), width (2 deg) and lag (3
semichords) are unchanged.

*An angle-dependent transition was tried and not adopted (stage A3).*
`AeroOptions(re_stall=True)` replaces `w_Re` by a stall angle that grows
with Re, `alpha_s = 12 deg log10(Re/Re0) / log10(1e5/Re0)`, judged on the
incidence to the chord (a circular-arc plate meets the flow smoothly at
zero incidence). It encodes the idea that thin cambered wings at Re 2-5e4
keep attached flow at low angles only. Results (max L/D jackdaw / swift;
measured 12.6 / 12.5): band 1e4-1e5 (default) 9.0 / 6.2; `re_stall` with
Re0 = 1e4: 8.8 / 6.8, but it breaks the Kruyt fit (CL 0.53 against 0.24
at 5 deg, Re 1e4); Re0 = 1.4e4 (Lentink's highest LEV Re): 8.6 / 6.0;
2e4: 8.5 / 5.0; 3e4: 8.2 / 4.1. None recovers the glides without tuning
on them. The data that would pin the transition (measured polars of
bird wings or thin cambered plates at Re 2e4-1e5, e.g. Withers 1981,
Lentink et al. 2007 swift wings, low-Re airfoil catalogues) could not be
opened in this work: the stage A3 web access ended (a usage limit) before
any of them was reached. **The glide checks therefore stay held out, and
they are a documented miss: 29 % (jackdaw) and 50 % (swift) low.**

The literature polar replaces the author's `CL_max`, `CD_max` and `CD0`
(except `CD0` as a floor). The tail keeps the author's flat plate. The
stage-0 polar remains available as `AeroOptions(polar="d99")`
(`unsteady.UNSTEADY_D99`), for comparison only.

**2. Wagner lag of the attached circulation (state space).** The attached
angle `alpha_e` comes from the normal velocity at the 3/4-chord point,
`w34 = u_n + r (xi34 - x0) c`, with `xi34 = 1/2 + cos(alpha)/4`. That point
swaps ends when the flow reverses. Pistolesi's 3/4-chord rule carries
Theodorsen's quasi-steady pitch-rate circulation. `w34` is passed through
R. T. Jones' two-state approximation of the Wagner function, exactly
discretised per step:

```
phi(s) = 1 - 0.165 exp(-0.0455 s) - 0.335 exp(-0.3 s)          s = 2 |u| t / c   [J38]
z_j   += (1 - exp(-b_j ds)) (A_j w34 - z_j),   w_eff = (1 - A_1 - A_2) w34 + z_1 + z_2
```

The implied `C(k)` is within 0.02 of Theodorsen's function for
0.02 ≤ k ≤ 2 (test `test_jones_approximation_matches_theodorsen`; Bessel
functions by quadrature). The state starts at its steady value at reset.

**3. Rotational circulation (separated part) and rotational damping.**

```
f_n,rot = (1 - W) pi rho c^2 dr (xi34 - x0) |u| r          at the attached centre of pressure  [SD02]
M_damp  = -(1 - W) 1/2 rho CN90(Re) ((1 - x0)^4 + x0^4) / 4 c^4 dr  r |r|   pure torque   [N15]
```

The first term is the theoretical rotational circulation used by Sane &
Dickinson (2002). They found the measured coefficient linear in the axis
position, as this formula is, but also dependent on rotation speed. The
model does not include that dependence. In the attached part the same
physics is already in `w34`. The damping is the cross-flow drag of the
rotating plate, with the separated polar's 90-deg normal-force coefficient. It is applied as a
torque only, so it can only remove energy.

**4. Added mass (2D flat plate, non-circulatory).**

```
m22 = rho pi c^2 / 4 dr      m33 = rho pi c^4 / 128 dr                 [T35]
f_n,am = m22 d(u_n,mid)/dt          at the mid-chord, u_n,mid = u_n + r (1/2 - x0) c
f_c,am = -m22 r u_n,mid             (the impulse m22 u_n,mid n_hat turning with the plate)
M_am   = (x0 - 1/2) c f_n,am - m33 dr/dt
```

Together, `f_n` and `f_c` are the time derivative of the impulse vector, so
their mean over a periodic motion is zero
(`test_added_mass_has_zero_mean_over_a_cycle`). A plate accelerated normal
to itself gets `m22 a` (`test_plate_added_mass`, 2 %). The Munk moment of
steady translation is left out. It would double-count the quarter-chord
circulatory lift, which already carries the steady pitching moment.

**5. Chordwise centre of pressure and pitching moments.** The separated part
acts at `x_cp/c = 0.05 + 0.82 alpha/pi` from the leading edge [D99] (this
fit is still quoted from memory, not re-checked). The
attached part acts at the quarter chord, the theoretical aerodynamic centre.
For reversed flow, these positions are measured from the effective leading
edge. Every term above contributes a moment about the feather axis.
Feathering against that moment costs power (see below).

**6. Wing inertia.** Each strip is a point mass at its mid-chord, with a
moment of inertia `m c^2/12` about it. The mass is the fairness floor of
the [mass rules](#fairness-rules-on-modelyaml): `AREAL_DENSITY` of the
surface, plus `FOLD_JOINT_AREAL` on folding wings, the fold-joint mass on
the first hand strip and the valve mass spread over feathered wings. This
is about 9 % (hummingbird), 15 % (dragonfly), 18 % (crow) and 21 % (swift)
of body mass. The body still carries the full `mass` (the wings are part of
it). Only the motion relative to the body adds a reaction. Per control
period, from the prescribed motion:

```
F_inertia = -d/dt sum m_i v_i            (v_i: strip mass-point velocity relative to the body)
M_inertia = -d/dt sum (m_i p_i x v_i + I_i r_f,i z_hat_i)
P_inertia = d/dt sum (1/2 m_i v_i^2 + 1/2 I_i r_f,i^2)    per wing
```

These are telescoping finite differences, so the inertial work over a
periodic wingbeat is exactly zero. Coriolis and centrifugal coupling with
the body's rotation are neglected. The body rotates slowly compared with
the wingbeat.

**7. Power, and elastic recovery.** Per wing,
`P_w = sum over its strips (-F_i . w_i - M_i r_f,i) + P_inertia,w + P_spring,w`,
and the engine counts `sum_w max(0, P_w)`. A rigid wing passes energy
between its own strips. No energy comes back from the air into the battery.
Without a spring (`P_spring = 0`), the actuator brakes the wing at every
stroke end and the braking energy is lost. That is the honest assumption
for a motor-driven ornithopter. A model can declare a hinge spring in
`model.yaml`. It is simulated as a torque and its power is `P_spring`, see
[Elastic recovery: the spring rule](#elastic-recovery-the-spring-rule)
below. The former `AeroOptions.elastic_recovery` (`eta`, a free fraction
of the inertial power returned) is kept only as an internal test option.
It is not a model setting, and it is no longer used in any comparison.

**8. Feathering costs power.** Items 3–6 make feathering do work.
So, with this model, the feather fields are governed (the power governor
slows them) and creep at `GLIDE_FEATHER_RATE_DEG_S` once the battery is
empty, exactly as the default model already does for folding wings.

**Wake capture is not modelled.** The measured wake-capture force peak of
robotic wings (Dickinson et al. 1999) depends on the wake of the previous
stroke. A strip model can only represent it with an empirical
phase-dependent impulse, and none was found that transfers across
kinematics, Reynolds number and forward flight. The uniform momentum inflow
already carries the mean wake. Its stroke-to-stroke structure is missing.

**Sources.** [D99] Dickinson, Lehmann & Sane (1999), Wing rotation and the
aerodynamic basis of insect flight, Science 284:1954-1960 (only the
abstract was opened). Its CL and CD fits were checked against their
reproduction as eqs 5-6 in Sane & Dickinson (2001, J Exp Biol
204:2607-2626, full text, author copy in CaltechAUTHORS). **The
centre-of-pressure fit is still quoted from memory, not re-checked.**
[K14] Kruyt, Quicazán-Rubio, van Heijst, Altshuler & Lentink (2014), J R
Soc Interface 11:20140585 (Fig. 6 fits; full text opened in stage 0).
Lentink & Dickinson (2009), J Exp Biol 212:2705-2719 (full text, author
copy). Usherwood & Ellington (2002), J Exp Biol 205:1547-1564 (abstract).
[SD02] Sane & Dickinson (2002), J Exp Biol 205:1087-1096
(abstract opened). [N15] Nakata, Liu & Bomphrey (2015), J Fluid Mech
783:323-343 (full text opened: rotational drag with the 90-deg drag
coefficient). [J38] R. T. Jones' two-exponential approximation of the
Wagner function (NACA report, about 1940; **the report number, year and the
coefficients 0.165/0.0455 and 0.335/0.3 are from memory, not re-checked**).
They are tested here only against Theodorsen's function, which is
computed exactly. [T35] Theodorsen (1935), General theory of aerodynamic
instability and the mechanism of flutter, NACA Report 496: `C(k)` and the
flat-plate added-mass terms (textbook results; the report was not opened). The stall angle (12 deg), stall
width (2 deg) and dynamic-stall lag (3 semichords) are **modelling
choices**, not fitted to any data. They were set once in stage 0 and not
tuned to the validation cases. The attached Re band (1e4-1e5) was set
from the literature, not from the glide checks. [M17] Maeda et al. (2017),
R Soc Open Sci 4:170307 (full text, first half read): hovering hummingbird
camber and stroke amplitude. [LD97] Lehmann & Dickinson (1997), J Exp Biol
200:1133-1143 (full text): Drosophila wing thickness and density. [NM21]
Nabawy & Marcinkeviciute (2021), R Soc Open Sci 8:210452 (full text,
partly): mass of built flapping-robot wings.

### Runtime

The terms are evaluated per strip per physics step with a few dozen numpy
operations. Polars are tabulated, and all geometry, feathering rates and
inertia are precomputed per control period. Measured on the machine that
produced this table (Python 3.13, numpy 2), one physics step including
MuJoCo, 200 control steps under each model's controller:

| model | quasi_steady (µs/step) | unsteady (µs/step) | ratio |
|---|---|---|---|
| hummingbird | 216 | 513 | 2.4 |
| dragonfly | 219 | 552 | 2.5 |
| swift | 421 | 677 | 1.6 |
| crow | 379 | 611 | 1.6 |

A full challenge run (all five challenges) takes about twice as long.
The timings are from stage 0. The new polar replaces three table lookups
with one, and a model without springs does no extra work, so they were not
re-measured. In the zoo comparison below (10 runs in parallel, so the
times are not clean), a full row took 88-129 s with `quasi_steady` and
175-176 s with `unsteady` for the swift and crow, which finish every
challenge.

### Validation against measurements

`python tools/validate_aero.py` produces the two tables and the four plots
below. `tests/test_aero_validation.py` asserts the stated tolerances.
"Opened" says which part of each source was actually read for this work.
Values were transcribed, never downloaded as data. "Role" says whether a
measurement was used to fit a constant or held out as a check. The middle
column is the stage-0 version of the unsteady model (`polar="d99"`), kept
for comparison.

| quantity | quasi_steady | unsteady (d99, stage 0) | unsteady | measured | source | opened | role |
|---|---|---|---|---|---|---|---|
| jackdaw glide: max L/D | 4.2 | 10.4 | 9.0 | 12.6 | Rosén & Hedenström 2001 | abstract | held out |
| jackdaw glide: speed of max L/D (m/s) | 11.5 | 8.0 | 8.5 | 8.5 | Rosén & Hedenström 2001 | abstract | held out |
| zoo swift glide: max L/D | 4.4 | 11.8 | 6.2 | 12.5 (real swift) | Henningsson & Hedenström 2011 | abstract | held out |
| zoo swift glide: speed of max L/D (m/s) | 8.0 | 6.0 | 8.0 | 9.5 | Henningsson & Hedenström 2011 | abstract | held out |
| revolving wing, Re 1e4, upright (model camber +9 deg): CL / CD at 10 / 20 / 45 / 60 / 90 deg | 0.94/0.32, 1.40/0.67, 1.88/1.95, 1.45/2.68, -0.70/3.04 | 0.92/0.19, 1.21/0.49, 1.61/1.76, 1.22/2.59, -0.57/3.08 | 0.49/0.08, 0.74/0.15, 1.36/0.54, 1.56/0.98, 0.74/1.83 | 0.47/0.15, 0.90/0.21, 1.55/0.56, 1.54/0.90, 0.67/1.83 | Kruyt et al. 2014, Fig. 6 fits | full text | fit (`CN90`, `kappa`, camber) |
| same wing inverted (model camber -9 deg) | 0.04/0.05, 0.45/0.14, 1.32/0.97, 1.47/1.76, 0.51/3.04 | 0.07/0.05, 0.71/0.09, 1.42/0.78, 1.62/1.58, 0.57/3.08 | 0.02/0.06, 0.25/0.22, 0.35/1.11, 0.01/1.64, -0.74/1.83 | 0.38/0.15, 0.70/0.28, 1.12/0.88, 1.02/1.34, 0.15/2.10 | same | full text | held out |
| flat plate (camber 0), against the inverted wing | 0.45/0.12, 0.91/0.34, 1.66/1.44, 1.57/2.25, 0.00/3.13 | 0.67/0.08, 0.95/0.21, 1.60/1.24, 1.51/2.11, 0.00/3.25 | 0.25/0.09, 0.48/0.23, 0.82/0.88, 0.74/1.34, 0.00/1.84 | as above | same | full text | held out (comparison) |
| robotic wing, 180 deg stroke, Re 150: angle of max mean lift | 50 | 50 | 50 | 50 | Sane & Dickinson 2001 | full text | held out |
| robotic wing: mean CL, advanced / symmetric / delayed flip | 0.82 / 0.94 / 0.79 | 0.84 / 0.90 / 0.72 | 0.74 / 0.79 / 0.62 | advanced and symmetric high, delayed very low | Sane & Dickinson 2001 | full text | held out |
| Jones (Wagner) C(k) vs Theodorsen, 0.02 ≤ k ≤ 2 | — | max error 0.015 | max error 0.015 (at k ≈ 0.4) | exact theory | Theodorsen 1935 | not opened (textbook) | check |

The quasi-steady and stage-0 rows use the same camber shift but have no
leading-edge lean (their polars are the author's plate and the 1999 fits).

Notes, in plain terms:

- **Upright wing (fitted).** CL and CD within 0.25 of the measured wing at
  every angle from 5 to 90 deg (rms 0.12); the lift is 0.15-0.25 low at
  20-30 deg, where the measured wing lifts more than any single tilt shape
  allows, and the 90-deg drag matches (1.83).
- **Inverted wing (held out): a miss.** The sign-flipped camber predicts
  far too little lift (0.35 against 1.12 at 45 deg). The real inverted
  wing behaves like a flat plate that keeps a little leading-edge thrust;
  the model's flat plate is within 0.31 of it everywhere (0.30 in CL at 45 deg). See "The inverted
  wing is a miss" above.
- **Gliding (held out).** With the attached band set from the literature
  (1e4-1e5) both glide checks got worse: the jackdaw L/D is 9.0 against
  12.6 (29 % low) and the zoo swift 6.2 against 11.8 in stage 0. Their
  wing chords give Re 2-5e4, inside the band, so part of their force comes
  from the separated polar. This is the price of not tuning the band on
  them: the transition from LEV to attached flow between Re 1e4 and 1e5 is
  not pinned down by any data opened here.
- **Robotic wing (held out).** Unchanged: the optimum is at 50 deg and a
  delayed flip is worst. The mean coefficients of Sane & Dickinson's Fig.
  3 use a different normalisation (second moment of area, mean squared
  angular velocity); they were not converted for this rig.

#### Hover with measured kinematics

`aero_validation.hover()` flies a wing pair in the Tank with a horizontal
stroke plane, a sinusoidal stroke at the measured frequency and amplitude,
and a tanh flip (sharpness 3) with mid-stroke angle of attack `alpha`.
Momentum inflow is on. It reports the mean vertical force over the weight
and the power per kg of body mass. The angle of attack is scanned because
none of the sources gives it in its text. The table shows the best weight
support over the scan and the **aerodynamic** power there (wing inertia
off; see the wing-mass rule below for the total). The hummingbird wing is a
9-deg membrane (cambered towards the loaded side on both half-strokes),
from Maeda et al. (2017); the fly and robot wings are flat.

| case (stroke amplitude) | quasi_steady | unsteady (d99, stage 0) | unsteady | measured | source | opened | role |
|---|---|---|---|---|---|---|---|
| Drosophila, 140 deg | 0.89 at 55 deg, 25 W/kg | 0.84 at 55 deg, 28 W/kg | 0.74 at 50 deg, 28 W/kg | 1.00; P_aero 29 W/kg | Fry, Sayaman & Dickinson 2005 | full text | held out |
| hummingbird, 103 deg | 0.39 at 50 deg, 27 W/kg | 0.37 at 50 deg, 25 W/kg | 0.28 at 60 deg, 16 W/kg | 1.00; P_aero 47-64 W/kg | Haque et al. 2023 | full text | held out |
| hummingbird, 140 deg | 0.73 at 45 deg, 59 W/kg | 0.69 at 45 deg, 53 W/kg | 0.54 at 60 deg, 38 W/kg | same | same | full text | held out |
| hummingbird, 170 deg | 1.09 at 45 deg, 108 W/kg | 1.01 at 45 deg, 96 W/kg | 0.82 at 60 deg, 66 W/kg | same | same | full text | held out |
| robot (Lim 2025), best alpha 45-60: support at stroke 100 / 140 / 180 deg | 0.26 / 0.52 / 0.86 | 0.27 / 0.53 / 0.87 | 0.13 / 0.25 / 0.42 | 1.00 at 14.16 Hz (amplitude not given); electrical input 265 W/kg | Lim, Ha & Park 2025 | full text | held out |

Sensitivity of the unsteady model to the wing camber (best over 20-60 deg;
from `hover(..., camber_deg=, surface=)`):

| case | flat | rigid, 9 deg | membrane, 9 deg |
|---|---|---|---|
| Drosophila, 140 deg | 0.74 | 0.85 | 1.04 |
| hummingbird, 140 / 170 deg | 0.35 / 0.51 | 0.39 / 0.57 | 0.54 / 0.82 |
| robot, 180 deg | 0.42 | 0.47 | 0.64 |

Inputs, as transcribed:

- **Drosophila** (Fry, Sayaman & Dickinson 2005, Table 1, free-flight means
  of 6 flies): 218 Hz, stroke 140 deg, wing length 2.39 mm, body mass 0.96
  mg. Wing area 2.155 mm² from the paper's regression. P*_aero = 97 W/kg
  muscle, P*_mech 97-115; muscle is 30 % of body mass, so 29 W/kg of body.
  Re 153. Wing camber not used: the 1999 polar it is compared with was
  measured on a flat wing.
- **Rivoli's hummingbird** (Haque et al. 2023, Tables 1-2, two birds):
  7.73 / 7.49 g, wing length 7.47 / 7.26 cm, area 11.42 / 11.74 cm², 24.76 /
  22.73 Hz. The hover aerodynamic power, 46.6 / 64.3 W/kg, is **computed by
  CFD driven by measured kinematics**. **Stroke amplitude:** not in Haque's
  text; 170 deg if their mean tip speed (10.97 / 11.70 m/s) is `2 Phi f R`.
  The one source opened that states an amplitude, Maeda et al. (2017,
  Amazilia hummingbird, R 69 mm, 28.8 Hz), gives 103 deg, "the absolute
  difference between the maximum and minimum positional angles", which
  may be a projected angle. Hover amplitudes of 150-180 deg are commonly
  reported for hummingbirds (not verified from an opened source here). The
  table therefore shows 103, 140 and 170 deg. **Camber:** Maeda et al.
  measured h/c of 6.9-10.2 % (downstroke, 10-80 % span) and -2.5 to -6.6 %
  (upstroke), and twist of about -30 deg at 80 % span in the downstroke.
  Reading the sign change as the wing cambering towards the loaded side
  is our interpretation; the membrane mode does exactly that, with 9 deg
  (2 h/c at 7.7 %) on both half-strokes, which overstates the upstroke
  (about 5 % measured).
- **Flapping robot** (Lim, Ha & Park 2025): 11.70 g, Mylar wings 9 cm long,
  25.5 cm² each, DC motor with gear and rack-pinion, no spring; hovers at
  14.16 Hz on 3.10 W electrical input. Stroke amplitude not in the text.

What the hover cases say, honestly:

- **Fly: 26 % short (flat wing), power right.** 0.74 of the weight at 50
  deg with 28 W/kg aerodynamic (measured 29). Fry et al. found the
  1999-polar translational term gives 89 % of the measured force; the rest
  is wake capture, rotational lift at the measured (advanced) flip timing,
  and stroke deviation (over 25 deg, U-shaped, in their data), none of
  which a sinusoidal stroke with a symmetric flip has. With a 9-deg
  membrane camber the fly reaches 1.04, but no source opened here gives a
  camber for Drosophila wings, so this is not used.
- **Hummingbird: within 20 % only at the upper amplitude.** With the
  measured camber, 0.82 of the weight at 170 deg (aerodynamic power 66
  W/kg, 3 % above the CFD band); 0.54 at 140 deg; 0.28 at Maeda's 103 deg.
  Flat, it would be 0.51 at 170 deg. The quasi-steady model, with a polar
  steeper than any measured hummingbird wing, carries it at 170 deg. The
  remaining gap at 170 deg is of the size of the effects the rig omits:
  spanwise twist (about 30 deg at 80 % span in the downstroke, Maeda) that
  evens out the angle of attack under the inflow; stroke deviation and a
  non-sinusoidal stroke; and wake capture. No opened source gives their
  separate size for hummingbirds; for the fly, Fry et al. attribute 11 %
  of the force to non-translational terms. A non-sinusoidal (more
  triangular) stroke would not help: at the same amplitude and frequency
  it has a lower mean square velocity (16 against 2 pi^2 = 19.7, in units
  of (Phi f R)^2).
- **Robot: far short.** 0.42 of the weight at 180 deg (flat Mylar), 0.64 if
  its membrane wings billow 9 deg (not sourced). The quasi-steady model
  gives 0.86. Its amplitude is unknown, so this is not a sharp test.

**Twist and stroke deviation (stage A3).** The rig now takes spanwise
twist (`hover(..., twist_deg=)`: mid-stroke angle at 80 % span minus that
at the root, linear; `alpha` is the mid-span angle) and a stroke deviation
(`deviation_deg`, peak-to-peak, twice the wingbeat frequency, U-shaped for
`deviation_phase_deg = 0`). Twist was already a model capability
(`twist_*_deg`, `feather_*_gain`); stroke deviation is new (see "Stroke
deviation"). Best weight support over 30-85 deg and the aerodynamic power
there:

| case | base | twist -30 | twist -45 | deviation 25, U | deviation 25, phase +45 | deviation 25, phase -45 | twist -30 + deviation 25 |
|---|---|---|---|---|---|---|---|
| Drosophila, 140 deg (flat) | 0.74, 28 W/kg | 0.73, 28 | 0.70, 24 | 0.71, 30 | 0.65, 26 | 0.78, 34 | 0.72, 27 |
| hummingbird, 140 deg (membrane 9) | 0.54, 38 | 0.52, 34 | 0.50, 34 | 0.51, 37 | 0.49, 34 | 0.56, 42 | 0.50, 33 |
| hummingbird, 170 deg (membrane 9) | 0.82, 66 | 0.79, 58 | 0.76, 59 | 0.77, 62 | 0.75, 60 | 0.84, 67 | 0.76, 63 |

Measured size of each contribution in this model: twist -30 deg changes
the best support by -1 to -4 % and cuts the aerodynamic power at the best
point by 3-12 % (at equal power it is neutral). A 25-deg U-shaped
deviation changes it by -3 to -6 %; with the phase shifted by -45 deg (wing
descending through the first half of each half-stroke longer) by +2 to +6
%, at 5-20 % more power. **Neither closes the gap.** In the literature,
Fry et al. (2005) credit the U-shaped path with raising the translational
share of the measured force from about 65 % (tethered kinematics) to 89 %
(free flight), and note that wake (induced) flow lowers translational
forces by about 10 % (Birch & Dickinson 2003, as cited there): effects of
tens of per cent where this model finds a few. The model's blade elements
see the deviation only through the plate's velocity; the vortex dynamics
that make the early-stroke angle increase pay off (a stronger, earlier
leading-edge vortex) are not in a quasi-steady polar. Twist, likewise,
only redistributes the angle under a uniform momentum inflow.

Tolerances asserted (`test_hover_drosophila`, `test_hover_hummingbird_and_robot`,
`test_hover_twist_and_deviation_do_not_close_the_gap`):
fly weight support in [0.70, 0.80], power within 25 % of 29 W/kg.
Hummingbird at 170 deg within [0.8, 1.2] of its weight and aerodynamic
power within 20 % of the 46.6-64.3 W/kg band; at 140 deg in (0.45, 0.65)
(documented miss). Robot at 180 deg in (0.35, 0.6) (documented miss), with
the quasi-steady model above 0.8.

![Revolving wing](media/aero_revolving.png)
![Robotic wing](media/aero_robotic_wing.png)
![Glide polars](media/aero_glide_polar.png)
![Hover](media/aero_hover.png)
![Hover: twist and stroke deviation](media/aero_hover_twist_deviation.png)

### Elastic recovery: the spring rule

A wing pair may declare torsion springs about its flap (stroke) hinge and,
optionally, its feather axis:

```yaml
wings:
  - ...
    spring:                     # optional; per wing, both wings of the pair
      flap_stiffness: 0.062     # N m/rad about the stroke axis
      flap_rest_deg: 0          # stroke angle where it is relaxed
      feather_stiffness: 0.0    # N m/rad about the feather axis (optional)
      feather_rest_deg: null    # relaxed feather angle (default: feather_neutral_deg)
      loss: 0.05                # fraction of the stored energy lost per load-unload (>= 0.05)
```

**How it is simulated (unsteady model).** The spring energy of each wing is
`E_s = 1/2 k_flap (phi - phi0)^2 + 1/2 k_feather (theta - theta0)^2`. Here
`phi` and `theta` are the wing's reference stroke and feather angles
(`WingKinematics.angles`, prescribed per physics step). The spring torque
acts between body and wing, so it does not change the force or moment on
the body. It changes what the actuator must supply:
`P_spring = dE_s/dt + loss * max(dE_s/dt, 0)`, as a telescoping finite
difference. Its integral over a cycle is exactly the loss. It is added to
the wing's power before the per-wing clip, so the spring returns energy
only to its own wing. Because the motion is prescribed, a spring helps
only if its stiffness matches the wing's inertia at the frequency
actually flown: `k = I omega^2`. A spring that is too stiff costs more than
no spring at all. Resonance has to be earned (test
`test_resonant_spring_must_be_earned`): in the hummingbird hover rig, a
tuned flap spring cuts the counted power from 114 to 55 W/kg (aerodynamic
alone: 35 W/kg; the remainder is the feathering inertia, which a flap
spring cannot store). The same spring at a quarter of the stiffness gives
92 W/kg, and at four times the stiffness 346 W/kg. Under the default
`quasi_steady` model there is no wing inertia, so the spring is ignored
except for its mass (`test_spring_is_ignored_by_the_quasi_steady_model`).
A model without a `spring` block behaves exactly as before.

**The limits, and why.**

| rule | value | justification |
|---|---|---|
| loss floor | `loss >= 0.05` (`spec.SPRING_LOSS_MIN`) | The best biological springs lose about 3 % (resilin, resilience about 97 %; Weis-Fogh 1961, Elvin et al. 2005) and tendon about 7-10 % (Ker 1981). Spring steel and carbon fibre lose about 1 % in the material, but their clamps, pivots and joints add friction. Elastomers lose 10-30 %. **All of these numbers are from memory, not re-checked.** 5 % is a little above the best biological spring, so a declared spring cannot beat biology. A higher `loss` may be declared. |
| spring mass | `sum 1/2 k theta_max^2 / 1000 J/kg`, added to `min_mass` (`spec.SPRING_ENERGY_DENSITY`) | A spring must store its largest energy without breaking. Storable energy per kg, at uniform stress: spring steel about 300-700 J/kg (σ = 1-1.5 GPa, E = 200 GPa, 7,850 kg/m³; coils store less), a carbon-fibre flexure in bending about 1,800 J/kg, tendon about 3,000 J/kg (**material constants from memory, not re-checked**). 1,000 J/kg is optimistic for metal and fair for a composite flexure. |
| deflection for the mass | the largest the `limits` allow (stroke amplitude + offset + half the differentials; feather amplitude + bias + half the differentials), plus the rest offset | The controller can command any of it, so the spring must survive it. A model that wants a lighter spring can lower its own limits. |
| rest angles | `|flap_rest_deg| <= 90`, `|feather_rest_deg| <= 180`; stiffness >= 0 | Sanity. |
| scope | unsteady model only (wing inertia exists only there) | Under `quasi_steady` a spring costs mass and does nothing else. Nobody should declare one before the default changes. |

**Fairness implications.**

- *The spring is a real design trade.* Its mass counts against the model.
  It helps only near one frequency. The zoo controllers vary the wingbeat
  frequency for thrust, and the power governor lowers it when power runs
  out, and both detune the spring. A spring-tuned model should therefore
  steer with amplitude or feather. A governor slowdown can also spiral:
  detuned, the spring costs power, so the governor slows the wing further.
  The zoo runs below show this.
- *The flap spring cannot store feathering energy.* A tanh flip is not
  harmonic, so a linear feather spring recovers only part of it. A model
  pays for fast flips with broad, heavy wings.
- *Initial energy is charged.* At reset (and whenever the engine restarts
  the actuator state) the energy already stored in the springs, times
  `1 + loss`, is added to `energy_used`, so a model that starts away from
  the rest angles cannot draw on free stored energy
  (`test_initial_spring_energy_is_charged_at_reset`).
- The previous free knob `eta` let any model claim perfect recovery at no
  cost. It is no longer a model setting.

### Wing mass: a size-scaled option

The unsteady model gives each wing strip the fairness mass floor
(`spec.AREAL_DENSITY`, 0.30 kg/m² rigid or membrane, 0.38 feathered). That
floor is right for a crow-sized wing but far too heavy for small wings,
and inertial power is proportional to wing mass. A fly wing at the floor
weighs 0.65 mg; with the rule below it weighs 1.7 µg.

`AeroOptions(wing_mass="scaled")` makes the areal density proportional to
wing length `R`, capped at the floor:

```
sigma = min(floor, 0.648 kg/m^2 per m * R)        (reaches the floor at R = 0.46 m)
```

The coefficient is wing density times dimensionless thickness, 1200 kg/m³
x 5.4e-4, measured on Drosophila wings by Lehmann & Dickinson (1997, full
text, Table 1 and Methods: 40 wings weighed per sample, five samples), who
also found the mass per area "isometric throughout the genus" over a
threefold range of body size. Built flapping-robot wings (Mylar on carbon
frames) follow `m = 3e-4 R^3` (mg, R in mm; n = 16, R² = 0.95; Nabawy &
Marcinkeviciute 2021, eq. from the data of Roll et al.), i.e. about
`1.0 R` kg/m² at a single-wing aspect ratio of 3.2: the same scaling, 1.5
times heavier. Not found in an opened source: wing masses of hummingbirds
and birds (Haque et al. 2023 scaled theirs from ruby-throated hummingbird
data in a supplement that was not opened). Stage A3 tried Song, Luo &
Hedrick 2014 (Europe PMC: server error), Tobalske et al. 2007 and an
Altshuler & Dudley PDF (both refused, HTTP 403) before its web access
ended; van den Berg & Rayner (1995) and Skandalis et al. were not reached.
The hummingbird stroke amplitude therefore still rests on Maeda et al.
(103 deg, opened) and Haque's tip speed (170 deg implied); the 150-180 deg
range stays unverified. The rule changes only the
inertia in the unsteady model; `min_mass` (fairness) still uses the floor.

Hover power in the wind tunnel (body fixed, default commands, governor
off, so the raw power is visible), W/kg of body mass:

| model | wing mass | no spring | tuned flap spring | tuned flap + feather springs | aerodynamic power alone | lift / weight |
|---|---|---|---|---|---|---|
| hummingbird | floor | 453 | 321 | 293 | 93 | 0.64 |
| hummingbird | scaled (x0.16) | 134 | 126 | 122 | 93 | 0.64 |
| dragonfly | floor | 246 | 157 | 148 | 64 | 0.57 |
| dragonfly | scaled (x0.37) | 119 | 96 | 93 | 64 | 0.57 |

Springs are tuned at the default frequency (`k = I omega^2` for the flap
and the feather axis, loss 0.05). The hover rig check of the fly: total
power 1,225 W/kg at the floor, 30 W/kg scaled, against the measured
mechanical 29-35 W/kg (Fry et al. 2005).

### The zoo under the new physics

The four published models were flown unchanged (same `model.yaml`, same
controllers): 10 s of free flight from the launch state at 30 m, then all
five challenges. The quasi-steady rows reproduce `results/` (unchanged
from stage A). The "springs + scaled" rows fly **scratch copies** (not in
`models/`) with tuned flap and feather springs (scaled wing mass:
hummingbird `k_flap` 0.0099, `k_feather` 0.0014 N m/rad; dragonfly 0.091 and
0.0029 per wing; loss 0.05) under `wing_mass="scaled"`.

| model | aero model | flies 10 s under its controller? | speed (m/s), pitch (deg), last 3 s | mean power (W/kg) | gust (m/s) | soaring (m) | agility (gates) | efficiency (mgd/E) | featherweight |
|---|---|---|---|---|---|---|---|---|---|
| hummingbird | quasi_steady | yes | 0.0, 0.0 | 64 | 9.66 | 2.6 | 33 | 0.69 | qualified |
| hummingbird | unsteady | no: falls 30 m in 6.2 s, governor 0.42 | 0.5, -5.0 | 106 | 0.00 | 0.95 | 0 | 0.00 | not qualified |
| hummingbird | unsteady, springs + scaled | no: falls 30 m in 8.4 s, governor 0.61 | 0.1, -0.1 | 101 | 0.00 | 1.08 | 0 | 0.00 | not qualified |
| dragonfly | quasi_steady | yes | 0.0, +17.7 | 61 | 10.94 | 6.9 | 20 | 0.82 | qualified |
| dragonfly | unsteady | no: falls 30 m in 7.6 s, governor 0.39 | 0.4, +17.2 | 105 | 0.00 | 0.82 | 0 | 0.00 | not qualified |
| dragonfly | unsteady, springs + scaled | no: sinks 28.6 m in 10 s, governor 0.50 | 0.2, +17.9 | 103 | 0.00 | 1.56 | 0 | 0.00 | not qualified |
| swift | quasi_steady | yes | 9.0, +0.5 | 40 | 10.42 | 55.6 | 21 | 2.16 | qualified |
| swift | unsteady | yes, sinking 0.9 m in 10 s at its maximum frequency | 7.8, +5.7 | 80 | 4.00 | 57.1 | 1 | 0.00 | qualified |
| crow | quasi_steady | yes | 9.0, -2.3 | 32 | 11.39 | 50.9 | 17 | 2.79 | qualified |
| crow | unsteady | yes | 9.0, -4.9 | 50 | 8.09 | 73.8 | 4 | 1.75 | qualified |

**Can each model fly within the limits once retuned?** Answered in the
wind tunnel with a free search over the kinematics within the fairness
limits (frequency <= `f_max`, stroke amplitude <= `stroke_amp_max_deg`,
feather amplitude, feather bias, body angle; for the hoverers also the
wing surface, flat rigid or 9-deg membrane, the wing-mass rule and tuned
flap + feather springs at the chosen frequency), governor off, power
counted as the engine counts it. Pitch trim by the tail is not checked.

| model | can it fly at <= 100 W/kg? | best point found | what it would need |
|---|---|---|---|
| hummingbird | **no** | 0.82 of its weight at 97 W/kg (membrane 9 deg, scaled wing mass, springs, 80 deg amplitude, 25.8 Hz, feather amplitude -40 deg); at the floor wing mass no point under 100 W/kg | weight carried at 145 W/kg (29.4 Hz), so about 130 W/kg by interpolation; at the floor mass over 300 W/kg |
| dragonfly | **no, marginally** | 0.93 of its weight at 92 W/kg (membrane 9 deg, scaled, springs, 55 deg, 15.1 Hz, -50 deg) | weight carried at 114 W/kg (-40 deg), about 105 W/kg by interpolation; floor mass: about 195 W/kg with springs |
| swift | **yes** | at 9 m/s: lift 1.14 W, thrust > drag at 54 W/kg (body 0 deg, 7.2 Hz, 45 deg, feather bias +5); at 7 m/s: 50 W/kg | its controller runs out of frequency (12 Hz): retune amplitude and feather bias |
| crow | **yes** | at 7 m/s: lift 1.04 W, thrust > drag at 20 W/kg; at 9 m/s 44 W/kg | already flies with its controller |

Searched grid: hover models 5 frequencies x 3 amplitudes x 4 feather
amplitudes x 2 surfaces x 2 mass rules x springs on/off, then a finer
frequency scan for the best combination; birds 4 body angles x 3
frequencies x 2 amplitudes x 4 feather biases x 2 feather amplitudes at 7
and 9 m/s. Scripts and raw results are not part of the repository.

What would need retuning in stage B (not done here):

- **Hummingbird, dragonfly:** a membrane (or cambered) wing, maximum stroke
  amplitude at lower frequency, tuned flap and feather springs, and a
  controller that steers by amplitude and feather rather than frequency
  (frequency changes detune the springs). Under the 100 W/kg limit the
  hummingbird still cannot hover with any kinematics found; the dragonfly
  is within 10 %; a larger wing area would be the next lever (a design
  change, not a retune).
- **Swift:** retrim (more amplitude, feather bias) so it no longer runs at
  `f_max`; its efficiency score fell to 0 and gust to 4.0 m/s.
- **Crow:** flies; controller gains and trim for agility (4 gates).

### Overall judgement by regime (stage A3)

Is the unsteady model closer to measurements than the quasi-steady one?
Same rigs, held-out numbers:

| regime | measured | quasi-steady | unsteady | verdict |
|---|---|---|---|---|
| insect hover (Drosophila, 140 deg) | weight 1.00; P_aero 29 W/kg | 0.89; 25 W/kg | 0.74; 28 W/kg | mixed: QS 11 % short in lift and 14 % low in power; unsteady 26 % short, power within 3 %. About the same overall. |
| hummingbird hover, 170 deg (membrane 9 deg) | 1.00; 47-64 W/kg (CFD) | 1.09; 108 W/kg | 0.82; 66 W/kg | mixed: QS lift +9 %, power 68 % above the band; unsteady lift -18 %, power 3 % above. Unsteady closer on power, QS on lift. |
| hummingbird hover, 140 deg | same | 0.73 | 0.54 | QS closer, both short |
| robot hover (amplitude unknown) | 1.00 | 0.86 at 180 deg | 0.42 at 180 deg | QS closer |
| revolving wing (upright Kruyt, fitted for unsteady) | CL 1.55 / CD 0.56 at 45 deg, CD 1.83 at 90 | 1.88 / 1.95; 3.04 | 1.36 / 0.54; 1.83 | unsteady closer (fitted; drag is the large difference) |
| robotic wing optimum angle | 50 deg | 50 | 50 | same |
| gliding, jackdaw | L/D 12.6 at 8.5 m/s | 4.2 at 11.5 | 9.0 at 8.5 | unsteady much closer, still 29 % low |
| gliding, swift (zoo model vs real swift) | 12.5 at 9.5 m/s | 4.4 at 8 | 6.2 at 8 | unsteady closer, still 50 % low |
| bird-scale flapping cruise | no measured power or force opened | flies | flies | not judged: no reference |

**Where the reduced-order approach has hit a ceiling.**

- *Hover lift.* Steady revolving-wing polars (the only force data with a
  bird wing in this regime), blade elements and a uniform momentum inflow
  leave the hummingbird about 20 % short at the largest plausible
  amplitude, and twist and deviation move it by a few per cent. The
  missing part is unsteady vortex dynamics (wake capture, the early-stroke
  leading-edge vortex growth, stroke-reversal effects), which a
  quasi-steady polar cannot represent without a fitted fudge factor.
- *The LEV-to-attached transition (Re 1e4-1e5).* Not a model-form limit
  but a data gap: without measured low-Re bird-wing polars the band is a
  guess, and the glides are 29-50 % low.

**Update (reference solver).** The 2-D discrete-vortex reference proposed
below now exists. Its results and what it changed are in
[Reference solver](#reference-solver-2-d-discrete-vortex-method-offline).
In short, it did not lift the hover ceiling. The one correction it supports
(a rotational gain of 1.5) moves no held-out measurement by more than 0.02.
The verdicts in the table above are unchanged.

**What would be needed** (written before the reference was built). An
offline reference computation to calibrate against, kept out of the
runtime path:

- a 2-D discrete-vortex method with leading- and trailing-edge shedding
  (e.g. the LDVM family): roughly 400-800 lines of numpy, O(N²) Biot-Savart
  per step with a few thousand vortices, minutes per flapping case. It
  would calibrate the separated/attached blend, wake capture and the
  stroke-reversal forces per section, but not 3-D effects (spanwise flow,
  tip vortex);
- a 3-D unsteady vortex-lattice method with leading-edge separation:
  roughly 1,500-2,500 lines of numpy, O(N²) with 10^3-10^4 panels plus
  wake, hours per case in pure numpy. It would give the spanwise load and
  the induced flow that the uniform momentum inflow lacks.

These line counts and run times are engineering estimates, not measured.
Either would still need validation against the same few measurements
used here.

## Reference solver: 2-D discrete-vortex method (offline)

`ornizoo/reference/` holds an offline 2-D reference. It is numpy only and
never runs in the simulation loop. It exists to diagnose the fast models,
not to fly them.

| file | content |
|---|---|
| `reference/dvm.py` | the discrete-vortex solver (`DVM`, `forward_motion`, `hover_motion`) |
| `reference/theory.py` | exact Theodorsen C(k) (Bessel functions) and exact Wagner function (Fourier inversion of C(k)) |
| `reference/section.py` | `fast_section`: the fast models (quasi-steady or unsteady) on the same 2-D section and motion |
| `reference/hoverset.py` | the hover cases, the training/test split and the reference settings |
| `reference/hover_reference.json` | stored reference results (`tools/dvm_reference.py`, about 15 min on 20 cores) |
| `tools/dvm_verify.py` | verification numbers and `docs/media/dvm_*.png` (about 5 min) |
| `tools/dvm_calibrate.py` | the fit of the correction below (about 20 s) |
| `tests/test_dvm.py` | verification tests: 13 in the default run (about 15 s) and 4 marked `slow` (about 50 s, `pytest -m slow`) |

### Formulation

The solver follows the LDVM of Ramesh et al. (2014) (Ramesh, Gopalarathnam,
Granlund, Ol & Edwards, J Fluid Mech 751:500-538,
doi:10.1017/jfm.2014.297). Only the record and abstract were opened, so
the details below are this implementation's. Where they rest on the
paper's text, they come from memory, not re-checked.

- **Plate.** A thin plate, optionally cambered, in arbitrary 2-D motion
  (sweep or heave, plunge, pitch about any pivot). The bound vorticity is a
  Glauert series in θ, with the chord ξ = c(1 - cos θ)/2. It is collocated
  at 80 midpoints and the coefficients are fitted by least squares. Every
  map from the normal-velocity distribution W to A0, A1 and the bound
  circulation is linear, so each step costs one Biot-Savart evaluation and
  a 1x1 or 2x2 solve.
- **Shedding.** A trailing-edge vortex is shed every step and fixed by
  Kelvin's theorem. A leading-edge vortex is shed when |A0| exceeds a
  critical leading-edge suction parameter. The 2x2 system (Kelvin plus
  A0 = ±LESP_crit) then gives both strengths. `lesp_crit = 0` is the
  classic two-point-shedding model (Katz 1981; Ansari, Żbikowski & Knowles
  2006; all from memory, not re-checked); `inf` is attached flow. New
  vortices are placed one third of the way from the edge to the last
  vortex shed there (Ramesh's rule), and never inside the plate (clamp,
  then a minimum-gap push).
- **Vortices.** Algebraic (Kaufmann/Scully) blobs with core 0.02 c, moved
  by forward Euler. The plate sees the free vortices through a smaller core
  (0.002 c). A larger core smooths the near-wake downwash and puts the
  Theodorsen amplitude 14 % high at k = 1. Optional viscous core spreading
  is applied: δ² grows by 4ν dt, as in a Lamb-Oseen vortex (from memory, not
  re-checked; the consistency of this scheme is debated, Greengard 1985,
  from memory). With ν = 1/150 it stands in for Re 150 in the hover set.
- **Forces.** The primary force is the impulse force F = -ρ dI/dt, with
  I = ρ Σ Γ (z, -x) over the bound sheet and all free vortices. It is
  corrected for the clamp and push displacements. The cross-check is the
  unsteady Bernoulli integral over the plate plus the leading-edge suction
  ρπc A0². The two agree within 0.5 % in attached flow (s > 1). Once
  leading-edge vortices are shed they disagree badly, so the Bernoulli force
  is a check for attached flow only.
- **Bounded cost.** Same-sign vortices beyond 1.5 c are merged on 0.1 c
  cells every 4 steps (circulation and its first moment conserved; tested
  in `test_amalgamation_conserves_circulation_and_impulse`). Vortices beyond
  40 c go to a reservoir that keeps their impulse.

**Stated convergence.** In attached flow, halving dt from 0.02 to 0.01
c/U changes the Wagner response by less than 0.005 for s ≥ 2. For
k ≤ 1 it lowers the Theodorsen amplitude error by about a quarter (at k = 1,
from 6.3 % to 4.9 % in plunge) and the phase error by 0.2-0.4 deg. A
further halving to 0.005 gives 4.4 %, so the error tends to a residual of
about 4 % that does not depend on dt (vortex core and placement). This
convergence holds only while the minimum gap of a new vortex from the
plate (`min_gap`, default the core, 0.02) is below the distance travelled
per step. With the default gap at dt = 0.005 the k = 1 error rises again,
to 7.6 %. The k = 2 verification points (dt 0.0105 and 0.0052) were run
with the default gap, which is why they get worse as dt halves (4.5 % to
6.7 %). For dt < 0.02, pass `min_gap` ≤ dt/4. The stored hover reference
uses dt = 0.02 with the default gap. The dominant first-order error is the shed-vortex placement: a
fraction of 0 or 1/3 of the last step moves the k = 1 amplitude from -6 %
to +6 % at dt 0.02. Ramesh's 1/3 is kept. In separated hover, with the wake
dropped, the cycle-mean CL is periodic to 0.1 % in most cases. Varying the
merge distance from 1.5 to 5 c, the viscosity or the downwash moves
individual full-wake cases by ±50 %, because the full-wake runs are not
convergent (see the limits below).

### Verification

| case | theory or published value | solver | tolerance (test) | source opened |
|---|---|---|---|---|
| Wagner indicial lift, step of 3 deg | exact φ(s) (Fourier inversion, `theory.wagner`) | error 0.029, 0.020, 0.014, 0.008, 0.004, 0.001 at s = 0.5, 1, 2, 5, 10, 20 (dt 0.02) | < 0.035 for s ≥ 0.5; < 0.006 for s ≥ 10 | Wagner 1925: textbook, from memory; checked against exact C(k) |
| steady lift slope (s = 20, attached) | 2π sin α | within 1 % | 1 % | thin-airfoil theory |
| impulse vs Bernoulli force, attached | equal | within 0.5 % for s ≥ 1 | 1 % | — |
| Jones approximation vs exact Wagner | — | within 0.01 for s ≤ 100 | 0.01 | coefficients from memory (above) |
| Theodorsen, harmonic plunge (0.05 c) and pitch (2 deg), k = 0.1 / 0.25 / 0.5 / 1 / 2 | exact C(k) (`theory.theodorsen`; Wronskian 9e-13) | amplitude high by 0.2-0.7 / 1.4-1.9 / 2.8-4.3 / 4.3-6.3 / 4.5-7.7 %; phase within 1.7 deg everywhere (`tools/dvm_verify.py`, `docs/media/dvm_verification.png`) | amplitude 7 %, phase 3 deg at k = 0.5 and 1; 1.5 % and 1 deg at k = 0.1 (slow) | Theodorsen 1935: textbook, from memory |
| impulsive start at 45 deg, fully separated, inviscid | Dickinson & Götz 1993 (3-D wing, Re ~ 10²-10³): CL ~ 1.5-2 for a few chords, then a drop (from memory, not re-checked) | CL about 2.3 for 2.5 chords, a dip to 1.2-1.4 at 3-5 chords as the first LEV sheds, then 2.5; mean about 2; CD ≈ CL throughout (pure normal force) | CL/CD = 1 ± 0.1; peak in the first 2 chords; 1 < mean CL < 3 | not opened |
| hover, symmetric / advanced / delayed flip, A/c 3-5 | Wang, Birch & Dickinson 2004: 2-D computations close to 3-D experiments; the delayed case lags; forces almost periodic quickly | without the wake: delayed 0.60-0.69 of symmetric (agrees); advanced 0.85-1.00 of symmetric (the experiments find advanced best: disagrees). With the wake: not periodic (disagrees) | stored-result tests: delayed < 0.9 symmetric; 0.8 < advanced/symmetric < 1 | abstract only |

### What the hover reference gives

Each hover case is a 2-D section: chord 1, mean sweep speed 1, sinusoidal
sweep of A chords, tanh flip (sharpness `k_flip`) about the quarter chord,
45 deg at mid-stroke. The section flaps in a uniform downwash of 0.25 of
the mean sweep speed, the momentum value for a hovering fly or
hummingbird at the radius of gyration. Settings: Re 150 by core spreading,
two-edge shedding, dt 0.02, 10 cycles, cycles 3-10 phase-averaged. Each case
runs twice: with the full wake, and with the wake dropped at every
reversal (only the vortices of the current half-stroke kept). CL and CD
are the mean vertical and horizontal force over ½ρ U_mean² c.

| case | set | DVM, wake dropped: CL ± s.e. / CD | DVM, full wake: CL ± s.e. / CD | unsteady (fast): CL / CD | quasi-steady: CL / CD |
|---|---|---|---|---|---|
| A3_sym | training | 3.79 ± 0.00 / 4.24 | 2.69 ± 0.12 / 3.35 | 1.52 / 2.54 | 1.88 / 1.65 |
| A3_adv | training | 3.78 ± 0.00 / 4.53 | 1.20 ± 0.36 / 4.93 | 1.63 / 3.78 | 1.77 / 1.85 |
| A3_del | training | 2.54 ± 0.00 / 2.61 | 2.07 ± 0.09 / 2.70 | 1.21 / 1.62 | 1.77 / 1.85 |
| A6_sym | training | 3.74 ± 0.00 / 3.60 | 3.57 ± 0.12 / 3.78 | 1.52 / 2.04 | 1.88 / 1.65 |
| A6_adv | training | 3.34 ± 0.00 / 3.61 | 1.78 ± 0.48 / 3.27 | 1.52 / 2.73 | 1.77 / 1.85 |
| A6_del | training | 2.24 ± 0.08 / 2.12 | 3.71 ± 0.18 / 4.15 | 1.31 / 1.73 | 1.77 / 1.85 |
| A4_a30 | training | 3.03 ± 0.00 / 2.43 | 0.98 ± 0.13 / 1.85 | 1.11 / 1.46 | 1.37 / 0.74 |
| A4_a60 | training | 2.72 ± 0.00 / 4.43 | 3.10 ± 0.32 / 5.09 | 1.43 / 3.14 | 1.81 / 2.63 |
| A4_devU (deviation 0.5 c, U-shaped) | training | 3.83 ± 0.00 / 4.34 | 3.46 ± 0.32 / 5.16 | 1.60 / 2.38 | 1.87 / 1.65 |
| A4_sym | test | 3.82 ± 0.00 / 3.87 | 3.19 ± 0.07 / 3.26 | 1.52 / 2.25 | 1.88 / 1.65 |
| A4_adv | test | 3.53 ± 0.00 / 3.96 | 1.46 ± 0.35 / 4.41 | 1.57 / 3.21 | 1.77 / 1.85 |
| A4_del | test | 2.65 ± 0.03 / 2.66 | 2.70 ± 0.06 / 3.00 | 1.26 / 1.58 | 1.77 / 1.85 |
| A8_sym | test | 3.57 ± 0.00 / 2.80 | 4.32 ± 0.16 / 4.15 | 1.52 / 1.97 | 1.88 / 1.65 |
| A8_adv | test | 3.03 ± 0.00 / 3.83 | 2.61 ± 0.26 / 3.62 | 1.49 / 2.53 | 1.77 / 1.85 |
| A8_del | test | 2.14 ± 0.00 / 2.29 | 4.34 ± 0.25 / 3.60 | 1.34 / 1.81 | 1.77 / 1.85 |
| A4_dev45 (deviation phase 45 deg) | test | 4.03 ± 0.07 / 4.34 | 4.21 ± 0.13 / 5.02 | 1.41 / 2.23 | 1.71 / 1.55 |
| A4_kflip5 (faster flip) | test | 3.97 ± 0.00 / 4.32 | 2.84 ± 0.25 / 3.55 | 1.51 / 2.45 | 1.86 / 1.60 |

(Advanced and delayed: flip shifted by ±0.08 of the cycle.)

What this says about the fast models:

1. **The level is not comparable.** The inviscid 2-D reference gives about
   2.2x the fast model's lift (fast/reference = 0.45 in every set). Its
   separated plate carries more normal force than any measured wing:
   CL about 2 at 45 deg from an impulsive start, against the measured
   revolving-wing CL of 1.55 (Kruyt 2014). The level stays with the
   measured polars. Only shapes (ratios between cases) are used below.
2. **Delayed rotation is under-penalised.** Delayed/symmetric lift at A/c
   3 / 4 / 6 / 8 is 0.67 / 0.69 / 0.60 / 0.60 in the reference, against
   0.79 / 0.83 / 0.86 / 0.88 for the unsteady model and 0.94 for the
   quasi-steady one (which has no rotational force, so it cannot tell a
   delayed flip from an advanced one). In the reference the wing,
   translating at the wrong incidence after reversal, sheds vorticity that
   stays beside it for the whole half-stroke. The mid-stroke lift peak
   comes late and low: at A/c 6 the scaled reference peaks at 2.5 against the fast model's 3.1. The fast model's lift
   recovers at once.
3. **Advanced rotation.** The reference finds advanced/symmetric 1.00 /
   0.93 / 0.89 / 0.85. The unsteady model gives 1.07 / 1.03 / 1.00 / 0.98
   and the quasi-steady one 0.94. The robotic-wing experiments put advanced
   at least as high as symmetric. This 2-D reference does not reproduce
   that, so it is not used as a target for the advanced cases (see the
   correction).
4. **Wake capture cannot be calibrated from it.** With the full wake, the
   cycle means wander by up to ±50 % (A3_adv: 1.20 ± 0.36). The no-wake
   runs are periodic to 0.1 %. The wander persists with a downwash of
   0.4, with 3x the viscosity, and with merging at 5 c instead of 1.5 c.
   The shed vortex pairs in 2-D stay near the wing and are hit again
   (`docs/media/dvm_hover_snapshot.png`), which a 3-D wing with tip
   vortices and spanwise flow does not see (see the limits). The full-wake
   minus no-wake difference is therefore not a usable "wake-capture"
   target, and no wake-capture term was added.
5. **Attached forward flight agrees.** For harmonic heave and pitch at 4
   deg mean incidence (Re 10⁶, k 0.05-0.8), the unsteady model is within
   5 % of the reference in mean lift, within 7 % in first-harmonic
   amplitude and within 1.7 deg in phase. The quasi-steady model gives a
   mean CL of 0.25 against 0.44 (its plate polar has a lower lift slope),
   and phase errors up to 65 deg.

### The correction: rotational gain

The only physically structured term the reference supported is a
multiplier on the separated rotational circulation:

    f_rot = rot_gain · ρ π c² dr · U · r · (ξ34 - x0) · (1 - W)

where (ξ34 - x0) is 0.5 at small angles and (1 - W) is the separated
fraction. The default rot_gain is 1, the thin-airfoil value. Fitted value:
`ROT_GAIN_DVM = 1.5` (`AeroOptions(rot_gain=1.5)`, exposed as
`UNSTEADY_DVM`).

- **Target.** The shape of the mean lift over cases at 45 deg: the rms of
  log(fast / reference) about its mean. The common scale is left free.
  A4_a30 and A4_a60 are printed but not fitted: the angle dependence
  belongs to the measured polars.
- **Training set** (`hoverset.TRAINING`): A3 and A6, each symmetric,
  advanced and delayed, plus A4_devU.
- **Test set** (`hoverset.TEST`): A4 and A8, each symmetric, advanced and
  delayed, plus A4_dev45 and A4_kflip5. These are new amplitudes, a new
  deviation phase and a new flip speed.
- **Result** (`tools/dvm_calibrate.py`). Shape error 12.1 % to 10.6 % on
  training (minimum at 1.5-1.75) and 16.7 % to 15.9 % on test. Delayed
  cases move by 3-8 %. The largest test residuals stay: A8_del is 1.37x
  too high (from 1.41x) and A4_dev45 0.80x too low.
- **Tried and rejected** (worse on training, so not kept): a first-order
  lag of the separated normal force in chords travelled (0.25-3 c),
  symmetric or growth-only, and a Wagner (Jones) lag of the separated
  circulation with weight 0.25-1. All raised the training shape error to
  13-73 %. A lag damps the wrong-incidence phase of a delayed flip and
  makes it look better, not worse.

**Effect on the measurements** (`tools/validate_aero.py`, column
"unsteady + DVM rot. gain"). Fly, hummingbird and robot hover, the
revolving wings (upright, inverted, flat) and both glides are unchanged to
two decimals. In the robotic-wing flip-timing test, advanced / symmetric /
delayed moves from 0.74 / 0.79 / 0.62 to 0.76 / 0.79 / 0.61. **Advanced
still does not beat symmetric.** The correction improves the 2-D shape
modestly and changes no measured quantity, so it is offered as an option
and the "unsteady" model keeps rot_gain = 1. The default model stays
`quasi_steady`.

**The LESP transition.** The LDVM's critical LESP values (they depend on
airfoil and Re) are in Ramesh et al. 2014, which was not opened. A search
snippet mentions 0.11 for one case. That was not verified, so no
critical-LESP value is used. The reference runs fully separated
(LESP_crit = 0) or fully attached, and the LEV-to-attached transition of
the fast model (Re 1e4-1e5) remains a data gap.

**Cost per step.** The option adds one comparison per strip call. It was
measured as above: 200 control steps, best of 3, this machine. The first
column set was taken before the change, while another heavy job shared
the machine; the second after it, on a quieter machine:

| model | before: quasi_steady / unsteady (µs/step) | after: quasi_steady / unsteady / unsteady + rot. gain (µs/step) |
|---|---|---|
| hummingbird | 282 / 766 | 154 / 386 / 397 |
| dragonfly | 326 / 911 | 140 / 426 / 467 |
| swift | 618 / 1228 | 242 / 561 / 443 |
| crow | 591 / 1312 | 279 / 608 / 547 |

The two unsteady columns of the "after" run differ by ±20 % in both
directions, which is timing noise. The correction has no measurable
cost, and the ratio of unsteady to quasi-steady stays at 2.2-3.0.

### Limits of the 2-D reference

- **No 3-D LEV stabilisation.** On a revolving or flapping 3-D wing, the
  LEV is held by spanwise flow and rotational accelerations (Lentink &
  Dickinson 2009, opened earlier). In 2-D it grows and sheds every few
  chords. This is why the inviscid separated plate over-predicts force
  (point 1) and why long strokes (A/c 8) are not credible beyond their
  first chords. The reference does not fix this. Only shapes, and only up
  to A/c 8, are used.
- **No tip vortices or induced flow** other than the imposed uniform
  downwash. This is why the full-wake runs are chaotic (point 4).
- **Viscous effects** only as core spreading. There is no boundary layer,
  no skin friction and no Re-dependent separation; the separation point
  is fixed at the edges.
- **Leading-edge criterion.** LESP_crit is not sourced (above).
- **Numerics.** Forward Euler, blob cores, edge clamping and merging
  are all first-order. In separated flow, the impulse and Bernoulli forces
  disagree. The impulse force, which needs no pressure on the plate, is
  the one used.

### Sources retried for this stage

Values were transcribed, never downloaded as data. Bot checks were not
bypassed.

- Wang ZJ, Birch JM, Dickinson MH (2004) J Exp Biol 207:449-460,
  doi:10.1242/jeb.00739: abstract only (the PDF text could not be
  extracted). It gives stroke amplitudes of 3-5 chords and says the 2-D
  computed drag compares well with the 3-D experiments in all cases, while
  the lift lags in the delayed case. It set the hover set's amplitudes and
  the flip-timing check.
- Ramesh et al. (2014), above: record and abstract only. No critical
  LESP was transcribed.
- Lees JJ, Dimitriadis G, Nudds RL (2016) PeerJ 4:e2495,
  doi:10.7717/peerj.2495: full text (Europe PMC). Dried, isolated wings of
  10 species at 8-16 m/s. For the jackdaw: CL_max 1.09 ± 0.1, CD_min 0.09
  ± 0.01, max L/D 4.01 ± 0.12; across species, max L/D 2.8-4.0. It quotes
  Withers (1981) for max L/D up to about 17 in gliding specialists and
  3.8-6 otherwise. A dried wing without a body or a live bird's shape
  control does not pin the live-bird glide (12.6), so the glides stay held
  out and the LEV-to-attached band was not changed.
- Withers PC (1981) J Exp Biol 90:143-162: through Lees et al. 2016 and an
  abstract summary only. It reports CL_max 0.8-1.2 and max L/D 3-17. The
  Re range could not be confirmed.
- van den Berg C, Rayner JMV (1995) J Exp Biol 198:1655-1664: abstract
  only. 29 bird and 3 bat species; the moment of inertia scales with
  wing mass × length² (r² = 0.997); inertial power is 11-15 % of minimum
  power. The abstract gives no wing-mass fractions, so the wing-mass
  option was not changed.
- Tobalske BW, Warrick DR, Clark CJ, Powers DR, Hedrick TL, Hyder GA,
  Biewener AA (2007) J Exp Biol 210:2368-2382, doi:10.1242/jeb.005686:
  abstract (Europe PMC record; two other hosts returned HTTP 403). Rufous
  hummingbirds, 3 g, N = 5, 0-12 m/s in a wind tunnel, 500 Hz video.
  Wingbeat frequency did not change significantly with speed, and the
  wingtip-span ratio averaged 93 %. The abstract has no force values, and
  nothing in the model was changed.
- Song J, Luo H, Hedrick TL (2014) J R Soc Interface 11:20140541: still
  not opened (bot check at PMC, server error at Europe PMC, HTTP 403 at
  the publisher). Not used.
- Altshuler and Lentink et al. 2007 (swift wings): not reached in this
  stage. Dickinson & Götz 1993 and Sane & Dickinson 2002 were not opened.
  Values attributed to them above are from memory, not re-checked.

### Is a 3-D unsteady vortex-lattice reference worth building?

An estimate, not measured. A UVLM with leading-edge separation would cost
roughly 1,500-2,500 lines of numpy and O(N²) work with 10³-10⁴ panels plus
wake. That is hours per flapping case in pure numpy, or minutes with a
fast-multipole or compiled kernel. Worth it, by regime:

- **Hover (insects, hummingbird): yes, the most useful.** The fast model's
  20-26 % lift shortfall and the advanced-flip question are both 3-D
  wake/induced-flow questions (tip vortex, spanwise LEV stabilisation,
  non-uniform downwash) that this 2-D reference cannot answer. A UVLM would
  still need an LEV model (e.g. leading-edge suction shedding), so its
  separated force level would still have to be pinned to the revolving-wing
  measurements.
- **Bird flapping cruise:** moderately. Attached flow is where a UVLM is
  most reliable, and it would give the spanwise load and the wake-induced
  drag that blade elements lack. No measured force or power was opened to
  check it against.
- **Gliding: no.** The glide misses come from the unknown LEV-to-attached
  transition at Re 1e4-1e5. That is a viscous, airfoil-section question
  that a potential-flow UVLM inherits rather than answers. Measured low-Re
  section polars would help more.

The bird-cruise and gliding questions are now answered for attached flow by
Ptera Software. See [Reference solver: Ptera Software](#reference-solver-ptera-software-3-d-unsteady-vortex-lattice-optional-offline).

### Is the unsteady model fit to be the only model?

Not yet. It is closer than the quasi-steady model on power, the revolving
wing and gliding. It is further from measurements on hover lift (fly 0.74,
hummingbird 0.82 at 170 deg, robot 0.42) and does not reproduce the
advanced-flip benefit. The 2-D reference confirms its attached-flow
dynamics and finds its rotation timing too forgiving, but supplies no
correction that closes the hover gap. Both models should be kept, with
`quasi_steady` as the default.

## Reference solver: Ptera Software, 3-D unsteady vortex lattice (optional, offline)

This stage answers the 3-D question left open above for the regime the
project now focuses on: the crow in gliding and flapping cruise.

**What Ptera Software is.** [Ptera Software](https://github.com/camUrban/PteraSoftware)
is an open-source Python unsteady ring vortex-lattice method (UVLM) for
flapping wings. Each wing is a lattice of ring vortices on its mean camber
surface. The wake is shed from the trailing edge every time step and convected
with the free stream (prescribed wake, used here) or with the local velocity
(free wake). Loads come from the Kutta-Joukowski theorem on every vortex leg
plus the unsteady term ρ ∂Γ/∂t A. It is MIT licensed (LICENSE.md and
CITATION.cff of the repository). Cite it as Urban C and the Ptera Software
contributors, *Ptera Software*, doi:[10.5281/zenodo.19229119](https://doi.org/10.5281/zenodo.19229119).
None of its code is copied here. ornizoo does not depend on it.

**What it does and does not model.**

- Modelled: 3-D potential flow; finite span and tip vortices; the real,
  time-varying downwash of the shed wake (no momentum disc); added mass
  (through ∂Γ/∂t); camber; twist; the spanwise load distribution; folding
  geometry. It runs with any prescribed motion of every section.
- Not modelled: viscosity. There is no skin friction or profile drag, no
  stall, no leading-edge vortex and no separation. Thickness is ignored (the
  lattice sits on the camber surface). The body is not modelled.
- Consequences: Ptera is a reference for attached flow only. Every
  comparison below adds the same profile drag to Ptera that our models use.
  Hover, where lift comes from a separated leading-edge vortex, is outside
  what it can check, so no hover case was run.

### The bridge

| Piece | Role |
|---|---|
| `ornizoo/reference/ptera_bridge.py` | Exports a case to JSON. It never imports Ptera. It also flies the same case with our models in a wing-only rig (no tail, no fuselage, body fixed in the stream, momentum inflow on). |
| `tools/ptera_runner.py` | Run with *Ptera's* interpreter. Builds the Ptera problem from the JSON, solves it and writes the loads back as JSON. |
| `tools/ptera_compare.py` | Runs every case, caches the results, and prints the tables and plots of this section. |

To reproduce:

```
python tools/ptera_compare.py --ptera-python <python of an environment with pterasoftware>
```

The interpreter can also be given in the `PTERA_PYTHON` environment
variable. The larger-wing candidate's model folder is outside the repository.
Pass it with `--candb <folder>`; without it, the tool rebuilds the candidate
from the numbers in `CANDB`. Ptera subprocesses run with
`PYTHONDONTWRITEBYTECODE=1` and a Numba cache in the system temp folder, never in the Ptera installation. Without
an interpreter, `tests/test_ptera_bridge.py` skips the two Ptera tests.

**Geometry.** The case gives, at every time step of one wingbeat, the
leading point, chord direction and normal of every spanwise station of the
right wing. Ptera mirrors that wing to make the left one. The stations
follow exactly the kinematics of `WingKinematics.strip_geometry`: stroke,
feather (flip function, twist gains), the feather axis at c/4, and the hand
rotating about the wrist. A test checks this against the engine's strips. The
default mesh is 4 arm and 5 hand segments of 2 panels each, so 18 × 6 panels
per wing. Each section's motion is a custom periodic function sampled from our
kinematics, so the geometry is reproduced exactly: the largest distance
between our edge points and Ptera's panel corners was at most 1.3 × 10⁻¹⁵ m
over all 48 runs. Rigid camber δ (our zero-lift shift) becomes a parabolic mean line with
h/c = δ/2 (thin-airfoil α_L0 = −2h/c).

**Two ways to treat the body.** Our wings start at `root`, 4 cm off the
plane of symmetry. Ptera, taken literally ("body gap"), sheds a strong vortex
at each inner edge and loses lift near the root. Our momentum inflow instead
spans the whole disc, root gap included. Option `body_carry` extends the root
section to the plane of symmetry ("roots joined"). The runner then also
reports the wings' share without the panels inside the body. A real body
carries some of that lift, so the truth lies between the two. Roots joined is
robust in steady flow. When flapping, the two half-wings meet at the plane of
symmetry, and that produced force spikes in 11 of the 12 cruise cases (see
below). Those results are discarded.

**Signs and axes.** Ptera's geometry axes are x aft, y right, z up: a body
vector (x, y, z) maps to (−x, −y, z). Its moments about the CG are converted
the same way and reported as our T_y (> 0 nose down). These were checked as
follows:

- zero lift at α = 0 on a flat wing;
- lift up and drag aft at α > 0;
- a wing behind the CoM gives T_y > 0 with arm 0.490 m (0.5 m expected; the
  difference is the centre of pressure, slightly ahead of c/4);
- the side force of every case is below 10⁻⁷ N, except two roots-joined
  runs that spiked and were discarded.

**Power.** Power is the power the wings put into the air, −Σ F_panel ·
v_panel, with the panel velocity from the prescribed motion. Two variants
were computed: the load applied at the panel's bound-vortex line, and at its
centroid. They differ by 2 %.

### Sanity checks

Run on flat, unswept wings at 10 m/s.

| wing | Ptera lift slope (1/rad) | lifting line | Helmbold | Ptera e | lifting-line e |
|---|---|---|---|---|---|
| rectangular, aspect ratio 6 | 4.240 | 4.530 | 4.529 | 0.991 | 0.954 |
| rectangular, aspect ratio 12 | 5.053 | 5.199 | 5.323 | 0.957 | 0.907 |
| taper 0.5, aspect ratio 8 | 4.755 | 4.964 | 4.906 | 1.006 | 0.983 |

| rectangular aspect ratio 6, panels per wing | 10 × 4 | 40 × 6 | 80 × 8 |
|---|---|---|---|
| lift slope (1/rad) | 4.342 | 4.240 | 4.216 |
| e | 1.032 | 0.991 | 0.980 |

The lift slopes converge with the mesh to 3-6 % below the lifting line.
That is the known bias of lifting-line theory at low aspect ratio: it has no
chordwise loading. The span efficiency is derived from the near-field
(Joukowski) induced drag. It comes out 2-6 % above the lifting line and
converges downwards. It is accurate to a few per cent only.

| heave, rectangular aspect ratio 16, mid-semispan strip, h₀ = 0.05 c | k = 0.2 | k = 0.5 | k = 1.0 |
|---|---|---|---|
| lift amplitude / Theodorsen (2-D) | 0.986 | 1.026 | 1.121 |
| phase − Theodorsen (deg) | −5.3 | −7.3 | −7.7 |

These runs used 40-60 steps per cycle and 3 cycles, with the wake cut at 2
cycles. The steady lift at that station is 0.906 of 2πα (3-D loss). The
unsteady amplitude is within 12 % of the 2-D theory, with a phase lag of
5-8°. Dividing by the steady 3-D factor overshoots by 9-24 %. The
non-circulatory part, which the 3-D loss does not reduce, was not separated
out, so this check is good to about 10-20 % in amplitude and 8° in phase.

**Convergence on the crow** (cruise point, no fold, body gap):

| Ptera variant | lift (N) | thrust (N) | moment (N m) | power (W), bound vortex / centroid | panels | run (s) |
|---|---|---|---|---|---|---|
| base: 18 × 6 per wing, 53 steps per cycle, 3 cycles | 3.141 | +0.391 | +0.0504 | 6.15 / 6.28 | 216 | 47 |
| chordwise 4 | 3.025 | +0.385 | +0.0505 | 5.85 / 6.06 | 144 | 30 |
| chordwise 9 | 3.215 | +0.409 | +0.0486 | 6.50 / 6.58 | 324 | 84 |
| spanwise 9 per wing | 3.287 | +0.407 | +0.0506 | 6.36 / 6.50 | 108 | 33 |
| spanwise 36 per wing | 3.061 | +0.387 | +0.0499 | 6.08 / 6.21 | 432 | 69 |
| 106 steps per cycle | 3.146 | +0.442 | +0.0487 | 6.71 / 6.83 | 216 | 92 |
| 5 cycles | 3.142 | +0.391 | +0.0504 | 6.15 / 6.28 | 216 | 72 |

The cycle mean is settled after one cycle; cycles 2 and 3 differ by less than
0.1 %. Lift moves within ±5 % with the mesh. Thrust moves by 13 % and power
by 9 % when the time step is halved. Treat Ptera's crow thrust as ±15 % and
its power as ±10 %.

### Glide

Each glider is the still, spread wing pair plus the fuselage drag of its
model.yaml, with no tail. Ptera's polars add the same profile drag as our
unsteady model: per station, max(CD0, 2.656/√Re), with CD0 0.03 from the
model files. At these Reynolds numbers that is CD0 0.03 everywhere. The polar
point at each speed is trimmed to lift = weight over a 2° grid of body angle.

![Glide polars](media/ptera_glide_polar.png)

| glider | quantity | quasi-steady | unsteady | Ptera, body gap | Ptera, roots joined (wings' share) | Ptera, roots joined (+ body lift) | measured |
|---|---|---|---|---|---|---|---|
| crow | max L/D | 4.6 at 9 m/s | 9.4 at 7 m/s | 6.8 at 8 m/s | 9.0 at 7 m/s | 9.5 at 7 m/s | - |
| crow | lift slope 0-4° (1/rad) | 2.73 | 2.66 | 2.70 | 3.75 | 4.19 | - |
| crow | CL at 4° body angle | 0.647 | 0.851 | 0.617 | 0.838 | 0.935 | - |
| crow | span efficiency e | - | - | 0.51 | 0.90 | 1.00 | - |
| larger-wing candidate | max L/D | 4.6 at 11 m/s | 10.2 at 8 m/s | 7.5 at 9 m/s | 9.7 at 8 m/s | 10.2 at 8 m/s | - |
| larger-wing candidate | lift slope 0-4° (1/rad) | 2.90 | 4.47 | 3.03 | 3.97 | 4.36 | - |
| larger-wing candidate | CL at 4° body angle | 0.298 | 0.470 | 0.300 | 0.368 | 0.403 | - |
| larger-wing candidate | span efficiency e | - | - | 0.53 | 0.90 | 0.99 | - |
| jackdaw geometry | max L/D | 4.2 at 11 m/s | 9.0 at 8.5 m/s | 7.1 at 9 m/s | 9.7 at 7.5 m/s | 10.5 at 7 m/s | 12.6 at 8.5 m/s |
| jackdaw geometry | lift slope 0-4° (1/rad) | 3.06 | 4.65 | 3.19 | 4.33 | 5.10 | - |
| jackdaw geometry | CL at 4° body angle | 0.214 | 0.325 | 0.223 | 0.303 | 0.356 | - |
| jackdaw geometry | span efficiency e | - | - | 0.46 | 0.86 | 1.01 | - |

The crow's wing sits at +6° to the body, with 3° of camber. At 4° body angle
its strips are therefore near the 12° stall of our models, and their slope
there is lower than Ptera's inviscid one.

The jackdaw's measured value (Rosén & Hedenström 2001) was not used to tune
anything. With the same Ptera lift and induced drag, the profile-drag rule
moves the jackdaw's max L/D (roots joined, wings' share) a lot:

| profile drag rule | max L/D |
|---|---|
| CD0 0.03 | 9.7 |
| CD0 0.015 | 11.6 |
| laminar flat plate (Blasius) | 12.5 at 8.5 m/s |

The crow's max L/D under the same three rules is 9.0, 11.3 and 13.4.

![Spanwise loading at 4 deg, 10 m/s](media/ptera_span_loading.png)

![Lift curves at 10 m/s](media/ptera_lift_curves.png)

### Flapping cruise of the crows

Each case is the wings alone, with no fold stroke unless stated. The body is
fixed at the body angle where our quasi-steady model, with tail and body,
carries the weight in the wind tunnel:

- **published crow:** 9 m/s, −2.14°, 4.63 Hz (the unsteady model would trim
  at −4.39°);
- **larger-wing candidate:** 10 m/s, +7.59°, 4.45 Hz (unsteady: +4.71°).

Reduced frequency k = πfc/V is 0.36 for the crow and 0.31 for the candidate;
Reynolds number is 1.3-1.5 × 10⁵.

In the tables, "Ptera" is the body-gap variant. All its cruise runs had no
spikes, except the crow with its default 30° fold stroke (5 spike steps; that
result is discarded). Two columns are made comparable with our models:

- **Ptera, like for like:** Ptera's inviscid thrust minus the profile drag of
  the flapping wings, at CD0 0.03 (crow −0.30 N, candidate −0.43 N).
- **Ptera power + profile:** Ptera's power plus the flapping part of the
  profile power (crow 0.31 W, candidate 0.53 W; computed from the exported
  motion).

**Published crow** (weight 3.92 N; the tail carries the rest):

| case | lift (N): QS / unsteady / Ptera | thrust (N): QS / unsteady / Ptera like for like | pitching moment (N m, + nose down): QS / unsteady / unsteady + camber moment / Ptera | net power (W): QS / unsteady / Ptera + profile | effective angle (deg): unsteady / Ptera |
|---|---|---|---|---|---|
| trim | 3.55 / 4.85 / 3.14 | +0.02 / +0.26 / +0.09 | −0.106 / −0.109 / +0.044 / +0.050 | 9.40 / 8.19 / 6.46 | −4 to 17 / −2 to 9 |
| frequency × 0.85 | 3.43 / 4.91 / 3.06 | −0.40 / −0.21 / −0.25 | −0.101 / −0.124 / +0.032 / +0.047 | - / 3.31 / 2.54 | 0 to 12 / −1 to 8 |
| frequency × 1.15 | 3.69 / 4.78 / 3.24 | +0.49 / +0.78 / +0.50 | −0.111 / −0.090 / +0.061 / +0.054 | - / 13.98 / 11.57 | −8 to 21 / −3 to 10 |
| twist amplitude 10° | 3.54 / 3.98 / 3.13 | +0.46 / +1.16 / +0.72 | −0.109 / −0.081 / +0.054 / +0.041 | - / 18.04 / 15.63 | −18 to 31 / −5 to 11 |
| twist amplitude 30° | 3.36 / 4.58 / 3.09 | −1.34 / −1.11 / −0.86 | −0.096 / −0.100 / +0.043 / +0.066 | - / −3.04 / −1.97 | −3 to 13 / −3 to 11 |

**Larger-wing candidate** (weight 6.26 N):

| case | lift (N): QS / unsteady / Ptera | thrust (N): QS / unsteady / Ptera like for like | pitching moment (N m, + nose down): QS / unsteady / unsteady + camber moment / Ptera | net power (W): QS / unsteady / Ptera + profile | effective angle (deg): unsteady / Ptera |
|---|---|---|---|---|---|
| trim | 6.27 / 8.31 / 5.68 | −0.03 / +0.54 / +0.14 | −0.080 / −0.117 / +0.293 / +0.294 | 17.60 / 14.78 / 11.44 | −5 to 16 / −1 to 9 |
| frequency × 0.85 | 5.95 / 8.36 / 5.52 | −0.69 / −0.20 / −0.38 | −0.087 / −0.146 / +0.271 / +0.284 | - / 6.55 / 4.62 | 0 to 12 / 0 to 8 |
| frequency × 1.15 | 6.62 / 8.22 / 5.88 | +0.69 / +1.36 / +0.78 | −0.071 / −0.079 / +0.321 / +0.308 | - / 24.51 / 20.29 | −9 to 19 / −3 to 10 |
| twist amplitude 10° | 6.87 / 7.08 / 6.10 | +0.50 / +1.73 / +1.09 | −0.077 / +0.001 / +0.340 / +0.325 | - / 29.50 / 27.51 | −19 to 30 / −5 to 12 |
| twist amplitude 30° | 5.36 / 7.13 / 5.15 | −2.05 / −1.39 / −1.31 | −0.104 / −0.201 / +0.185 / +0.259 | - / −3.69 / −3.68 | 0 to 15 / −2 to 11 |
| trim with the default 30° fold stroke | 6.17 / 8.48 / 5.48 | +0.01 / +0.37 / −0.04 | −0.052 / −0.043 / +0.328 / +0.308 | - / 12.54 / 10.03 | −5 to 17 / −4 to 10 |

Notes on the tables:

- **Net power** is the unclipped mean. The power the engine counts (clipped
  per strip in QS, per wing in the unsteady model) is 10.5 / 10.8 W at the
  crow's trim; Ptera clipped per wing gives 7.7 W. For the candidate these
  are 20.0 / 19.4 W against 14.0 W.
- **Our effective angle** is the geometric angle of the local flow plus the
  camber shift, with the mean momentum inflow.
- **Ptera's effective angle** is the 2-D equivalent CN/2π of each strip,
  with the induced flow included. It is an indicator, not a measured angle.
- **With the body joined:** only the candidate at 1.15 × frequency gave a
  spike-free flapping result. Its lift was 6.64 N against 5.88 N with the
  gap, a 13 % gain; thrust and power changed by less than 10 %.

![Crow cruise histories](media/ptera_cruise_crow.png)

![Candidate cruise histories](media/ptera_cruise_candB.png)

![Frequency sensitivity](media/ptera_cruise_frequency.png)

![Twist sensitivity](media/ptera_cruise_twist.png)

### Diagnosis: where our models differ at crow scale

1. **Pitching moment: camber is missing from both models.** Ptera's moment
   is nose-down (+0.05 N m for the crow, +0.29 N m for the candidate). Both
   our models give nose-up, −0.07 to −0.20 N m (one case 0.00). Both models put the
   attached lift at c/4. Thin-airfoil theory puts the lift added by camber at
   mid-chord: Cm_c/4 = −π δ/2 for a parabolic arc of zero-lift angle −δ. At
   δ = 3° (crow) and 6° (candidate) that is exactly the missing moment.
   The error grows with camber and with q: 0.15 N m for the crow, 0.39 N m
   for the candidate. That is a large share of the tail's authority, so it
   shifts the elevator trim. See the correction below.
2. **Glide lift and induced drag: the unsteady model is right and the
   quasi-steady model is not.** The quasi-steady flat plate (CL_max sin 2α)
   has too low a slope. Its max L/D is half of Ptera's with the same profile
   drag. The unsteady model's lift slope, CL and max L/D fall between Ptera
   roots joined and Ptera roots joined plus body lift for the crow and the
   jackdaw. For the candidate (6° camber) its CL is 17 % above even the
   value with body lift, yet its max L/D is within 5 % of Ptera's for both
   crows. For the jackdaw (Re 6 × 10⁴, partly separated polar) it is 7-14 %
   below. Its momentum inflow
   behaves like e ≈ 1, and Ptera gives e = 0.86-0.90 for the wings' share.
   The body-gap variant shows how much the junction matters: without
   carry-through the root sheds a vortex, e falls to about 0.5 and L/D by a
   quarter. A real bird lies between the two.
3. **Glide shortfall against the jackdaw is a profile-drag question.** With
   Ptera's induced drag, the gap between 9.7-10.5 (CD0 0.03) and the
   measured 12.6 closes once the profile drag falls to the laminar
   flat-plate value. This is a bracket, not a fit: no bird-wing profile drag
   was measured here. It points at CD0 0.03 (the model files' value), not at
   the lift or induced-drag model.
4. **Flapping lift: the unsteady model overestimates the mean.** In
   flapping, the unsteady model's mean lift is 16-60 % above Ptera's
   (46-55 % at the two trim points).
   Ptera's body gap explains about 13 % (the one spike-free roots-joined
   case). The rest is in the upstroke: Ptera's lift falls to about zero at
   phases 30-100°, while ours stays positive. The downstroke peak is also
   about 30° later in Ptera. Both are 3-D wake effects. The strong
   downstroke vortex sheet induces a downwash at the upstroking wing that a
   uniform, slowly updated momentum inflow (mean −0.3 m/s here) cannot hold.
   The tip vortices make the lift lag behind 2-D Wagner. The quasi-steady
   model's mean lift is 4-14 % above Ptera's, by compensation: its slope
   is too low.
5. **Thrust: the unsteady model matches the trends, with an offset.** Like
   for like, the thrust trends agree: thrust grows with frequency and falls
   with twist amplitude, as in both our models. Over ±15 % frequency, Ptera's
   thrust changes by 0.75 N (crow) and 1.17 N (candidate), against 0.99 and
   1.56 N (unsteady) and 0.89 and 1.38 N (QS). The unsteady model differs
   from Ptera by −0.25 to +0.64 N, above it in 9 of the 11 cases. The
   quasi-steady model is below Ptera by up to 0.74 N, and within 0.1 N
   in 5 of the 11 cases.
   Mean thrust at trim is a small difference of large terms: the
   downstroke's +2 N against the upstroke's −1 N.
6. **Power: both models overestimate it.** Net aerodynamic power at trim is
   27-29 % (unsteady) and 46-54 % (QS) above Ptera's plus profile power. The
   power peak is lower and later in Ptera for the reason in item 4.
7. **Attached flow.** Ptera's effective-angle indicator stays within −5° and
   +12° at every point. Our unsteady model's local angle reaches 12-21°
   at mid-downstroke on the outer wing, and 30-31° at 10° twist amplitude. That passes its 12° stall, so the
   model blends in the separated polar there. At k ≈ 0.3 and Re ≈ 1.3 × 10⁵,
   dynamic-stall delay makes attached flow plausible at the trim points. It
   is marginal at 10° twist amplitude (11-12° in Ptera, 30° in ours). The
   difference between the two angle measures is the 3-D induced flow from
   item 4.

### The correction: `AeroOptions(camber_moment=True)`

An option of the unsteady model (literature polar) in `ornizoo/unsteady.py`.
It is off by default, and the default model stays `quasi_steady`. Camber's
attached lift increment, 2π sin δ cos α (times the attached weight W_t and
the valve factor), is applied at mid-chord instead of the feather axis (c/4).
That adds the moment −(π/2) sin δ cos α q c² dr per strip. It has no free
parameter. The crow cases (training set) were only used to find the missing
term. The candidate's cases (test set) were not looked at until the term was
in.

| mean absolute error of the cycle-mean pitching moment against Ptera (N m) | QS | unsteady | unsteady + camber moment |
|---|---|---|---|
| crow, 5 cases (training) | 0.156 | 0.153 | 0.013 |
| larger-wing candidate, 6 cases (test) | 0.375 | 0.394 | 0.023 (largest 0.074, at twist amplitude 30°) |

Forces are unchanged. Power drops slightly (−0.1 to −0.5 W), because the
feathering motion now works against this moment.

`tools/validate_aero.py` was re-run with this option as an extra column.
None of the held-out numbers moved: jackdaw and swift glide L/D, revolving
and robotic wing, hover support and power. None of them depends on the
pitching moment.

No correction is proposed for the flapping-lift excess (item 4). A
lift-deficiency factor fitted to the crow would be a fit to Ptera, not
physics. A wake-resolving inflow (a Peters-type finite-state model, or the
UVLM itself) is the clean fix. It is left for later.

### How far the crow's predicted cruise can be trusted

These are the limits for the published crow and the larger-wing candidate in
cruise and glide, with attached flow and the fold stroke off. The scored
simulations use the quasi-steady model.

- **Glide.** The quasi-steady model underestimates L/D by a factor of about
  2 (4.6 against 9.0-9.5). The unsteady model is within 5 % of Ptera plus
  the same profile drag, for both crows. Absolute L/D is set by the profile drag: 9 at
  CD0 0.03 to 13 at laminar skin friction. Trust the trends, and treat
  absolute values as ±25 %.
- **Cruise thrust.** The sign at trim and the trends with frequency and
  twist are right in both models. The level is uncertain by about ±0.6 N,
  a sixth of the crow's weight. The unsteady model is mostly optimistic
  (−0.25 to +0.64 N against Ptera), the quasi-steady model pessimistic (up
  to −0.74 N), and Ptera's own time-step uncertainty is ±15 %. A trim that needs
  less than about 0.3 N of net thrust margin is not resolved.
- **Cruise power.** Both models are pessimistic. The unsteady net power is
  about 28 % above Ptera plus profile power, and the quasi-steady net power
  about 50 % above. The counted (clipped) power the engine uses is a further
  10-30 % higher. Ptera has no separation, so if the outer wing stalls at
  mid-downstroke, true power lies between Ptera's and ours.
- **Pitching moment and trim.** The default quasi-steady model and the
  default unsteady model get the sign of the wings' moment wrong. The error
  is 0.15 N m (crow) and 0.4 N m (candidate) nose-up, so the elevator trims
  in the simulator are biased. `camber_moment=True` closes this to 0.01-0.07
  N m in the unsteady model. The quasi-steady model has no equivalent.
- **Not checked:**
  - folding (with the default 30° fold stroke, Ptera's solution spiked for
    the crow but not for the candidate; the cause was not found);
  - separated flow;
  - the free wake (only the prescribed wake was used);
  - any measurement of crow cruise forces or power, since none was opened.

Runs: 11 sanity cases took 255 s. The glide, cruise and convergence runs
took 1,248 s for the first pass and 763 s for the roots-joined pass. That was
on one desktop PC, with Ptera's Numba kernels compiled once per subprocess
(about 10-15 s each). A crow flapping case (216 panels, 159 steps) takes
46-94 s. Our models take 0.6-1.9 s for the same case.

## Upstroke wing folding (study, larger-wing crow)

Question: can the crow gain from folding the hand on the upstroke, as
crows and ravens do, and with which wrist and wing layout? This section
documents the capabilities added for it (all off by default: the published
models, scores and the default `quasi_steady` model are unchanged) and the
study. The study scripts are not part of the repository; every number below
is from the models named, at the conditions named.

### Wrist geometry (new optional wing keys)

| key | range | meaning |
|---|---|---|
| `fold_axis_tilt_deg` | 0-90 | direction the hand folds to: 0 = back in the wing plane (the original fold), 90 = down below the wing about the chord line |
| `hand_sweep_deg` | 0-45 | hand swept back in the wing plane when spread |
| `fold_overlap` | 0-1 | fraction of the area loss of the original fold: exposed area `1 - overlap (1 - cos psi)`; 1 = original (feathers slide over the arm), 0 = the hand keeps its area (it hangs below the wing) |
| `fold_profile` | cosine, plateau, table | fold shape through the beat: the original `(1 + cos)/2`, a plateau (folded over `fold_duty` of the beat, edge sharpness `fold_sharpness`), or `fold_table` (fractions 0-1 at equal phase steps, 4-720 values) |
| `fold_phase_deg` | ±180 | shift of the profile (0: centred on mid-upstroke) |

Axis convention (`WingKinematics.fold_hand`): the hand is first swept by
`hand_sweep` about the wrist normal `n_w`, then its span direction `s1`
turns towards `d1 = -(cos(tilt) c1 + sin(tilt) n_w)` about `k = s1 × d1`,
by the fold angle psi (psi > 0 folds; `c1` is the hand's chord direction,
leading edge forward). The hand strips' positions, chords and normals follow
exactly, so the aerodynamics see the folding motion and the power pays for
it; the momentum model uses the folded reach and the exposed area. With all
keys at their defaults the original code path runs (bit-identical); forcing
the general path with tilt = sweep = 0 reproduces it to 1e-16 (tests in
`tests/test_wrist.py`). `fold_max_deg` keeps its limit of 75°; the study
lifts it to 90-95° in memory only.

Wing inertia that changes with the fold: `AeroOptions(wing_mass="custom",
strip_mass_kg=..., mass_chord_frac=...)` gives the unsteady model the real
mass of every strip and its chordwise position (from the hardware mass
model), so the inertial loads and inertial power of a folding hand are the
real ones.

### Passive one-way wrist (`ornizoo.wrist`, offline study tool)

`PassiveWrist` integrates the fold angle of a free hand on its hinge while
the arm moves as prescribed (sinusoid, or the hardware's crank-rocker
waveform and crank-speed ripple from `hardware/crow/calc/structural.py`):
hinge spring (stiffness, preload), viscous damping, an optional detent at
the open stop, an optional light pull cable, stiff spring-damper contacts at
both stops; quasi-steady attached / separated air loads on the hand strips
from their full velocity (fold rate included), the air's added mass, the
hand's own mass and gravity. Equation and terms are in the module
docstring; tests check the free-oscillation period `2 pi sqrt(I/k)`, gravity
seating and the static drive moment. `prescribed()` gives the moment and
power a drive needs to impose a fold history (used for the driven folds
below).

Result for the larger-wing crow at 779 g, wrist at 45 %, axis tilt 75°
(the hand drops below and behind the arm; an in-plane passive fold can not
lock on the downstroke, because the air load does not push an in-plane
hand onto a stop), spring 0.15 N m/rad, damping 0.03 N m s/rad:

![Passive wrist](media/fold_passive_wrist.png)

- The fold is driven by the arm's motion, not by the air: the arm's
  deceleration at the bottom of the stroke throws the hand into the fold
  (+0.85 N m inertial moment), the air helps on the upstroke (+0.3 N m), and
  the deceleration at the top throws it open again. It folds from phase
  ~220° (late downstroke), peaks near mid-upstroke and slams onto the open
  stop at phase 110-135°.
- The fold grows with flap rate: 13° at 3.5 Hz, 27° at 4.2, 38° at 4.6, 44°
  at 4.9, 54° at 5.6 Hz (10 m/s). Slower flight folds more (56° at 5 m/s,
  19° at 14 m/s, 4.6 Hz). The crank-rocker waveform changes it little (41°
  vs 38°).
- It is seated before mid-downstroke (phase 150-210°) only at 4.6 Hz and
  below, and at 10 m/s and above. At 4.9-5.6 Hz and at 5-7 m/s, i.e.
  exactly where the full thrust is needed, the hand is still bouncing on the
  stop at mid-downstroke.
- Stop impact: 7-29 rad/s closing speed, peak stop moment 2.5 N m (3.5 Hz),
  4.7 N m (4.6 Hz), 7.9 N m (5.6 Hz) with a 200 N m/rad bumper; a soft
  50 N m/rad bumper lowers 4.7 to 4.5 N m only (the hand's 0.5 g m² about
  the axis stops in a few degrees either way). The design's wrist sees
  2.8 N m in its gust case: a passive wrist needs a wrist sized for about
  three times today's moment.
- Sensitivities at 4.6 Hz, 10 m/s: stiffer spring (0.4) 34° / softer (0.05)
  40° and no longer seated; more damping (0.06) 26° and 3.9 N m; less
  (0.015) 53° and not seated; a 0.3 N m detent 27°; a light pull cable
  (0.2-0.4 N m) folds more (49-61°) but then the hand is not back by
  mid-downstroke; air loads ×0.5 (to mimic Ptera's weaker upstroke loads)
  53°, not seated. No setting gives a large fold at the fast beat and a
  seated hand at mid-downstroke.

### Feathers past the bones

Layouts where the spar ends at 70 % or 60 % of the semi-span and the outer
blades' quills, lengthened and socketed at the spar end, carry the outer
span (mass deltas from the hardware's own mass model, `structural.wing_lumps`
and the mass budget; sockets 0.4 g each and a bonded splice 2.5 g are
estimates). Quill sizing: the smallest carbon rod whose tip deflects at most
10 % of its free length under the gust-case strip load, with its first
bending mode at least 3 × 5.6 Hz:

| spar end | quill | free lengths | tip deflection | first bending mode | mass per wing |
|---|---|---|---|---|---|
| 70 % | 2.5 mm | 43 / 111 / 180 mm | 0.0 / 3.0 / 13.8 mm | 1495 / 213 / 88 Hz | −3.6 g |
| 60 % | 3.0 mm | 92 / 161 / 230 mm | 0.7 / 4.4 / 13.9 mm | 362 / 129 / 66 Hz | −3.9 g |

No quill mode comes near the beat or its low harmonics. The gain is
inertia, not mass: the rigid wing's inertia about the flap hinge falls from
3.49 to 2.73 g m² (−22 %; −35 % against today's 4.22 g m²), because the
outer hand spar and the tip LE panel sit where inertia costs most. The
aerodynamic effect of flexible tips (bending and twisting under load) is
not modelled: the strips stay rigid.

### Layout comparison

779 g baseline (today's crow with the larger wing: semi-span 0.50 m, taper
0.8, camber 6°), 35° stroke, twist 20°, feather bias −10°, tail fan 0.6.
Each point is trimmed in the wind tunnel (body angle and elevator for lift =
weight and zero pitching moment; flight path level); excess thrust is the
force along the path at 5.6 Hz; level flight is the rate where it is zero
(interpolated between 3.5, 4.2, 4.9, 5.6 Hz). Main model: unsteady with
`camber_moment` and the layout's real strip masses ("U"); quasi-steady
alongside ("QS"). Driven large folds use the plateau profile (folded over
half the beat). Passive cases use the fold history the passive wrist gives
at that speed and rate (tilt 75°, overlap 0).

![Layouts](media/fold_layouts.png)

| layout (spar to tip) | all-up g | level 10 m/s U: Hz / W | QS: Hz / W | excess thrust 5.6 Hz U: 10 / 13 m/s (N) | QS: 10 / 13 m/s | slowest trim U (5.6 Hz) |
|---|---|---|---|---|---|---|
| rigid (no wrist) | 746 | 4.29 / 18.2 | 4.82 / 27.2 | +1.52 / +0.22 | +0.99 / +0.03 | 8 m/s |
| driven 30°, wrist 45 % (today) | 779 | 4.51 / 20.9 | 4.91 / 28.5 | +1.11 / −0.11 | +0.82 / −0.01 | above 8 |
| driven 60° in-plane, 45 % | 785 | 3.87 / 25.3 | 4.94 / 28.0 | +1.12 / +0.44 | +0.62 / +0.02 | above 8 |
| driven 90° in-plane, 45 % | 785 | 3.64 / 31.6 | 4.98 / 29.2 | +1.16 / +0.78 | +0.53 / +0.03 | above 8 |
| driven 60° in-plane, 35 % | 795 | 3.78 / 31.8 | 4.96 / 28.8 | +1.06 / +0.48 | +0.59 / +0.05 | above 8 |
| driven 90° in-plane, 35 % | 795 | below 3.5 | 4.98 / 31.0 | +1.13 / +0.90 | +0.50 / +0.12 | above 8 |
| driven 90° dropped (tilt 60), 45 % | 785 | 4.72 / 86.9 | no trim | +0.16 / −0.25 | −2.26 / −4.62 | above 8 |
| passive, 45 % | 775 | 4.23 / 19.1 | 5.23 / 36.1 | +1.23 / +0.04 | +0.34 / −0.51 | 8 m/s |
| passive, 35 % | 785 | 4.18 / 19.5 | no level | +1.12 / +0.14 | −0.15 / −0.94 | 8 m/s |

With the spar ending at 70 % (feathers carrying the outer 30 %) every
layout is 7 g lighter; the level-flight power (U) falls by 0.4 W (rigid),
0.8 W (driven 30°), 3.8-6.4 W (driven 60-90°: their inertial power is
large), 0.3 W (passive). At 6.5 m/s no layout trims with the unsteady model
(body angle at the 25° search limit, elevator at 30°): that model's slowest
trimmed point is 8 m/s for the rigid and passive wings, above 8 m/s for the
driven folds; in the quasi-steady model the rigid, driven 30°, driven 60°
and passive 45 % wings trim at 6.5 m/s with +0.89, +0.56, +0.23, +0.18 N to
spare. Spreading the hand fully at the slow end (fold stroke 0) raises the
untrimmed excess thrust at 6.5 m/s from +0.78 to +1.21 N (U); opening the
tail fan from 0.6 to 1.0 changes nothing measurable (−0.02 N).

Mechanism loads (hardware load model: real crank-rocker waveform, motor,
22 A ESC limit; the layout's fold history, wrist radius, inertia and weight
patched in; gust/pull-up case at 2.5 g, 5.6 Hz):

| layout | wing inertia spread / folded 90° (g m²) | conrod force (N) | flap-hinge moment from the rod (N m) | spar moment at the wrist (N m) | wrist drive or stop moment (N m) |
|---|---|---|---|---|---|
| rigid | 3.49 | 492 | 8.8 | 2.6 | - |
| driven 30°, 45 % (today) | 4.22 / 2.67 | 574 | 10.3 | 2.8 | 0.23-0.36 (cable 8-12 N) |
| driven 60°, 45 % | 4.31 / 2.75 | 500 | 8.9 | 2.5 | 3.5-5.1 |
| driven 90°, 45 % | 4.31 / 2.75 | 382 | 6.9 | 2.0 | 5.2-7.7 (cable 170-250 N) |
| driven 90°, 35 % | 4.26 / 2.25 | 295 | 5.3 | 2.6 | 8.7-13.0 |
| passive, 45 % | 4.22 / 2.67 | 562 | 10.0 | 2.7 | stop 4.7-7.9 |
| passive, 35 % | 4.19 / 2.18 | 463 | 8.3 | 3.8 | stop 6.9 (4.6 Hz) |
| rigid, spar to 70 % | 2.73 | 416 | 7.4 | 1.9 | - |
| driven 30°, spar to 70 % | 3.47 / 2.39 | 493 | 8.8 | 2.0 | as above |

(Drive moments from `PassiveWrist.prescribed` at 10 m/s, 4.6-5.6 Hz; they
are mostly inertial: driving a 90° fold back and forth twice per beat needs
11-43 W of positive work per wing at the wrist, returned only if stored in a
spring. The load model's aero loads use its own `c cos(psi)` hand model.)

### Ptera on folding wings

**Diagnosis of the crow's 30° fold spikes.** The bridge models the wing as
one lattice (arm and hand are cross sections of one Ptera wing). The
in-plane fold turns the hand about the wrist's quarter-chord point, so the
hand's trailing edge swings inboard by about `0.75 c sin(psi)` (8 cm at 30°)
while the first hand panel strip is only 4.8 cm wide: through 25 of the 53
time steps the trailing edge of that strip runs backwards and the panel
folds over itself (a self-intersecting vortex ring, `wrist_panel_overlap`
in the bridge reports it). The result then depends on the time step: mean
lift −1.51 / +2.32 / +2.66 N at 53 / 106 / 212 steps per beat (unfolded:
3.14 / 3.15 N, converged), with spikes at mid-upstroke where the panel is
most inverted. Splitting arm and hand into two Ptera wings (new
`split_wrist` option of the export, `geometry.surfaces` in the runner)
removes the folded panel but not the problem: when the folded hand lies
over the arm, the arm's shed wake runs through the hand's bound rings,
which is singular (forces of 10³-10⁸ N; worse with smaller steps). This is
a limit of the method with a geometry Ptera accepts without a warning, not
an arithmetic bug; a minimal reproduction script was kept with the study's
scratch files. A **dropped** fold (axis tilted 60-90°) has neither problem
and converges: crow, 30° dropped fold, lift 2.98 / 3.03 N, thrust 0.33 /
0.40 N at 53 / 106 steps, no spikes. A 90° dropped fold through half the
beat (the hand swinging through its own wake) blew up.

![Ptera fold diagnosis](media/fold_ptera.png)

**Folded runs that hold.** Crow at its trim point (9 m/s, −2.14°), wings
alone:

| case | lift (N): Ptera / U / QS | thrust (N): Ptera / U / QS | counted power (W): Ptera / U / QS |
|---|---|---|---|
| no fold | 3.14 / 4.85 / 3.55 | 0.39 / 0.26 / 0.02 | 7.65 / 10.8 / 10.5 |
| dropped 30° (tilt 60) | 2.98 / 4.69 / 3.67 | 0.33 / 0.17 / −0.10 | 8.54 / 12.3 / 11.1 |
| dropped 60°, plateau | 3.15 / 4.85 / 3.74 | −0.15 / −0.37 / −0.76 | 5.24 / 8.2 / 5.9 |
| dropped 60°, tilt 90 | 2.50 / 3.97 / 3.03 | 0.12 / −0.16 / −0.50 | 5.83 / 8.2 / 6.0 |

Larger-wing crow, 779 g, 10 m/s, body 8°, 4.6 Hz (Ptera at 59 / 118 steps):

| case | lift (N): Ptera 59 / 118 steps ; U | thrust (N): Ptera 59 / 118 ; U | counted power (W): Ptera 59 / 118 ; U |
|---|---|---|---|
| spread (no fold) | 5.97 / 5.99 ; 8.55 | 0.68 / 0.75 ; 0.68 | 15.7 / 16.1 ; 21.2 |
| passive wrist (its fold history, 38° peak) | 5.73 / 5.82 ; 8.16 | 0.66 / 0.75 ; 0.66 | 17.7 / 18.4 ; 24.7 |

(Ptera thrust is inviscid: subtract about 0.43 N profile drag for a
like-for-like value.) Both models give the same answer for the passive
wrist: −3 to −5 % lift, the same thrust, +13 to +16 % power. Where the two
disagree in absolute terms (our model's lift is 40-55 % higher, as found in
"Flapping cruise of the crows"), the changes caused by the fold agree
within a few percent. The expectation that our model understates the fold's
benefit (because it overpredicts the upstroke's lift) is not borne out at
this scale: in Ptera the fold costs as much.

### Side studies

- **Held fold in a glide** (elevator 0, pitch not trimmed, U): at 9 m/s the
  fold changes nothing (L/D 9.3 → 9.4 at 30°; 45° can no longer carry the
  weight); at 11 / 13 / 15 m/s a 45° fold raises L/D from 8.0 / 6.5 / 5.2 to
  9.0 / 7.8 / 6.5 (sink 1.37 → 1.23, 2.00 → 1.66, 2.90 → 2.30 m/s). QS gives
  smaller gains (L/D 4.4 → 4.7 at 13 m/s). At 7 m/s even the spread wing
  can not carry the weight without flapping. A held partial fold is a
  cheap high-speed glide setting for a wing that has a wrist; it does not
  justify one.
- **Roll by asymmetric fold** (driven-30° wing, flapping 4.9 Hz): a 20°
  fold difference gives 0.13 / 0.31 / 0.54 N m of roll at 6.5 / 10 / 13 m/s
  with yaw of the same order (0.04-0.10 N m); 20° of differential incidence
  (`feather_bias_diff`) gives 0.97 / 1.93 / 3.67 N m. The fold is 6-7 times
  less effective, weakest at the slow end, and couples yaw.
- **Fully spread wing + tail at the slow end:** see the comparison (fold
  stroke 0: +0.43 N at 6.5 m/s; tail fan 1.0 vs 0.6: no change). The slow
  limit in the unsteady model is set by pitch trim (elevator at its 30° limit
  with the camber moment) and the body angle, not by thrust.
- **Slotted tip (separated tip feathers):** not run. Ptera can take several
  surfaces now (`geometry.surfaces`), but closely spaced tip surfaces put
  each one's wake through the next (the same singular case as the split
  wrist above), so no trustworthy result was obtained in the time bounded
  for it.

### Verdict and recommendation

At this scale and with these mechanisms, upstroke folding does not pay:
the rigid wing is the lightest (−33 g), needs the least power in level
flight (18.2 W at 10 m/s, U; 27.2 W QS, both the best), has the most excess
thrust at 10 m/s and the lowest mechanism loads of the full-span spars; the
only regime where a large in-plane fold gives more thrust (13 m/s, U) is not
confirmed by the quasi-steady model, costs 15-30 W more power and needs a
wrist drive of 3.5-13 N m. The passive one-way wrist folds in step with the
beat, by inertia, but the fold depends on the flap rate and is still
bouncing at mid-downstroke exactly at the high rates and low speeds where
the thrust is needed; it brings 5-8 N m stop impacts; Ptera and our model
agree that its fold costs power at cruise.

Recommended layout: **rigid wing, no wrist; spar (10×8 arm tube carried
through to 0.35 m, splice to the 6×4 tube) ending at 70 % of the semi-span;
the three outer blades' quills lengthened to 2.5 mm carbon rods socketed at
the spar end; stroke 35°, twist 20°, feather bias −10° unchanged.** All-up
738.5 g; at 10 m/s level flight at 4.29 Hz (U) / 4.82 Hz (QS), 17.8 / 26.9 W;
excess thrust at 5.6 Hz +1.53 N (U) / +1.01 N (QS) at 10 m/s, +0.23 / +0.04
at 13 m/s; gust conrod force 416 N (−28 % vs 574 N), drive moment 7.4 N m
(−28 %), spar moment at the old wrist station 1.9 N m.

## Slow flight, hover and landing (study, 750 g crow)

Question: does a folding wing help the 750 g hardware crow at slow speed or
at zero speed, and in which form? The forms are a driven hinge with a
dropped or in-plane axis, a passive one-way wrist, and one-way outer
feathers ("slats"). This section documents what was added to make slow
flight computable, and the study itself.

Scope:

- **Models unchanged.** Every new capability is off by default: the
  published models, the scores and the default `quasi_steady` model do not
  change.
- **Where the scripts are.** The study scripts are not in the repository.
- **Hardware inputs.** They were read from `hardware/crow/` (the
  crank-rocker, drivetrain and structural models, and the mass model) as a
  snapshot taken on 2026-12-10.
- **What the numbers mean.** Every number is from the model named, at the
  conditions named. The results are model predictions, not measurements.

### Why "no trim below 8 m/s" and what changed

The earlier upstroke-folding study found no level-flight trim below
8 m/s. It had two causes.

1. **A search limit.** The trim solver capped the body angle at 25° and
   required lift perpendicular to the path. With that cap, the excess
   thrust of the slow points could not be turned into vertical force. At
   every failing point the body angle sat on the cap: lift was 4.5-7 N
   against a weight of 7.2-7.7 N, with +0.5 to +1.7 N of unused thrust.
2. **A physical limit.** The elevator was at its +30° stop with a
   nose-down moment left over (0.01-0.2 N m). At high body angles the tail
   sits in the free stream at a large angle of attack, and its moment grows
   with body angle and speed.

New tools (`ornizoo/slowflight.py`, tests in `tests/test_slowflight.py`):

- **`flight_point(spec, command, V, gamma_deg, pitch_deg)`.** The wind
  tunnel in world axes. Airspeed `V` is along a path at `gamma` (negative
  means descending), with the body pitched by any amount. It returns the
  horizontal and vertical force, the pitching moment and the power.
  - Hover is `V = 0`.
  - A steady descent at forward speed `u` and sink rate `w` is
    `V = hypot(u, w)`, `gamma = -atan2(w, u)`.
- **`trim(...)`.** A damped Broyden solve of fx = 0, fz = W and (unless
  `pitch_free`) ty = 0. Its unknowns are chosen from pitch, elevator, flap
  rate, feather bias, feather amplitude and tail fan. It reports which
  unknowns ended on a bound, and `ok` only when the residuals are within
  tolerance *and* nothing is on a bound. A missing trim is therefore never
  mistaken for a search limit.
- **`minimize_box`.** A deterministic bounded Nelder-Mead with a fixed
  evaluation budget, used as the study's optimiser.
- **`wind_tunnel(governor=False)`.** Measures above the 100 W/kg power
  governor; the study applies its own drivetrain limits instead.
- **`wind_tunnel(tail_downwash=k)`.** The tail sees `k` times the wings'
  induced velocity, a sensitivity for the missing wing-on-tail downwash
  (default 0). The tail stays outside the momentum disc.
  `tail_downwash="momentum"` computes `k` each step from the
  actuator-disc wake instead (see
  [Pitch-trimmed slow flight](#pitch-trimmed-slow-flight)).
- **Wing key `shoulder_sweep_deg`.** The whole wing turned about body z
  through its shoulder hinge, positive tips forward, ±30° (default 0).
  For a wing that flaps about a fore-aft axis this is also the fore-aft
  stroke bias.
- **Wing key `valve_from`.** Feather valves only outboard of a span
  fraction (see [Wing mechanisms](#wing-mechanisms)).
- **Wing key `feather_phase_deg`.** Advanced or delayed feather flip (see
  [Wing kinematics](#wing-kinematics)).

### Set-up

**Layouts.** All layouts end the spar at 70 % of the semi-span, with
feathers carrying the tip, and use per-strip wing masses from the hardware
mass model.

| layout | all-up mass | details |
|---|---|---|
| rigid (current hardware) | 749.7 g | — |
| rigid + one-way outer slats | about 752.7 g (estimate) | `surface: feathered`, `permeability 0.8`, `valve_from 0.6`: the three outer strips |
| driven fold, dropped axis | 782.7 g (30°), 788.7 g (60/90°); +10 g with the wrist at 35 % | axis tilt 75°, hand keeps its area; amplitude 30/60/90°; wrist at 45 % or 35 % |
| driven fold, in-plane axis | as the dropped fold | original sweep-back fold, area lost |
| passive one-way wrist | 778.7 g (45 %), 788.7 g (35 %) | hinge of the earlier study: tilt 75°, k 0.15 N m/rad, c 0.03 N m s/rad, stop 95° |

**The hard all-up cap is 755 g. Every hinge layout is 24-44 g over it**,
unless mass is removed elsewhere.

**Conditions.**

- Level flight at 0, 2, 4, 6 and 8 m/s.
- Steady descents at u = 0/2/4 m/s and w = 1.5/3 m/s.
- A landing flare at u = 6, w = 1 m/s.
- Take-off from rest (the 0 m/s point).

**Optimisation.**

- Variables: body angle 0-90°, flap rate, twist amplitude 0-40°, feather
  bias ±20° and flip phase ±45°. Driven folds add fold amplitude, phase
  and duty; trimmed runs add elevator ±30° and tail fan 0.6-1.4.
- Stroke: the fixed 35° crank-rocker stroke.
- Method: 11 Halton seeds plus Nelder-Mead.
  - 110 evaluations from cold.
  - 60-80 warm-started from neighbouring speeds.
- Model: unsteady, `camber_moment=True`, real strip masses.
- Quasi-steady check: repeated at the flap cap without the power limit.

**Two bases.**

- *Same flap cap:* 5.6 Hz (the firmware cap) and at most 87 W aerodynamic.
  That is what `drivetrain_td` delivers at 5.6 Hz with the ESC at its 22 A
  limit (aero/battery 0.60-0.64).
- *Same mechanism load:* flap rate up to 7.5 Hz (full throttle under load),
  power at most 15.5 W per Hz, and a peak conrod force no higher than the
  hardware's gust design case (443.7 N, `structural.py` at n = 2.5). The
  conrod force is computed during the optimisation (next paragraph).

**Mechanism loads.**

- Flap-hinge drive moment of one wing over the beat:
  - the hardware crank-rocker stroke and crank-speed ripple (tabulated
    every 0.25 Hz from `structural.beat_history`);
  - the layout's strip masses, with the fold moving them;
  - quasi-steady attached/separated strip air loads in the flight point's
    air (free stream plus induced), plus 2-D added mass;
  - gravity and the flap spring.
- Conrod force = moment / lever. Crank torque = 2 × moment × dφ/dθ /
  efficiency.
- Wrist drive moment: from `PassiveWrist.prescribed`.
- Check against the hardware calculation at 5.6 Hz, 10 m/s: 260.5 N against
  259.5 N, and 180 N against 187 N at 4.62 Hz.

### Results (pitch moment left free unless stated)

![Maximum vertical force against airspeed, both bases](media/slowflight_vertical_force.png)

**Maximum vertical force / weight**, with fx = 0 and the pitch moment
unbalanced. The force balance holds but the pitch moment is not trimmed; it
is reported separately below.

| layout | basis | 0 m/s | 2 | 4 | 6 | 8 | slowest level speed |
|---|---|---|---|---|---|---|---|
| rigid | cap | 0.40 | 0.37 | 0.75 | 1.09 | 1.46 | 5.5 m/s |
| rigid | load | 0.72 | 0.55 | 1.09 | 1.32 | 1.74 | 3.7 m/s |
| slats | cap | 0.14 | 0.46 | 0.75 | 1.07 | 1.45 | 5.5 |
| slats | load | 0.25 | 0.73 | 1.03 | 1.48 | 1.81 | 3.8 |
| dropped 30°, wrist 45 % | cap | 0.56 | 0.34 | 0.73 | 1.09 | 1.47 | 5.5 |
| dropped 30°, wrist 45 % | load | 0.66 | 0.44 | 0.87 | 1.14 | 1.55 | 5.0 |
| dropped 60°, wrist 45 % | cap | 0.57 | 0.41 | 0.79 | 1.16 | 1.48 | 5.1 |
| dropped 60°, wrist 45 % | load | 0.59 | 0.45 | 0.81 | 1.16 | 1.52 | 5.1 |
| dropped 90°, wrist 45 % | cap | 0.48 | 0.24 | 0.83 | 1.15 | 1.28 | 5.1 |
| dropped 90°, wrist 45 % | load | 0.58 | 0.36 | 0.56 | 0.97 | 1.42 | 6.1 |
| dropped 30°, wrist 35 % | cap | 0.59 | 0.42 | 0.81 | 1.13 | 1.47 | 5.2 |
| dropped 30°, wrist 35 % | load | 0.60 | 0.43 | 0.84 | 1.02 | 1.43 | 5.8 |
| in-plane 60°, wrist 45 % | cap | 0.37 | 0.47 | 0.70 | 0.92 | 1.36 | 6.4 |
| in-plane 60°, wrist 45 % | load | 0.68 | 0.66 | 0.74 | 0.96 | 1.60 | 6.1 |
| in-plane 90°, wrist 45 % | cap | 0.38 | 0.48 | 0.74 | 1.03 | 1.37 | 5.8 |
| passive wrist 45 % | cap | 0.15 | 0.42 | 0.70 | 1.02 | 1.43 | 5.9 |
| passive wrist 35 % | cap | 0.12 | 0.38 | 0.61 | 0.98 | 1.41 | 6.1 |

The other layouts (in-plane 30°, dropped 60/90° at 35 %, in-plane at 35 %)
fall between these values. The full table is in the study output.

#### What it costs: power and loads at the cap-basis optima

**Power.** The dropped folds use the whole 87 W, about 140 W from the
battery, at 0-6 m/s. The rigid wing uses 30-46 W (49-76 W battery).

**Conrod force.**

| layout | peak conrod force |
|---|---|
| rigid | 197-221 N |
| dropped 30° | 230-541 N |
| dropped 60° | 300-515 N |
| dropped 90° | up to 776 N |

**Crank torque.** Peak crank torque is 7-16 N m with a dropped fold,
against 1.6-3.7 N m for the rigid wing; the ESC limit is 3.53 N m.

**Wrist drive.** The wrist drive needs 2-7 N m and 2-27 W.

#### On the load basis

On the load basis the rigid wing is run up to 7.5 Hz. It reaches the
conrod design load at about 7.5 Hz, about 107 W aerodynamic and 176 W
battery at hover.

**The rigid wing beats every fold at every speed.** The folds reach the
power limit or the conrod limit at 5.5-6.4 Hz.

Rigid at 7.5 Hz runs at the *limit* load of the gust case. That is
acceptable for seconds (take-off, landing), not as a fatigue load.

#### Pitch trim (the tail is the binding limit)

**Full trim** (fx = 0, fz = W, ty = 0) with `trim()` used these settings:

- unknowns: pitch, elevator and flap rate;
- tail fan: 1.4;
- the remaining kinematics: from each layout's optimum.

**Findings without downwash on the tail** (the base model):

| layout | trimmed at 7-8 m/s | at 5-6 m/s |
|---|---|---|
| rigid | yes | elevator on its +30° stop, nose-down 0.13-0.39 N m left, or vertical force short by 0.2-1.5 N |
| slats | yes | as rigid |
| dropped 60° | yes | as rigid; nearly trims at 6 m/s |
| dropped 90° | yes | as rigid; nearly trims at 6 m/s (residual 0.02 N m) |
| in-plane 60° | yes | as rigid |

The optimiser found no pitch-trimmed point at 2-6 m/s for any layout. The
smallest |ty| found was 0.04-0.45 N m nose-down.

**Centre of gravity.** Balancing the untrimmed optima with the CG instead
would need it 25-95 mm further aft. The battery can move it only 2.3 mm,
and only forward.

**Tail-downwash sensitivity.** With `tail_downwash` k = 1-2:

- the dropped 60° fold trims at 6 m/s;
- the rigid wing still does not (0.5-0.8 N short at 6 m/s, still
  elevator-limited).

**Trimmed slowest level flight:** about 6.5-7 m/s rigid and about 6-6.5 m/s
with a dropped 60-90° fold. The fold therefore gains about 0.5 m/s of
trimmed slow flight, at 77-81 W against 46-47 W.

> **Correction.** These figures came from `trim()` on top of each layout's
> untrimmed optimum. Re-optimising every kinematic parameter with trim
> imposed finds trimmed points at 2-6 m/s for every layout. With today's
> tail the trimmed slowest level speed is 6.9 m/s rigid (cap basis) and
> 6.35 m/s (load basis), and 5.7-5.8 m/s for the dropped 60-90° folds. With
> adequate pitch authority it falls to 5.7 / 4.1 m/s rigid. See
> [Pitch-trimmed slow flight](#pitch-trimmed-slow-flight).

For comparison, pigeons at 4.5 m/s hold the tail at 48° angle of attack
and carry 8 % of their weight on it (Usherwood et al. 2005, abstract).

#### Descent, flare, minimum power (cap basis, pitch moment free)

**Steady descent at 4 m/s forward.**

| sink rate | layouts | vertical force / weight |
|---|---|---|
| 3 m/s | all | 1.15-1.18 |
| 1.5 m/s | rigid | 0.92 |
| 1.5 m/s | slats | 0.95 |
| 1.5 m/s | dropped 60/90° | 0.96-0.98 |

So the minimum sink at 4 m/s is about 2 m/s for every layout; the fold does
not change it materially.

**Vertical descent at 1.5-3 m/s sink:** no layout reaches the weight
(0.24-0.62).

**Flare at u = 6, w = 1 m/s** (vertical force ≥ weight):

| layout | largest deceleration along the path | body angle |
|---|---|---|
| rigid | 1.16 g | 75° |
| slats | 1.17 g | — |
| dropped folds | 0.92-1.07 g | — |

The flare leaves a 0.6-0.9 N m nose-down moment.

**Minimum power in level flight.**

| speed | rigid | slats | folds |
|---|---|---|---|
| 8 m/s | 12.2 W | 14.9 W | 19.5-20.8 W |
| 6 m/s | 30.9 W | 33.7 W | dropped 90°: 44.8 W |

#### Hover and take-off

At 0 m/s the best vertical force is:

| case | vertical force / weight |
|---|---|
| rigid, flap cap | 0.40 |
| rigid at 7.5 Hz, load basis | 0.72 |
| best dropped fold, flap cap | 0.59 |
| best dropped fold, load basis | 0.66 |

The quasi-steady model, without any power limit, gives:

| case | vertical force / weight | power |
|---|---|---|
| rigid | 0.50 | — |
| dropped folds | 0.67-1.24 | 57-281 W |

**No layout takes off from rest or hovers in the base model.** The
acceleration from rest is negative.

### Passive wrist and slats

**The passive one-way wrist is worse than the rigid wing at every speed.**

- **Fold behaviour.** At the body angle and kinematics of the
  rigid wing's optimum at each speed (re-optimised for the wrist) and the
  hardware crank-rocker waveform (two passes of fold history → kinematics → fold
  history), the hand folds 44-72°. It reseats only from about 120° to 250°
  of the beat and starts folding again in the late downstroke. It is open
  only 5-38 % of the beat.
- **Vertical force:** 0.12-0.15 W at hover, 0.61-0.70 at 4 m/s.
- **Stop impact:** 6-11 N m on the stop.

The conrod forces computed from its fold history (2000-4300 N) differentiate
the stop impacts of a stiff contact twice. They are not a trustworthy load
estimate, only a sign that the impacts load the drive.

**Outer slats** (valves on the three outer strips):

- they halve or worse the hover force (0.14 against 0.40 at the cap);
- they are neutral at 4-8 m/s on the cap basis;
- they are the best layout on the load basis at 6-8 m/s (+0.07-0.16 W). That
  margin is within the optimiser's scatter (about ±0.1 W, from the warm
  starts);
- they keep the rigid wing's mass and loads (≤ 444 N conrod, by
  construction of the basis).

At hover the body is near vertical. The flow then presses on the upper
surface over much of the beat, so the valves leak on both half-strokes.

### Credibility

**Hover validation bias.** The model gives 0.74 (fly), 0.82
(hummingbird) and 0.42 (robot) of the measured hover forces. Read every
hover and slow number as the model value up to model/0.42.

| condition | model | ×1/0.74 | ×1/0.42 |
|---|---|---|---|
| rigid, cap, hover | 0.40 W | 0.54 | 0.95 |
| best fold, cap, hover | 0.59 W | 0.80 | 1.40 |
| rigid, load, hover | 0.72 W | 0.97 | 1.71 |

With the bias, the slowest untrimmed level speed becomes:

| case | ×1/0.74 | ×1/0.42 |
|---|---|---|
| rigid, cap | 4.0 m/s | 2.3 m/s |
| dropped 60°, cap | 3.7 m/s | hovers |
| rigid, load | 2.7 m/s | hovers |

**The hover question therefore is not robust to the bias.** With the
robot's bias, the folds at the cap and the rigid wing at 7.5 Hz would
hover. With the fly's bias, nothing hovers.

**2-D vortex method** (`reference/dvm.py`, LESP_crit 0.2, unsourced). It
was run on the 80 % section moving as in slow flight (35° stroke, 5.6 Hz),
against the unsteady strip model on the same motion:

![Passive fold history and the 2-D check](media/slowflight_checks.png)

- **Section force.** The strip model gives 20-25 % less mean vertical force
  than the DVM at 4-8 m/s, and a third of it in hover.
- **Chord scaling.** Both scale the force nearly linearly with chord. Half
  chord gives 0.45-0.53 of the force in the DVM and 0.42-0.49 in the strip
  model, so the reduced-chord treatment of a fold is fair.
- **Feathered section.** A section whose feathers align with the local flow
  on the upstroke does *not* carry zero force in 2-D. Its shed vorticity
  and rotation give +3.8 N/m (8 m/s) and +9.7 N/m (4 m/s) of upward force
  in the DVM, against +0.5-3.3 N/m in the strip model. "Feathered" and
  "removed" therefore differ by more than the strip model says, in the
  direction that favours slats.
- **Hover.** The feathered case is ill-posed at hover (the relative flow
  vanishes at reversal) and was discarded.

**Ptera (3-D UVLM, attached flow).** Each case was run at its cap-basis
optimum kinematics: rigid and dropped 60/90° folds at 8 m/s, rigid and
dropped 60° at 6 m/s.

| case | Ptera lift | Ptera thrust | our unsteady lift |
|---|---|---|---|
| rigid, 8 m/s | 14.0 N | 0.46 N | 9.6 N |
| dropped 60°, 8 m/s | 12.4 N | 1.11 N | 10.5 N |
| dropped 90°, 8 m/s | 12.5 N | 0.64 N | 8.8 N |
| rigid, 6 m/s | 10.9 N | 0.39 N | 7.2 N |
| dropped 60°, 6 m/s | 9.3 N | 1.61 N | 8.1 N |

The lift and thrust are wing-only, without body or tail. Ptera is not
run in hover or for in-plane folds.

Ptera ranks the rigid wing *above* the dropped fold in lift at both speeds.
The fold turns lift into thrust. Ptera's power is 55 W (rigid) against
80 W (dropped 60°) at 8 m/s.

**The 9 % lift gain of the dropped fold at 6-8 m/s in our model is not
confirmed.**

**Optimiser scatter.** With 60-110 evaluations in 8-10 variables,
differences below about 0.1 W are not significant.

| conclusion | robust to the model bias and the checks? |
|---|---|
| Every hinge layout exceeds the 755 g cap | yes (mass, not aerodynamics) |
| Pitch trim, not lift, limits trimmed slow flight; the tail saturates below about 7 m/s | yes in the base model; partly relieved by tail downwash (k ≥ 1), which the model lacks |
| A dropped fold raises hover and slow (≤ 4 m/s) vertical force by 0.1-0.2 W at the flap cap | direction yes (unsteady and quasi-steady agree), size no (bias, power above the rigid case) |
| At equal mechanism load the rigid wing at a higher flap rate beats every fold | yes in the model; depends on running 7.5 Hz at the gust limit load briefly |
| The fold gains lift at 6-8 m/s | no: Ptera contradicts it |
| In-plane folds and the passive wrist do not help at slow speed | yes (worse in every model run) |
| Hover or take-off from rest | not decidable: no in the model, yes within the robot's bias |

### Plain answer

1. **At cruise the hinge does not pay; at slow speed the simulation cannot
   separate the fold from the rigid wing** (see the agreed reading in
   [Pitch-trimmed slow flight](#pitch-trimmed-slow-flight)).
   - **Mass.** Every hinge layout weighs 782.7-798.7 g against 750 g for
     the rigid wing. There is no mass cap; the extra mass is carried in
     every result here.
   - **Hover gain.** At the 5.6 Hz flap cap, a dropped fold (60°, or 30° at
     35 %) raises the vertical force at 0-4 m/s from 0.40 to 0.57-0.59 W in
     hover and by about 0.05 W at 4 m/s. It does so at about twice the
     power, 2-3 times the conrod force and 3-5 times the peak crank torque.
   - **Slow level flight.** It lowers the slowest level speed by about
     0.4 m/s untrimmed (5.5 to 5.1 m/s) and by about 0.5 m/s trimmed
     (about 7 to 6.5 m/s). *Corrected below:* with full re-optimisation
     and adequate pitch authority, the fold gains about 0.8 m/s at the
     5.6 Hz cap (5.7 to 4.9 m/s) and loses 0.4 m/s on the load basis
     (4.1 against 4.5 m/s); see
     [Pitch-trimmed slow flight](#pitch-trimmed-slow-flight).
   - **Where it helps.** Below about 5 m/s on the cap basis. On the load
     basis the two are within the optimiser scatter.
2. **Hover and take-off.** Neither is possible in the model with or without
   a fold. The best case is 0.72 W, the rigid wing at 7.5 Hz. Within the
   robot's validation bias, hover cannot be excluded. Launch it.
3. **Landing.** All layouts can descend steadily at 4 m/s forward and 3 m/s
   sink, and flare at about 1 g. Steady descent at 1.5 m/s sink falls just
   short. The fold does not improve any of this; the rigid wing flares
   best.
4. **Recommendation.**
   - Build the rigid wing first; keep the dropped fold open as a
     slow-flight option until a bench measurement decides it.
   - Raise the flap-rate cap for short slow-flight and landing phases only.
     The conrod reaches its gust design load at about 7.5 Hz; that needs a
     fatigue check and is a firmware change.
   - Look at pitch authority, not the wing. The tail needs more nose-up
     authority at high body angle: a larger elevator travel or area, or a
     tail placed in the wings' downwash.
   - The outer slats are the lightest mechanism (+3 g, estimate). They
     help nothing in hover and
     are neutral to slightly positive at 6-8 m/s on the load basis.
5. **Bench test.** On a load cell with the body clamped at 45° and 80°,
   with no wind and with a fan giving 4 m/s:
   - **Rigid wing:** mean vertical and horizontal force at 5.6 Hz and at
     6.5/7.5 Hz (bursts of a few seconds), the motor current, and the
     conrod strain.
   - **Slats:** repeat with the three outer blades freed to pivot one way.
   - **Fold:** a dropped-fold mock-up (hand on a fixed 60° cam) only if the
     rigid wing at 7.5 Hz falls short of 0.6 W in hover.

   The measured hover ratio against the model's 0.40-0.72 W calibrates the
   bias band above.

### Pitch-trimmed slow flight

This follow-up asks whether the fold keeps a slow-flight advantage once
pitch balance is no longer an artificial bottleneck. It replaces the
trimmed figures of
[Pitch trim](#pitch-trim-the-tail-is-the-binding-limit) and of the plain
answer above.

**Plain answer.**

- **With adequate pitch authority the rigid crow flies level down to
  about 4.1 m/s** on the load basis (≤ 7.5 Hz) and 5.7 m/s at the 5.6 Hz
  cap. With today's tail the figures are 6.35 and 6.9 m/s.
- **The simulation does not settle the fold at slow speed.**
  - At the 5.6 Hz cap the best fold (dropped 60° at 45 %) is better from
    2 to 5 m/s: 0.87 W against 0.69 W at 4 m/s, and level flight at
    4.9 m/s against 5.7 m/s. It needs 75-87 W against 34-37 W, and the
    hinge adds 28-44 g.
  - On the load basis the figures are 4.1 m/s (rigid) against 4.5 m/s
    (fold). The gap is smaller than the optimiser scatter (about 0.15 W),
    so this is a tie, and it reverses under the hover-lift bias.
  - No layout hovers when trimmed, but the fold keeps far more force at
    zero speed: with a shoulder sweep servo the dropped 60° fold holds
    about 0.47 W where the rigid wing holds 0.07 W, and the dropped 90°
    fold reaches 0.5-0.7 W, at 85 W.
  - Ptera does not confirm the fold's cap-basis gain at 6-8 m/s.
  - A bench measurement of rigid against a dropped-fold mock-up at zero
    and low speed is needed to decide; more simulation will not.
- **Cheapest means for the rigid crow:**
  - **Elevator travel ±60°:** about +2 g; 6.35 to 5.2 m/s on the load
    basis.
  - **Most effective:** move the wing about 40-60 mm forward relative to
    the CG, with a tail of 3× today's area (+24 g). That gives
    4.1-4.4 m/s on the load basis and 5.7-6.0 m/s at the cap. Cruise
    power falls from 17.7 to 15.2 W, because the tail carries less
    download.
  - Moving the wing forward without the bigger tail makes cruise
    statically unstable.

**Method.**

- **Trim imposed in the search.** fx = 0, fz = W and ty = 0, with every
  kinematic parameter free.
  - Each wing evaluation is trimmed by an inner tail solve: the elevator
    on a 0.1° grid and the tail fan at 9 values.
  - The searches maximise trimmed fz/W at each speed (0, 2-8 m/s).
  - A point counts as trimmed when |ty| ≤ 0.005 N m and |fx| ≤ 0.1 N.
  - Power must stay within its limit (+1 W) and conrod force within its
    limit (+0.5 %).
- **Search.** Multi-start bounded Nelder-Mead (`minimize_box`, budget 90).
  Each run has warm starts from the earlier optima, 8 Halton seeds and two
  restarts. Cold-start runs measure the scatter.
- **Model.** Unsteady strip model with the momentum wake; mass per layout
  plus the trim means.
- **Bases.**
  - Cap: 5.6 Hz and ≤ 87 W aerodynamic.
  - Load: ≤ 7.5 Hz, ≤ 15.5 W per Hz, conrod ≤ 443.7 N.
- **Conrod force.** Computed with a linear flap-spring stand-in that
  agrees with the drivetrain model within -6 % to +4 %.
- **Applying the trim means.** The tail and the wing position enter
  through the trim solve, so one set of wing evaluations serves every tail
  configuration.
  - A wing moved forward by dx adds -dx·Fz to the pitching moment.
  - Tail area, arm, travel and fan change the tail force and moment.
  - Shoulder sweep and stroke-plane tilt are kinematic unknowns and need
    their own searches.

**New model options** (default off, bit-identical; `tests/test_trim_means.py`).

- **Wing key `shoulder_sweep_deg`** (±30°). Turns the whole wing about
  body z through the shoulder; positive brings the tips forward. It turns
  the strip geometry, the frames and the export to the panel code.
- **`wind_tunnel(tail_downwash="momentum")`.** Replaces the fixed factor
  `k` with `wake_tail_factor`, computed from the actuator-disc wake:
  - growth g = 1 + ξ/√(ξ² + R²) at the tail's downstream distance ξ;
  - the wake contracts to R·√(|U + v|/|U + g·v|);
  - the tail-plane factor is k = g inside the wake, with a 0.1 R tanh edge,
    and 0 outside;
  - the mean k is reported in `WindTunnelResult.tail_downwash`.

![Pitch-trimmed maximum vertical force against airspeed](media/slowflight_trim_force.png)

#### Trimmed results

Maximum trimmed vertical force / weight; unsteady model, no tail downwash;
"-" means no trimmed point found. The last column is the slowest speed
above which every speed is level, interpolated linearly.

**Today's tail** (0.04 m², arm 0.30 m, elevator ±30°):

| layout | basis | 0 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | slowest level (m/s) |
|---|---|---|---|---|---|---|---|---|---|---|
| rigid | cap | .07 | .29 | .32 | .47 | .59 | .80 | 1.03 | 1.26 | 6.9 |
| rigid | load | .12 | .26 | .43 | .61 | .83 | .91 | 1.17 | 1.56 | 6.35 |
| dropped 60°, 45 % | cap | .09 | .46 | .55 | .59 | .88 | 1.03 | 1.19 | 1.40 | 5.8 |
| dropped 60°, 45 % | load | .10 | .57 | .71 | .56 | .92 | 1.04 | 1.21 | 1.41 | 5.7 |
| dropped 90°, 45 % | cap | .51 | .56 | .67 | .80 | .88 | 1.06 | 1.22 | 1.24 | 5.7 |
| dropped 90°, 45 % | load | .67 | .39 | .54 | .40 | .78 | .89 | 1.13 | 1.39 | 6.5 |

**Adequate authority:** wing 60 mm forward of today's position relative to
the CG, tail 0.12 m² (3×), elevator ±60°, +24 g.

| layout | basis | 0 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | slowest level (m/s) |
|---|---|---|---|---|---|---|---|---|---|---|
| rigid | cap | .06 | .31 | .50 | .69 | .86 | 1.06 | 1.21 | 1.44 | 5.70 |
| rigid | load | .08 | .42 | .65 | .98 | 1.18 | 1.42 | 1.60 | 1.89 | 4.08 |
| slats | cap | - | .42 | .58 | .73 | .90 | 1.06 | 1.24 | 1.46 | 5.63 |
| slats | load | .04 | .67 | .52 | .74 | 1.19 | 1.43 | 1.66 | 1.86 | 4.58 |
| dropped 30°, 45 % | cap | .10 | .42 | .57 | .75 | .93 | 1.10 | 1.27 | 1.49 | 5.41 |
| dropped 30°, 45 % | load | .10 | .47 | .75 | .86 | 1.08 | 1.14 | 1.39 | 1.66 | 4.64 |
| dropped 60°, 45 % | cap | .08 | .52 | .69 | .87 | 1.02 | 1.19 | 1.35 | 1.56 | 4.87 |
| dropped 60°, 45 % | load | .09 | .63 | .79 | .89 | 1.12 | 1.24 | 1.39 | 1.58 | 4.47 |
| dropped 90°, 45 % | cap | .49 | .61 | .76 | .88 | 1.01 | 1.20 | 1.37 | 1.39 | 4.95 |
| dropped 90°, 45 % | load | .61 | .47 | .58 | .70 | .90 | 1.06 | 1.29 | 1.62 | 5.65 |
| dropped 30°, 35 % | cap | .08 | .54 | .69 | .87 | .99 | 1.14 | 1.32 | 1.53 | 5.08 |
| dropped 30°, 35 % | load | .11 | .55 | .75 | .86 | 1.03 | 1.06 | 1.29 | 1.50 | 4.83 |
| in-plane 60° | cap | .34 | .51 | .54 | .70 | .83 | 1.00 | 1.21 | 1.43 | 6.00 |
| in-plane 60° | load | .55 | .30 | .61 | .77 | .80 | 1.00 | 1.39 | 1.67 | 5.99 |

**Power at the maximum force, 0 / 2 / 4 m/s** (adequate-authority case):

| layout | cap basis | load basis |
|---|---|---|
| rigid | 8 / 34 / 37 W | 11 / 25 / 78 W |
| dropped 60° | 9 / 75 / 87 W | 8 / 88 / 84 W |
| dropped 90° | 85 / 87 / 85 W | 76 / 73 / 87 W |

**Level-flight power.** These are the lowest trimmed level points the
searches logged. The searches maximised force, not economy, so the values
are upper bounds.

| layout | 5 m/s | 6 m/s |
|---|---|---|
| rigid | 32 W (load) | 25 W (cap) |
| dropped 60° | 58 W | 32 W |
| dropped 90° | 57-62 W | 35 W |

**Other tails, slowest level speed (cap / load, m/s):**

| layout | tail 2× area, ±60°, +13 g | wing 40 mm fwd + tail 3×, +24 g | wing 100 mm fwd + tail 3× |
|---|---|---|---|
| rigid | 6.9 / 5.15 | 6.0 / 4.4 | 5.2 / 3.8 |
| dropped 60° | 5.9 / 5.7 | 5.2 / 4.7 | 4.4 / 4.3 |
| dropped 90° | 5.7 / 6.5 | 5.2 / 6.0 | 4.5 / 5.2 |

Moving the wing forward helps every layout by about the same amount. The
fold's advantage at the cap stays at 0.8-1.0 m/s, and the rigid wing stays
ahead on the load basis.

#### Trim means for the rigid crow

**Endurance.** Model cruise power is scaled to the drivetrain's 21.9 W
(9.6 min) design point.

**Static margin.** Measured at 10 m/s from ±1° of pitch, in fractions of
the 0.22 m chord; positive is stable. The first value is with no tail
downwash, the second with the momentum downwash.

| means | added mass | slowest level, cap / load (m/s) | cruise power at 10 m/s | endurance | static margin |
|---|---|---|---|---|---|
| today (tail 0.04 m², arm 0.30 m, ±30°) | 0 | 6.9 / 6.35 | 17.7 W | 9.6 min | +0.02 / -0.03 |
| elevator ±45-60° | 2 g | 6.8 / 5.2 | 17.7 W | 9.6 min | +0.02 |
| tail fan to 2.0, ±60° | about 6 g | 6.85 / 5.2 | 17.8 W | 9.5 min | +0.02 |
| tail 2× area, ±60° | 13 g | 6.9 / 5.15 | 17.7 W | 9.6 min | +0.23 / +0.13 |
| tail arm 0.40 m, ±60° | 15 g | 6.7 / 5.0 | 17.0 W | 9.9 min | +0.09 |
| tail arm 0.50 m, ±60° | 28 g | 6.7 / 4.95 | 16.8 W | 10.0 min | +0.15 |
| tail 4× area, arm 0.50 m, fan 2 | 65 g | 7.1 / 5.2 | - | - | - |
| shoulder sweep servo (opt. 10-12° fwd) | about 40 g | 6.0 / 4.7 | 18.3 W | 9.3 min | +0.02 |
| stroke-plane tilt servo (±30-60°) | about 60 g | 7.2 / 5.6 | 18.7 W | 9.2 min | +0.02 |
| wing 30 mm fwd, ±60° | 2 g | 6.0 / 4.6 | 15.4 W | 10.8 min | **-0.10, unstable** |
| wing 60 mm fwd, ±60° | 2 g | 5.6 / 4.0 | 14.5 W | 11.3 min | **-0.24, unstable** |
| wing 40 mm fwd + tail 2× | 13 g | 5.9 / 4.3 | 15.4 W | 10.7 min | +0.03 / about -0.07 |
| wing 40 mm fwd + tail 3× | 24 g | 6.0 / 4.4 | about 15.3 W | about 10.8 min | about +0.2 / +0.07 (interpolated) |
| wing 60 mm fwd + tail 3× | 24 g | 5.7 / 4.1 | 15.2 W | 10.8 min | +0.11 / -0.04 |
| wing 80 mm fwd + tail 3× | 24 g | 5.5 / 4.0 | 14.6 W | 11.2 min | +0.01 |

![Trim means: added mass and endurance against the slowest level speed](media/slowflight_trim_means.png)

**Mechanism and mass** (rough estimates):

- **Elevator travel.** A longer servo horn and a wider hinge gap; about
  2 g.
- **Tail area.** About 11 g per extra 0.04 m².
- **Tail arm.** About 0.13 g per mm of boom, not counting the small aft CG
  shift it gives.
- **Shoulder sweep and fore-aft stroke bias.**
  - Both are covered by `shoulder_sweep_deg`.
  - The hardware is a vertical pivot at each shoulder, set by one
    self-locking (worm or lead-screw) actuator; about 40 g.
  - The flap loads pass through the pivot.
- **Stroke-plane tilt.** The gearbox cradle tilts about the body y axis on
  a servo; about 60 g. It does not help: the optimiser keeps the tilt
  small, and the added mass costs more than it gains.
- **Wing forward or CG aft.**
  - **Airframe layout:** about 0 g if the airframe is laid out with the
    shoulder 40-60 mm further forward relative to the CG.
  - **Ballast:** at 0.35 m behind the CG this costs M·Δ/(0.35 - Δ),
    i.e. about 97 g for 40 mm and 155 g for 60 mm.
  - **Battery:** it can move the CG only 2.3 mm, and only forward.
  - **Moving the wing and drive module:** the module carries most of the
    mass, so the wing-to-CG distance changes by only about 0.27 of the
    module's move.
- **Cruise effects.**
  - The forward wing lowers cruise power because the tail carries less
    download.
  - Every forward shift without a larger tail makes the crow statically
    unstable in cruise.
  - With 3× tail area, about 40-50 mm keeps a positive margin even with
    the momentum downwash.

**Why a bigger tail alone does not help on the cap basis.** The wing's
pitching moment at high lift is strongly nose-down. A tail that trims it
does so with download, which costs lift. Area, arm, travel and fan only
change how much download is available, not the moment it must balance. No
tail size brings the rigid wing below 6.7 m/s at the cap or below about
4.95 m/s on the load basis. Moving the lift forward removes the moment
itself.

#### Wing-on-tail downwash

**Momentum k.** The momentum estimate gives k = 1.42-1.75 at the optima:

- 1.74-1.75 in hover;
- 1.56-1.64 at 2-8 m/s on the cap basis;
- 1.42-1.62 on the load basis.

This is within the earlier guess of 1-2, and narrower.

**Effect on slow flight.** With elevator travel of ±60° or more it
changes the slowest level speeds by -0.15 to +0.3 m/s. For example, with
the adequate-authority tail the rigid wing is 5.8 / 4.2 m/s and the
dropped 60° fold 5.1 / 4.75 m/s. With today's ±30° elevator it helps the
rigid wing on the load basis (6.35 to 5.1 m/s), because the downwash keeps
the elevator off its stop.

**Effect on cruise.** It lowers the static margin by about 0.10-0.15
chord. That matters more than its effect on slow flight: it is the reason
the 60 mm shift with a 3× tail is only marginally stable.

#### Robustness

| conclusion | hover bias (fz/W × 1/0.74 … × 1/0.42) | tail downwash (k = 0 … momentum) | optimiser scatter | quasi-steady model | panel code (6-8 m/s) |
|---|---|---|---|---|---|
| Rigid reaches about 4 m/s (load) with adequate authority | yes: 3.3 / 2.0 m/s | yes: 4.2 m/s | yes: scatter can only raise the best found | load basis not run | at 6-8 m/s rigid lift is 40-55 % higher; 4 m/s cannot be checked |
| Fold gains about 0.8 m/s at the cap | yes: 4.3 against 3.3 m/s at ×1/0.74, 2.6 against 1.5 m/s at ×1/0.42 (where the 90° fold hovers) | yes: 5.8 against 5.1 m/s | marginal: 0.18 W at 4 m/s against up to 0.27 W shortfall of a single cold start | yes, larger (5.2 against 3.7 m/s) | no: lift only +10 %, more nose-up moment; rigid ranks above the fold |
| Rigid ≥ fold on the load basis | no: at ×1/0.74 the fold is ahead (2.7 against 3.3 m/s) | yes: 4.2 against 4.75 m/s | marginal (0.98 against 0.89 W at 4 m/s) | not run | yes at 6-8 m/s |
| No trimmed hover | no: at ×1/0.42 the 90° fold reaches 1.2-1.6 W; rigid stays below 0.3 W | yes | yes (hover 0-0.09 W in every seed) | rigid 0.17-0.27 W; folds 0.13-0.67 W | not valid |
| Elevator ±60° is the cheapest step | yes | yes | yes | not run | yes: the panel code trims with today's tail at 22-29° elevator |
| Forward wing + 3× tail is the best means | yes | stability: margin -0.04 at 60 mm; take 40-50 mm | yes | yes: rigid 5.8 → 5.2 m/s at the cap | panel code makes trim easier; less needed |

Notes on the table:

- **Hover bias.** Measured vertical force may be 0.42-0.82 of the model's
  (the band from the robot validation). Scaling every trimmed fz/W by
  1/0.74 or 1/0.42 lowers every slowest speed by 0.8-2 m/s and narrows the
  gaps between layouts.
- **Optimiser scatter.** The results are the best over all runs.
  - Single cold starts at 4-6 m/s fall short of that best by 0-0.15 W
    (rigid) and 0-0.27 W (dropped 60°).
  - Warm-started runs all agree.
  - Differences below about 0.15 W of weight are therefore not
    significant.
- **Quasi-steady model.** Cap basis only, at 0/2/4/6/8 m/s.
  - Big tail: slowest level speed 5.8 m/s rigid, 7.3 m/s dropped 60°,
    6.2 m/s dropped 90°.
  - Wing 60 mm forward with a 3× tail: 5.2, 3.7 and 3.9 m/s.
  - It disagrees with the unsteady model on which fold is best.
- **Panel-code cross-check.** Rigid and dropped 60° at the cap-basis
  optima at 6, 7 and 8 m/s; wing only.
  - Rigid lift: 11.3 / 12.4 / 14.6 N against the strip model's
    7.3 / 8.3 / 9.8 N.
  - Rigid pitching moment: nose-down 0.09-0.12 N m against 0.16-0.20 N m.
  - Fold lift: 9.2 / 10.4 / 11.5 N against 8.3 / 9.2 / 10.7 N, with
    about 0.2 N m nose-up.
  - Re-trimmed with the panel loads, the rigid wing reaches fz/W
    1.46-1.90 with today's tail (elevator 22-29°), and the fold
    1.26-1.54.

#### What this does not show

- The panel code cannot be used below 6 m/s or in hover.
- The conrod check uses the spring stand-in (±6 %).
- The masses of the trim means are rough estimates.
- The searches are dominated by their warm starts. A larger cold-start
  campaign could raise any entry by up to about 0.15-0.25 W.
- The loads model sees the shoulder sweep only through the turned flap
  axis.
- The static margin is the tail-plus-wing estimate of this model, without
  fuselage moment.

### Literature (what was opened)

**Abstracts read through PubMed's E-utilities:**

- **Crandell & Tobalske 2011**, J Exp Biol 214:1867, doi:10.1242/jeb.051342.
  On revolving rock-dove wings, the upstroke has a mean lift-to-drag ratio
  of 0.91, against 3.33 for the downstroke. The downstroke supports 115 % of
  body weight; the upstroke gives thrust of 36 % of body weight.
- **Crandell & Tobalske 2015**, J Exp Biol 218:2518, doi:10.1242/jeb.116228.
  In diamond doves, the tip-reversal upstroke puts momentum into the wake.
  In zebra finches, the flexed upstroke puts in little.
- **Tobalske & Dial 1996**, J Exp Biol 199:263. Magpies were flown at
  4-14 m/s and pigeons at 6-20 m/s. The abstract has no span-ratio values.
  A search snippet (not opened) says magpies use a flexed upstroke at all
  speeds.
- **Hedrick, Tobalske & Biewener 2002**, J Exp Biol 205:1389. Cockatiels and
  doves were flown at 1-17 m/s. Lift falls short of body weight at 1 and
  3 m/s, and the gait changes near 7 m/s.
- **Usherwood et al. 2005**, J Exp Biol 208:355, doi:10.1242/jeb.01359.
  Pigeons in slow flight at 4.46 m/s hold the tail at 47.6° angle of
  attack; the tail carries 7.9 % of the weight.
- **Provini et al. 2014**, J Exp Biol 217:2659, doi:10.1242/jeb.104588.
  During landing the wings produce about twice the force of take-off
  wingbeats; touchdown is at about 1 m/s.
- **Riskin et al. 2012**, Proc R Soc B 279:2945, doi:10.1098/rspb.2012.0346.
  In bats, upstroke flexion leaves the inertial cost at about 65 % of a
  rigid extended wing's. Folding and unfolding is about 44 % of the
  inertial cost.
- **Parslew 2015**, J R Soc Interface 12:20140953, doi:10.1098/rsif.2014.0953.
  This is a model study, not a measurement. In its optimum, pigeon hover
  with flexed wings costs about 20 % more power than with extended wings,
  so the optimal hover keeps the upstroke extended. The flexed upstroke is
  optimal only in cruise.
- **Tobalske 2007**, J Exp Biol 210:3135, review. The abstract gives no
  numbers.
- **Tobalske 2010**, Bioinspir Biomim 5:045004, abstract. In hummingbirds
  the downstroke gives about three times the upstroke's lift.

**Full text opened:**

- **Rosén, Spedding & Hedenström 2007**, J R Soc Interface 4:659 (PMC).
  - The house martin's span ratio is 0.39-0.41 at 4-6 m/s, against
    0.31-0.33 at 8-10 m/s. Other species usually show the span ratio
    rising with speed.
  - At slow speed the upstroke does not support weight.
- **Fan et al. 2024**, arXiv:2411.01434. A bat-inspired folding robot at
  3 Hz, tested in forward flight only. Its lift rises steadily with fold
  amplitude, up to a cycle-mean CL of about 0.8 at Strouhal number 0.41 with
  100° of fold.
- **Yang & Song 2017**, Appl Bionics Biomech 2017:3019640 (PMC). A wing
  covered with feathers gives more lift than a membrane wing in still air
  above 4 Hz, which the authors attribute to gaps opening on the upstroke.
  The text gives no numbers.

**Not opened.** A 2021 article on check-valve membrane wings (68 % more lift
from modal and static analysis) and a 2020 thesis on one-way valve wings
were seen only as search snippets.

### What could not be verified

- **Hover measurements.** No hover force for this wing.
- **Body angle.** No wing-on-tail downwash in the base model; the 1-2
  sensitivity is a guess. No ground effect.
- **Stroke amplitude.** The 45° stroke sensitivity was not run, because the
  crank-rocker fixes 35°.
- **Wrist-moment parity.** The "equal wrist moment" condition has no rigid
  counterpart, so it was reported rather than imposed.
- **Crank-torque peaks.** The folds' crank-torque peaks above the ESC limit
  were not run through `drivetrain_td`. The flywheel effect of the
  drivetrain inertia is therefore not included.
- **Passive wrist.** Its loads are not reliable.
- **Slats.** Their mass is an estimate.

## Known limitations and what higher fidelity would add

### Induced velocity and the scores

Since version 0.2.0 the wings feel their own downwash (see
[Induced velocity](#induced-velocity)). Hover costs its induced power (the
starter hoverers went from ~40 W/kg to ~60 W/kg at hover, so they have less
margin under the 100 W/kg governor), a stopped autorotating wing sinks at
the momentum-theory rate (so hover-type models can no longer stay up on the
2.5 m/s soaring ribbon), and a glider has induced drag, so aspect ratio now
matters. The model is still a single uniform downwash: no spanwise
distribution (an untwisted rectangular wing gets the elliptic wing's
induced drag), no tip vortices, no ground effect, no wake of one stroke
meeting the next, and the vortex-ring state is only held at the hover value.

### Remaining loopholes and simplifications

These are known and not (yet) closed by a rule; entries that exploit them
are not merged (see CONTRIBUTING.md, "No loopholes"):

- **Feathering costs nothing.** Rotating a wing about its span axis does no
  work in the model (no feathering velocity, no added mass, no wing inertia),
  however fast and however far it rotates, so e.g. an instant flip
  (`flip_sharpness` very large) is free. It still cannot add energy in still
  air (see [Power accounting](#power-accounting)). The optional unsteady
  model charges feathering (pitching moments, added mass, wing inertia).
- **Tail surfaces are free**: no mass, no power, and deflections are
  instantaneous apart from the actuator filter. Only their area and arm are
  bounded.
- **The battery is checked once per control step**, so the last period can
  overdraw it slightly.
- **`cruise_speed` honesty** is checked only through gust qualification and
  review (see the fairness rules above).
- **Wing-wing and wing-body interference** are absent apart from the shared
  downwash of two pairs: two pairs can overlap in space without penalty.
- **Feather valves are lumped**: one opening per strip, no feather inertia,
  no separation of individual feathers.
- **Wind is sampled at the CoM**, so a model cannot sense or use gradients
  across its span, and very large models see the same wind as small ones.

### Summary table

The last column says what the optional [unsteady model](#unsteady-aerodynamic-model-optional)
changes. "Same" means it shares the default model's treatment.

| Simplification | Effect | What a higher-fidelity version would add | With `--aero unsteady` |
|---|---|---|---|
| Quasi-steady flat plate with fixed `CL`/`CD` curves | No leading-edge vortex dynamics, delayed stall or Reynolds-number effects. The author picks the coefficients. | Coefficients fitted to measured flapping-wing data, possibly dependent on Reynolds number | Measured robotic-wing polar at low Re, attached thin-airfoil polar with stall at high Re, blended by Re; dynamic-stall lag. Still no LEV dynamics beyond a lag, and the stall angle, width and Re band are modelling choices. Drag at high angles is above the hummingbird-wing measurements. |
| Forces evaluated on the hinge (span) axis, no feathering velocity | No rotational lift from fast pitching at reversal. No chordwise centre-of-pressure shift, so no pitching moment about the feather axis. | A rotational-circulation term and a chordwise centre-of-pressure model | Rotational circulation (theoretical coefficient, no dependence on rotation speed), rotational damping, chordwise centre of pressure and pitching moments; feathering costs power. |
| No added mass, no wake capture | Stroke-reversal force peaks are missing | Added-mass forces from the wing's normal acceleration; a wake model | 2D flat-plate added mass (force and moment). Wake capture is still absent: no transferable model was found. |
| Uniform momentum-theory inflow | One downwash for all strips: no spanwise load distribution (every planform gets e ≈ 1), no tip vortices, no ground effect, vortex-ring state held at the hover value | A lifting-line or free-wake model; per-strip inflow (blade-element momentum theory) | Same. |
| Quasi-steady flat-plate polar | The 2D lift-to-drag ratio is at most ≈ 6 (CD_max sin² alpha has no leading-edge suction), so glide ratios stay low whatever the aspect ratio | Attached-flow airfoil polars at low angles of attack | Attached polar with leading-edge suction above Re 1e4-1e5: jackdaw-geometry glider L/D 9.0 (stage 0: 10.4; measured 12.6). |
| Lumped mechanisms | Camber, membrane billow and valves change the strip coefficients only; no aeroelastic deformation, no feather or membrane inertia, fold joints are perfect hinges | Structural models of the membrane and feathers | Same (camber is a zero-lift shift only; it no longer raises the lift maximum). |
| Wind sampled at the CoM | No roll or yaw moment from wind gradients across the span. A wing tip in the soaring ribbon gets no extra lift. | Wind evaluated per strip (needs vectorised wind fields) | Same. |
| Massless, rigid wings | No inertial forces on the body, no inertial power, no passive pitching or bending; feathering is free | Wing bodies with mass and joints in MuJoCo; a flexible or passive-hinge feather model (still no wing inertia with the fold: folding changes no inertia) | Wing mass at the fairness floor, or size-scaled (`wing_mass="scaled"`): reaction on the body and inertial power; hinge springs declared in model.yaml recover it at a cost. Still rigid, and no Coriolis coupling with body rotation. |
| No wing–wing or wing–tail interaction | Front and rear pairs, and the tail, all see undisturbed air | Downwash or wake interaction between pairs, and from the wings onto the tail | Same. |
| Purely aerodynamic power, no actuator model | Mechanical and electrical losses are ignored | A motor, gearbox and battery model with efficiency | Aerodynamic plus inertial power, per wing; still no motor model. |
| Perfect state observation | Controllers see the exact state with no delay | Optional sensor noise, bias and latency | Same. |
| Isotropic fuselage drag, no fuselage lift or moment | Body attitude does not change the body's own drag | Direction-dependent fuselage coefficients | Same. |

Any of these changes alters every model's score. See CONTRIBUTING.md for how
physics changes are proposed and versioned.
