# Physics model

This page describes exactly what the simulator computes, for contributors who
want to understand it or improve it. Everything here is taken from the code:

| Topic | File |
|---|---|
| Model file, fairness rules, derived quantities | `ornizoo/spec.py` |
| Wing kinematics, attitude conventions | `ornizoo/kinematics.py` |
| Blade-element aerodynamics, tail, fuselage, power | `ornizoo/aero.py` |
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
15. [Known limitations and what higher fidelity would add](#known-limitations-and-what-higher-fidelity-would-add)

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
without the pair offset.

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
| feathers with valves | `surface: feathered`, `permeability` (0..0.8) | – | CL_max × (1 − 0.2 p), CD0 + 0.02 p | 0.38 kg/m² + 0.2 g per wing |
| static twist | `twist_root_deg`, `twist_tip_deg` (±30) | – | – | – |
| spanwise feather gain | `feather_root_gain`, `feather_tip_gain` (0..1.5) | – | – | – |
| folding wrist | `wrist` (0.2..0.8 of the span), `fold_max_deg` (≤ 75), `fold_rate_max_deg_s` (≤ 3000, default 600) | `fold`, `fold_diff`, `fold_stroke` | the fold motion is paid for like any strip motion | 0.5 g per wing + 0.06 kg/m² of wing |
| fanning tail | `tail.fan_min` (≥ 0.5), `tail.fan_max` (≤ 2.5) | `tail_fan` | – (the tail's force scales with its area) | 0.3 g + 0.3 kg/m² × h_area × (fan_max − fan_min) |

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
  +2.20 N vs −0.79 N with p = 0.8 (rigid ±2.57 N).

### Twist

The feather angle of strip `i` is `theta(phase) + twist(r_i)` with the
feather amplitude scaled by `gain(r_i)`; both are linear from root
(`twist_root_deg`, `feather_root_gain`) to tip (`twist_tip_deg`,
`feather_tip_gain`). Washout (`twist_tip < twist_root`) unloads the tips; a
tip gain > 1 twists the wing more at the tip, where it heaves (bird) or
sweeps (hover) fastest. Like feathering, twist moves no strip centre, so it
does no work in the model. It needs no extra mass: torsionally compliant
wings twist this way passively in insects and birds.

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
  air (see [Power accounting](#power-accounting)).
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

| Simplification | Effect | What a higher-fidelity version would add |
|---|---|---|
| Quasi-steady flat plate with fixed `CL`/`CD` curves | No leading-edge vortex dynamics, delayed stall or Reynolds-number effects. The author picks the coefficients. | Coefficients fitted to measured flapping-wing data, possibly dependent on Reynolds number |
| Forces evaluated on the hinge (span) axis, no feathering velocity | No rotational lift from fast pitching at reversal. No chordwise centre-of-pressure shift, so no pitching moment about the feather axis. | A rotational-circulation term and a chordwise centre-of-pressure model |
| No added mass, no wake capture | Stroke-reversal force peaks are missing | Added-mass forces from the wing's normal acceleration; a wake model |
| Uniform momentum-theory inflow | One downwash for all strips: no spanwise load distribution (every planform gets e ≈ 1), no tip vortices, no ground effect, vortex-ring state held at the hover value | A lifting-line or free-wake model; per-strip inflow (blade-element momentum theory) |
| Quasi-steady flat-plate polar | The 2D lift-to-drag ratio is at most ≈ 6 (CD_max sin² alpha has no leading-edge suction), so glide ratios stay low whatever the aspect ratio | Attached-flow airfoil polars at low angles of attack |
| Lumped mechanisms | Camber, membrane billow and valves change the strip coefficients only; no aeroelastic deformation, no feather or membrane inertia, fold joints are perfect hinges | Structural models of the membrane and feathers |
| Wind sampled at the CoM | No roll or yaw moment from wind gradients across the span. A wing tip in the soaring ribbon gets no extra lift. | Wind evaluated per strip (needs vectorised wind fields) |
| Massless, rigid wings | No inertial forces on the body, no inertial power, no passive pitching or bending; feathering is free | Wing bodies with mass and joints in MuJoCo; a flexible or passive-hinge feather model (still no wing inertia with the fold: folding changes no inertia) |
| No wing–wing or wing–tail interaction | Front and rear pairs, and the tail, all see undisturbed air | Downwash or wake interaction between pairs, and from the wings onto the tail |
| Purely aerodynamic power, no actuator model | Mechanical and electrical losses are ignored | A motor, gearbox and battery model with efficiency |
| Perfect state observation | Controllers see the exact state with no delay | Optional sensor noise, bias and latency |
| Isotropic fuselage drag, no fuselage lift or moment | Body attitude does not change the body's own drag | Direction-dependent fuselage coefficients |

Any of these changes alters every model's score. See CONTRIBUTING.md for how
physics changes are proposed and versioned.
