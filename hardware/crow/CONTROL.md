# Crow hardware: control mapping

> **Not built, not flown.** No firmware exists for this design. This file
> says how the simulator's `Command` (ornizoo/controller.py) would map onto
> the real actuators, at what rates, and what a flight controller would
> have to do. Writing and testing that firmware is out of scope here.

Conventions are the simulator's (ornizoo/kinematics.py, ornizoo/aero.py):
body frame x forward, y left, z up; side s = +1 left wing, -1 right; a
feather angle increase raises the leading edge (more incidence) on both
wings; positive elevator = trailing edge up; positive rudder = trailing
edge left; fold > 0 sweeps the hand back.

## 1. Channels

| ch | actuator | drives | travel at the surface | servo travel |
|---|---|---|---|---|
| M | ESC + 22xx motor | crank speed = flap frequency `freq` | 0 (parked) or 2-7 Hz | throttle 0-100 % |
| S1 | incidence servo, left yoke | left wing pitch (whole wing about the spar) | +/-20 deg (design), +/-15 deg used | +/-60 deg (3:1 link) |
| S2 | incidence servo, right yoke | right wing pitch | +/-20 deg | +/-60 deg |
| S3 | elevator servo (tail node) | whole tail (fan + fin) about the y hinge | +/-30 deg | +/-30 deg (1:1 horn) |
| S4 | rudder servo (on the carriage) | all-moving ventral fin | +/-30 deg | +/-30 deg (1:1) |
| S5 | tail-fan servo (on the carriage) | cam slider: fan half-angle 15 -> 45 deg | slider 8 mm | about +/-55 deg on a 5 mm horn |
| S6 | glide-lock servo (gearbox) | pin into the left output gear | in / out | 2 positions |
| in | Hall sensor | 1 pulse per wingbeat at the level-downstroke crank angle | - | digital input |
| in | airspeed sensor (I2C), GPS (UART), IMU + baro (on the FC) | state estimate | - | - |

## 2. Mixing table (Command field -> channel)

`sat(x, a)` clips x to +/-a. All angles in degrees; servo angles from the
servo's calibrated centre (BUILD.md 7).

| Command field | hardware | equation / note |
|---|---|---|
| `freq` | M | crank speed setpoint omega = 2 pi freq. Closed loop on the measured crank speed (section 3); feed-forward throttle = freq * 60 * 28 / (Kv * V_batt) |
| `stroke_amp` | - | **fixed 35 deg by the linkage** (first harmonic 34.9 deg). The crow controller always commands 35 when flapping: matches |
| `stroke_amp_diff` | - | **not available.** The crow controller uses it for yaw (about 10 % of the time, when the rudder saturates). Recommended `limits.stroke_amp_diff_max_deg: 0` (DESIGN.md 12) |
| `stroke_offset`, `stroke_offset_diff` | - | **not available** (mean stroke fixed at 0 by the linkage) |
| `feather_amp` | - (passive) | blade twist springs sized for 20 deg x gain(r) at cruise; the real amplitude grows with dynamic pressure and drops at low speed (DESIGN.md 6.4) |
| `feather_amp_diff` | - | not available |
| `feather_bias` | S1, S2 | S1 = 3 sat(feather_bias + feather_bias_diff/2, 20); S2 = 3 sat(feather_bias - feather_bias_diff/2, 20) (mirror-installed servos: S2 reverse in the FC) |
| `feather_bias_diff` | S1, S2 | see the row above: the aileron. Positive = more incidence on the left wing |
| `stroke_plane` | - | fixed 90 deg (up/down stroke) |
| `fore_aft_amp_diff` | - | not available (bird models do not use it) |
| `elevator` | S3 | S3 = sat(elevator, 30). Positive = trailing edge up (whole tail pitches nose-up relative to the body) |
| `rudder` | S4 | S4 = sat(rudder, 30). Positive = fin trailing edge left |
| `fold` | - | static fold not available: hand angle = 15 + 15 cos(ph) while flapping, 0 when parked. The crow controller commands 0: matches |
| `fold_diff` | - | not available (unused by the crow controller) |
| `fold_stroke` | - | fixed 30 deg while flapping (eccentric), 0 when parked (glide): matches the controller's 30 / 0 |
| `tail_fan` | S5 | slider position x_s = 8 mm * (tail_fan - 1.0) / 0.8 relative to tail_fan = 1; servo angle = asin(x_s / 5 mm) |
| glide (freq = 0) | M, S6 | park: slow the crank to ~1 Hz, cut the motor at the Hall pulse (level downstroke, wings at phi = 0, hand open), then drop the lock pin (S6). Unlock before spin-up |

## 3. Loops and rates

| loop | rate | sensor | notes |
|---|---|---|---|
| flight controller (port of models/crow/controller.py) | 100 Hz (the simulator's `control_rate`) | IMU, baro, airspeed, GPS | open-loop on the wing mechanics: it commands angles; the servos close their own position loops |
| crank speed | 100-400 Hz | motor eRPM from the ESC (bidirectional DShot telemetry) + Hall pulse once per beat | PI on speed; the Hall pulse resets the integrated crank angle (eRPM / pole pairs / 28 gives the crank rate). Expect a +/-20-40 % speed ripple inside each beat (DESIGN.md 5.6): control the mean |
| wingbeat phase (`obs.phase`) | 100 Hz | integrated crank angle, referenced to the Hall pulse | ph = crank angle - theta0, theta0 = -174.35 deg (calc/linkage.py, first-harmonic fit); the Hall pulse sits at the level-downstroke crank angle 11.27 deg, i.e. ph = 185.6 deg |
| servos S1-S5 | 200-333 Hz frame (digital servos), 50 Hz acceptable for S5, S6 | - | the incidence servos see a once-per-beat load; use metal-gear digital servos |
| state estimate | 100-400 Hz | EKF (attitude, velocity, wind) | `obs.airspeed` from the pitot; `alpha`, `beta` are not measured: estimate from attitude, GPS velocity and the wind estimate, or add small vanes (not in this design) |

The flapping body oscillates at the wingbeat frequency (4.6-7 Hz): notch
the IMU at 1x and 2x the measured beat frequency before the attitude loops
(the crank speed is known, so the notch can track it).

## 4. Suggested hardware and firmware path

* Flight controller: a 20 x 20 mm ArduPilot-capable board (F4/F7/H7 MCU,
  IMU, barometer, >= 6 PWM outputs, bidirectional DShot, 2+ UARTs, I2C).
* Two routes, neither of which exists today:
  1. **Custom firmware** (recommended for this airframe): a port of
     models/crow/controller.py to C/C++ on the FC's MCU, with the crank
     speed / phase loop of section 3. The Command -> channel mix is the
     table above.
  2. **ArduPilot with on-board scripting**: the scripting layer can read
     sensors and drive servo outputs at tens of Hz, enough for S1-S5, and
     the throttle channel for `freq`; the crank-phase loop is the weak
     point and must be validated on the bench.
* Whatever the route: first bench-test the mix with the wings restrained
  (BUILD.md 9), then hand-launched glides with the crank parked, then
  powered flights.
