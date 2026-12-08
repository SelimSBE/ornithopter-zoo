# swift

A 45 g, 0.54 m span morphing-wing bird: long, narrow membrane wings
(aspect ratio 12.6) with a wrist at 35 % of the span. The hands sweep back
about the wrist (up to 60 deg, 400 deg/s), like a swift's hand wing. It is
the zoo's showcase of the [wing mechanisms](../../docs/wing-design.md).

| | |
|---|---|
| mass, span, wing area | 45 g, 0.544 m, 0.0234 m^2 (wing loading 1.9 kg/m^2) |
| structural floor `min_mass` | 11.2 g (membrane 0.3 kg/m^2 + two wrist joints) |
| wing | membrane, 6 deg billow, feather gain 0.3 root / 1.5 tip, 4 deg incidence |
| wingbeat | up/down (stroke plane 90 deg), 30 deg amplitude, 8-11 Hz, f_max 12 Hz |
| tail | 40 cm^2 fanning 0.6-1.8x, elevator, 15 cm^2 fin with rudder |
| cruise | 9 m/s on 1.63 W (36 W/kg); least power 1.34 W at 7 m/s |

## Controller

The crow's forward-flight controller (TECS-like energy control, alpha-
commanding elevator, coordinated turns; see `models/crow/controller.py`)
with the swift's own trim tables (wind tunnel, induced drag included) and
three morphing laws:

* **Glide sweep:** gliding faster than 11 m/s the hands sweep back,
  `fold = 0 -> 50 deg` from 11 to 15 m/s.
* **Fold roll:** `fold_diff = -1.0 x aileron`: folding the right hand
  drops the right wing, in the same sense as the differential-incidence
  aileron.
* **Tail fan:** 1.8x below 7 m/s, 0.6x above 11 m/s.

Flapping, the wings stay spread: a 30 deg upstroke fold, which saves the
crow 5 %, costs this wing 3 % (1.67 vs 1.63 W at 9 m/s).

## What the morphing buys (measured)

Wind tunnel, gliding, wings still (sink rate in m/s):

| Airspeed | spread | fold 30 deg | fold 50 deg |
|---|---|---|---|
| 8 m/s | **1.72** | 2.24 | 2.60 |
| 10 m/s | **2.43** | 2.66 | 2.80 |
| 12 m/s | 3.62 | 3.52 | **3.38** |
| 15 m/s | 6.45 | 5.71 | **5.03** |

So spreading is right for slow flight and soaring (+30 % sink at 8 m/s with
a fixed 30 deg sweep), and sweeping saves 22 % of the sink at 15 m/s. In
the challenges, which this controller flies at 6.5-9 m/s, the glide sweep is
never used; the fold roll is:

| Challenge | fold roll on | fold roll off (`FOLD_ROLL = 0`) |
|---|---|---|
| gust (m/s) | **10.41** | 9.01 |
| agility (gates) | **21** (0 missed) | 20 (1 missed) |
| soaring (m) | 55.58 | 55.60 (within noise) |
| efficiency | 2.16 | 2.16 (straight flight, no roll input) |

## Scores

See `results/swift.json` and the [leaderboards](../../leaderboards/README.md).
