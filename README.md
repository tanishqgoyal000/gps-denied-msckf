# GPS-denied drone navigation with an MSCKF

A drone gets **one GPS coordinate at the start**. After that it finds its position from its downward camera, a satellite map and
its onboard sensors. One filter, an MSCKF, combines everything.

![Real drone photo on the left matched with the satellite map on the right](docs/match_frame_0340.jpg)
*Frame 340 of the real flight: LoFTR finds the same places in the drone photo (left) and the map (right). From an earlier run.
Map imagery: Esri, Maxar, Earthstar Geographics and the GIS User Community.*

## Result on the real flight

**Final error: 1.1 m** (distance from GPS at the end of the run, full version). This is the last point only, not the average.
The table of errors along the whole flight will be added here.

## How it works

```mermaid
flowchart LR
  P[Camera photo] --> S[Pick points<br/>LoFTR or fast corners]
  S --> K[Follow them<br/>KLT] --> M[Drop bad ones<br/>MAGSAC] --> F
  I[Gyro, attitude,<br/>air pressure,<br/>cruise speed] --> F((MSCKF))
  P --> L[LoFTR match<br/>with satellite map]
  Map[Satellite map] --> L
  L -->|points + confidence| F
  F --> O[Position]
  F -.->|where to look| L
```

1. **Every photo:** the sensors predict the movement. Ground points followed by KLT and cleaned by MAGSAC correct it. This is
   smooth, but its error grows slowly.
2. **Every 5 to 10 photos:** LoFTR compares the photo with the satellite map. This removes the error that has built up.

## What is different

- **One filter for both.** Tracked points and map points go into the same MSCKF. Many systems run visual odometry and map
  matching separately and join the two answers afterwards.
- **Confidence sets the trust.** LoFTR's score for each point sets how strongly it pulls the filter. A match that disagrees too
  much is refused, and a big jump needs two matches that agree.
- **No accelerometer.** The flight log has none, so the filter uses gyro, attitude, air pressure and a cruise speed, and
  estimates the wind and the scale itself. Scale is kept as its own state, so the camera cannot pretend to know it.
- **Late answers are used correctly.** On a small computer a map match takes time. Its answer can correct the saved pose of the
  photo it came from, not the current one.

## Two versions

| | Full | Light |
|---|---|---|
| Run | `python3 fly2.py` | `python3 fly2.py --seed light` |
| Picks new points | LoFTR (SIFT as backup) | Shi-Tomasi corners |
| Picks up a lost track | SIFT | ORB |
| Map matching | LoFTR | LoFTR, at most 2 calls per match |
| Made for | a laptop or desktop | a small board such as a Jetson Orin Nano |
| Real flight | run, see above | not reported yet |

KLT, MAGSAC and the MSCKF are the same in both.

## Run it

```
pip3 install -r requirements.txt
python3 run.py map              # once: downloads the satellite map
python3 fly2.py --align         # once: measures the camera tilt, frames 212 to 299 only
python3 fly2.py                 # full version, frames 300 to 1300
python3 fly2.py --seed light --out out_light
```

The logs are included. The full photo set is not: put `image_0207.jpg` to `image_1380.jpg` in `images/`. LoFTR downloads its
weights on the first run. `fly2.py` prints the error every 50 photos and saves the track, a plot and a picture of every map match.

No photos? This makes a small fake flight and runs it:

```
python3 tests/make_synthetic.py demo
python3 run.py run --config demo/config.yaml --matcher sift
```

Checks of the filter's maths: `python3 -m pytest tests`

## Fair test

- GPS is used for the start coordinate, for setting up on frames 212 to 299, and to score the result. Nothing else.
- Everything learned from data is learned **before** the start frame. With all data after frame 700 deleted, the positions up to
  there do not change at all.
- The program was developed while looking at this flight. A new flight with all settings frozen is the real test.

## Simulated results

These use pictures **rendered from the satellite map** and SIFT in LoFTR's place, so they are easier than real photos. They check
the system, not its real accuracy.

| Test | Typical error (RMSE) |
|---|---|
| Real flight path, full-speed computer | about 1.3 to 1.5 m |
| Modelled Jetson Orin Nano Super, full version | 13.0 m (56% of photos lost) |
| Modelled Jetson Orin Nano Super, light version | 2.1 m (1.4% of photos lost) |

## Limits

- One flight, about 200 m high, in daylight.
- Ploughed or changed fields give few or no map matches (this flight, after about frame 520). Until the next match the error grows.
- The ground is treated as flat.
- The first heading and the attitude come from the autopilot, which may use GPS inside.
- Never run on a real Jetson yet.

## Files

| | |
|---|---|
| `fly2.py`, `fly.py` | the flight |
| `run.py` | map download, checks, calibration, comparisons |
| `msckf/filter.py` | the MSCKF |
| `msckf/tracker.py`, `matcher.py` | points: LoFTR, corners, KLT, MAGSAC, ORB, SIFT |
| `msckf/wide.py`, `satmap.py`, `align.py` | satellite matching and camera tilt |
| `msckf/data.py`, `pipeline.py` | reading the logs, and the main loop |
| `images_telemetry.csv`, `telemetry_raw.csv` | flight logs (the raw log is cut to this flight) |
| `sample_photos/` | 31 real photos, shrunk |

Built on LoFTR (through kornia), OpenCV and PyTorch. Map: Esri World Imagery; see Esri's terms before sharing map pictures.
