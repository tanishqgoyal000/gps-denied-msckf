#!/usr/bin/env python3
"""Makes a fake flight like yours, with real rendered pictures, so the code can be tested with known truth.
   python3 tests/make_synthetic.py demo     then     python3 run.py compare --config demo/config.yaml --matcher sift"""
import os
import sys
import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from msckf.geometry import LocalFrame, body_to_world, cam_to_body  # noqa: E402


def ground_picture(n, rng):
    img = np.full((n, n), 110, np.float32)
    for s, a in [(8, 22), (32, 16), (128, 9), (512, 8)]:
        img += a * cv2.resize(rng.normal(size=(n // s + 2, n // s + 2)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    for _ in range(900):                                  # fields and roofs
        c, wh, ang = rng.uniform(0, n, 2), rng.uniform(12, 220, 2), rng.uniform(0, 180)
        box = cv2.boxPoints(((float(c[0]), float(c[1])), (float(wh[0]), float(wh[1])), float(ang))).astype(int)
        x0, y0 = np.maximum(box.min(0), 0)
        x1, y1 = np.minimum(box.max(0) + 1, n)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [box - [x0, y0]], 1)
        img[y0:y1, x0:x1] += m * rng.uniform(-45, 45)
    for _ in range(40):                                   # roads
        a, b = rng.uniform(0, n, 2), rng.uniform(0, n, 2)
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), float(rng.uniform(150, 200)), int(rng.integers(5, 14)))
    return np.clip(img, 5, 250)


def main(out, seed=3, frames=700, blackout=None, turns=None):
    rng = np.random.default_rng(seed)
    os.makedirs(f"{out}/images", exist_ok=True)
    n, mpp, dt = 6000, 0.4, 0.2                           # 2.4 km square
    truth_map = ground_picture(n, rng)
    # drone path: straight, 148 degree turn in 6 s, straight, gentle turns
    k = np.arange(frames)
    rate = np.zeros(frames)
    rate[250:280] = 148 / 6
    rate[420:460] = -9
    rate[560:600] = 6
    if turns:                                             # another route: (first frame, last frame, degrees per second)
        rate[:] = 0
        for a, b, r in turns:
            rate[a:b] = r
    rate = np.convolve(rate, np.ones(5) / 5, "same") + 0.6 * np.sin(k / 23)
    yaw = np.radians(60 + np.cumsum(rate) * dt)
    air = 11 + 0.8 * np.sin(k / 40)
    roll = np.arctan(air * np.radians(rate) / 9.81) + np.radians(1.2) * np.sin(k / 6)
    pitch = np.radians(3 + 1.0 * np.sin(k / 9))
    wind = np.array([2.5, -1.8]) + np.cumsum(rng.normal(0, 0.02, (frames, 2)), 0)
    v = np.column_stack([air * np.sin(yaw), air * np.cos(yaw)]) + wind
    p = np.vstack([[0, 0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt, 0)])
    alt = 200 + 5 * np.sin(k / 80)
    p0 = n * mpp / 2 - (p.max(0) + p.min(0)) / 2          # start point, metres from the map's south-west corner
    W, H, hf, mount = 1280, 720, 66.0, np.radians(172.0)  # truth differs from the config on purpose
    f = W / 2 / np.tan(np.radians(hf) / 2)
    corners = np.float64([[0, 0], [W, 0], [W, H], [0, H]])
    for i in range(frames):
        R = body_to_world(roll[i], pitch[i], yaw[i]) @ cam_to_body(mount)
        d = np.column_stack([(corners - [W/2, H/2]) / f, np.ones(4)]) @ R.T
        g = p[i] + p0 + d[:, :2] * (alt[i] / -d[:, 2:3])
        T = cv2.getPerspectiveTransform(np.float32(corners), np.float32(np.column_stack([g[:, 0] / mpp, n - g[:, 1] / mpp])))
        im = cv2.warpPerspective(truth_map, T, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        im = np.clip(im * rng.uniform(0.95, 1.05) + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(f"{out}/images/image_{i + 207:04d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    lf = LocalFrame(28.35, 75.59)
    lat, lon = lf.to_latlon(p[:, 0], p[:, 1])
    r = np.radians(rate)
    noise = lambda s: rng.normal(0, s, frames)            # noqa: E731
    tel = pd.DataFrame(dict(image=[f"image_{i + 207:04d}.jpg" for i in k], timestamp=1.78e9 + k * dt, lat=lat + noise(4e-6),
                            lon=lon + noise(4e-6), relative_alt=alt + noise(0.3), baro_alt=alt + 3 + noise(0.4),
                            roll=roll + noise(0.004), pitch=pitch + noise(0.004), heading=np.degrees(yaw + 0.04) % 360,
                            pitchspeed=r * np.sin(roll) * np.cos(pitch) + noise(0.004),
                            yawspeed=r * np.cos(roll) * np.cos(pitch) + noise(0.004) + 0.001, airspeed=air * 1.03 + noise(0.25)))
    lost = list(range(80, 87))                            # a 1.4 s hole like the one at frame 287
    tel.drop(index=lost).to_csv(f"{out}/images_telemetry.csv", index=False)
    for i in lost:
        os.remove(f"{out}/images/image_{i + 207:04d}.jpg")
    # the "satellite" picture: older, blurrier, different brightness, shifted, changed fields
    sat = cv2.GaussianBlur(truth_map, (0, 0), 1.3)
    for _ in range(250):
        c = rng.integers(0, n - 80, 2)
        s = rng.integers(20, 80, 2)
        sat[c[1]:c[1] + s[1], c[0]:c[0] + s[0]] += rng.uniform(-40, 40)
    sat = np.clip(255 * (np.clip(sat, 0, 255) / 255) ** 1.3 + rng.normal(0, 5, sat.shape), 1, 255).astype(np.uint8)
    cv2.imwrite(f"{out}/map.png", sat)
    sh = np.array([1.2, -0.9])                            # map registration error, metres
    south, west = lf.to_latlon(-p0[0] + sh[0], -p0[1] + sh[1])
    north, east = lf.to_latlon(-p0[0] + n * mpp + sh[0], -p0[1] + n * mpp + sh[1])
    yaml.safe_dump(dict(north=float(north), south=float(south), west=float(west), east=float(east)), open(f"{out}/map.yaml", "w"))
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml")))
    cfg["data"].update(start=210, end=206 + frames, speed="airspeed", raw_log=None)
    yaml.safe_dump(cfg, open(f"{out}/config.yaml", "w"), sort_keys=False)
    print(f"wrote {frames - len(lost)} pictures to {out}; path {np.hypot(*np.diff(p, axis=0).T).sum():.0f} m")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo", int(sys.argv[2]) if len(sys.argv) > 2 else 3)
