#!/usr/bin/env python3
"""LoFTR + KLT + MAGSAC + MSCKF for a GPS-free drone track.

  python3 run.py inspect            check that the telemetry and images are read correctly
  python3 run.py map                download the satellite map for the flight area
  python3 run.py run                run the full system
  python3 run.py compare            run every version and make the comparison table
  python3 run.py check              measure camera angle and field of view from the map, and save a picture of the matches
  python3 run.py pack               make a small zip of shrunk photos and logs for debugging
  python3 run.py calibrate          estimate field of view and camera mount angle from a stretch with GPS
"""
import argparse
import copy
import os
import sys
import numpy as np
import pandas as pd
import yaml
from msckf.data import Camera, Images, load_telemetry
from msckf.pipeline import run, score

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(path):
    if not os.path.exists(path):
        raise SystemExit(f"Config file not found: {path}")
    cfg = yaml.safe_load(open(path))
    base = os.path.dirname(os.path.abspath(path))
    for sec, key in [("data", "images"), ("data", "telemetry"), ("data", "raw_log"), ("satellite", "image"), ("satellite", "bounds")]:
        if cfg[sec].get(key):
            cfg[sec][key] = os.path.normpath(os.path.join(base, os.path.expanduser(cfg[sec][key])))
    return cfg


def plots(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    g = next(iter(results.values()))
    ax[0].plot(g.gps_east, g.gps_north, "k", lw=2.5, label="GPS (truth)")
    for (name, o), ls in zip(results.items(), ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]):
        ax[0].plot(o.east, o.north, ls=ls, label=name)
        ax[1].plot(o.frame, o.error, ls=ls, label=name)
        if len(results) == 1 and o.sat_used.any():
            ax[1].plot(o.frame[o.sat_used], o.error[o.sat_used], "o", ms=3, label="map match used")
    ax[0].set(xlabel="East (m)", ylabel="North (m)", aspect="equal", title="Track")
    ax[1].set(xlabel="Frame", ylabel="Horizontal error (m)", ylim=(0, None), title="Distance from GPS")
    h, l = ax[0].get_legend_handles_labels()
    h2, l2 = ax[1].get_legend_handles_labels()
    extra = [(a, b) for a, b in zip(h2, l2) if b not in l]
    fig.legend(h + [a for a, _ in extra], l + [b for _, b in extra], loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def cmd_inspect(cfg, a):
    d, cols, raw = load_telemetry(cfg["data"], need=False)
    print("Telemetry columns:")
    for k, v in cols.items():
        print(f"  {k:12s} <- {v if v is not None else '(not found)'}")
    if d is None:
        print("\nThe file has:", ", ".join(map(str, raw.columns)))
        raise SystemExit("Add the missing names under data.columns in config.yaml, then run inspect again.")
    s = d.loc[cfg["data"]["start"]:cfg["data"]["end"]]
    if len(s) < 2:
        raise SystemExit(f"\nNo telemetry between frames {cfg['data']['start']} and {cfg['data']['end']}. "
                         f"The file covers frames {d.index[0]} to {d.index[-1]}.")
    dt = np.diff(s.t)
    print(f"\nFrames {s.index[0]} to {s.index[-1]}: {len(s)} rows, {1/np.median(dt):.1f} per second, longest gap {dt.max():.1f} s "
          f"at frame {s.index[int(dt.argmax()) + 1]}")
    print(f"Altitude  {s.alt.min():.0f} to {s.alt.max():.0f} m   (must be height above ground)")
    print(f"Airspeed  {s.airspeed.min():.1f} to {s.airspeed.max():.1f} m/s")
    print(f"Roll      {np.degrees(s.roll.min()):.0f} to {np.degrees(s.roll.max()):.0f} deg,  pitch "
          f"{np.degrees(s.pitch.min()):.0f} to {np.degrees(s.pitch.max()):.0f} deg")
    print(f"Height from pressure {s.baro.min():.0f} to {s.baro.max():.0f} m   (should be close to the altitude)")
    if d.attrs["pitot"] is False:
        print("Pitot     no reading at all, so logged airspeed is NOT measured. data.speed sets the cruise speed instead.")
    low = s.index[(s.alt < s.alt.median() - 20) | (s.roll.abs() > 1.2) | (s.pitch.abs() > 1.0)]
    if len(low):
        print(f"Warning   far below cruise height or tumbling from frame {low[0]}: end the run before that")
    gyro = np.degrees(s.turn.iloc[-1] - s.turn.iloc[0])
    comp = np.degrees(np.unwrap(s.heading.to_numpy()))
    print(f"Total turn: gyro {gyro:.0f} deg, compass {comp[-1]-comp[0]:.0f} deg   (should nearly agree)")
    im = Images(cfg["data"]["images"], cfg["data"]["image_pattern"], Camera(cfg["camera"]))
    have = [f for f in s.index if os.path.exists(im.path(f))]
    print(f"Images: {len(have)} of {len(s)} found" + ("" if have else f". First one expected: {im.path(s.index[0])}"))
    if have:
        print(f"  read {im.path(have[0])}: {'ok' if im(have[0]) is not None else 'FAILED'}")


def cmd_map(cfg, a):
    from msckf.satmap import download_map
    d, _, _ = load_telemetry(cfg["data"])
    s = d.loc[cfg["data"]["start"]:cfg["data"]["end"]]
    download_map(s.lat.to_numpy(), s.lon.to_numpy(), cfg["satellite"]["image"], cfg["satellite"]["bounds"], a.zoom)


def cmd_run(cfg, a):
    d, _, _ = load_telemetry(cfg["data"])
    out, st = run(cfg, d, satellite=False if a.no_satellite else None)
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "track.csv"), index=False)
    plots({"VIO only" if a.no_satellite else "Estimate": out}, os.path.join(a.out, "track.png"))
    s = score(out)
    text = "\n".join([f"Distance flown        {s['distance_m']:.0f} m",
                      f"RMSE                  {s['rmse_m']:.2f} m  ({s['rmse_pct']:.2f}% of distance)",
                      f"Median error          {s['median_m']:.2f} m", f"Final error           {s['final_m']:.2f} m  ({s['final_pct']:.2f}%)",
                      f"Largest error         {s['max_m']:.2f} m", ""] + [f"{k:21s} {v:.0f}" for k, v in st.items()])
    open(os.path.join(a.out, "summary.txt"), "w").write(text + "\n")
    print("\n" + text + f"\n\nSaved in {a.out}: summary.txt, track.csv, track.png")


VERSIONS = {  # name: (use camera, use satellite, setting changes)
    "Sensors only (no camera)": (False, False, {}),
    "VIO: camera + sensors": (True, False, {}),
    "VIO + map, position fix": (True, True, {"mode": "position"}),
    "VIO + map, no confidence": (True, True, {"use_confidence": False}),
    "Full design": (True, True, {}),
}


def cmd_compare(cfg, a):
    d, _, _ = load_telemetry(cfg["data"])
    segs = [tuple(map(int, s.split("-"))) for s in a.segments.split(",")] if a.segments else [(cfg["data"]["start"], cfg["data"]["end"])]
    os.makedirs(a.out, exist_ok=True)
    rows, shared = [], {}
    for s0, s1 in segs:
        res = {}
        for name, (vis, sat, ch) in VERSIONS.items():
            c = copy.deepcopy(cfg)
            c["data"]["start"], c["data"]["end"] = s0, s1
            c["satellite"].update(ch)
            print(f"\n{name}, frames {s0}-{s1}", flush=True)
            o, st = run(c, d, vision=vis, satellite=sat, verbose=vis, matchers=shared)
            res[name] = o
            rows.append(dict(frames=f"{s0}-{s1}", version=name, **score(o), map_matches=st["fixes_used"], seconds=st["seconds"]))
        plots(res, os.path.join(a.out, f"compare_{s0}_{s1}.png"))
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "compare.csv"), index=False)
    t = pd.DataFrame(rows)[["frames", "version", "rmse_m", "rmse_pct", "median_m", "final_m", "max_m", "map_matches"]]
    print("\n" + t.round(2).to_string(index=False) + f"\n\nSaved in {a.out}: compare.csv and plots")


def _image_pairs(cfg, cam, im, s, e, n):
    """Matched points between pictures 8 m or more apart, for as many picture pairs as possible."""
    import cv2
    from msckf.matcher import SiftMatcher, magsac_homography
    sift, imgs, pairs, tried = SiftMatcher(3000), {}, [], 0

    def get(k):
        if k not in imgs:
            imgs[k] = im(s.index[k])
        return imgs[k]
    for k in range(len(s)):
        imgs.pop(k - 1, None)
        j = next((j for j in range(k+1, len(s)) if np.hypot(e[j]-e[k], n[j]-n[k]) >= 8), None)
        if j is None or s.t.iloc[j] - s.t.iloc[k] > 3 or get(k) is None or get(j) is None:
            continue
        tried += 1
        a, b = get(k), get(j)
        p, m = cv2.goodFeaturesToTrack(a, 500, 0.01, 15), np.zeros(0, bool)
        if p is not None:
            q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(31, 31), maxLevel=5)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(31, 31), maxLevel=5)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.abs(p - back).reshape(-1, 2).max(1) < 1)
            p, q = p[ok].reshape(-1, 2), q[ok].reshape(-1, 2)
            m = magsac_homography(p, q, 2.0)[1]
        if m.sum() < 60:                                  # fast turn: match by fingerprint
            p, q, _ = sift(a, b)
            m = magsac_homography(p, q, 2.0)[1]
        if m.sum() >= 40:
            i = np.linspace(0, m.sum()-1, 30).astype(int)
            pairs.append((k, j, p[m][i], q[m][i]))
    return pairs, tried


def cmd_calibrate(cfg, a):
    """Compares the ground motion seen by the camera with GPS. Use a stretch that you will not report results on."""
    from scipy.optimize import least_squares
    from msckf.geometry import LocalFrame, body_to_world, cam_to_body
    s0, s1 = map(int, a.frames.split("-"))
    tel = {}

    def table(delay):
        key = round(float(delay), 4)
        if key not in tel:
            T = load_telemetry(cfg["data"], delay=key)[0].loc[s0:s1]
            e, n = LocalFrame(T.lat.iloc[0], T.lon.iloc[0]).to_en(T.lat.to_numpy(), T.lon.to_numpy())
            h = (T.baro if T.attrs.get("height_known") else T.alt.iloc[0] + T.baro - T.baro.iloc[0]).to_numpy()
            still = 0 if cfg["camera"]["stabilised"] else 1
            tel[key] = T, e, n, h, T.roll.to_numpy()*still, T.pitch.to_numpy()*still, T.heading.to_numpy()
        return tel[key]
    now = cfg["data"].get("image_delay_s", 0.0)
    s, e, n = table(now)[:3]
    if len(s) < 20:
        raise SystemExit(f"Only {len(s)} telemetry rows in frames {s0}-{s1}")
    cam = Camera(cfg["camera"])
    im = Images(cfg["data"]["images"], cfg["data"]["image_pattern"], cam)
    first = next((x for x in (im(f) for f in s.index) if x is not None), None)
    if first is None:
        raise SystemExit(f"No images could be read. The first one expected was: {im.path(s.index[0])}")
    c0 = np.array([cam.width / 2, first.shape[0] / 2])
    print("measuring picture pairs ...", flush=True)
    data, tried = _image_pairs(cfg, cam, im, s, e, n)
    if len(data) < 10:
        raise SystemExit(f"Only {len(data)} of {tried} picture pairs could be matched, which is too few. Try other --frames.")
    K, J = np.array([d[0] for d in data]), np.array([d[1] for d in data])
    Pk, Pj = np.array([d[2] for d in data]), np.array([d[3] for d in data])

    def residual(x, delay, idx):
        """Metres, per pair: how far apart the same ground points land. Shape (pairs, points, 2)."""
        _, e, n, h, roll, pitch, head = table(delay)
        C = cam_to_body(x[1])
        out = []
        for q in idx:
            g = []
            for i, z in ((K[q], Pk[q]), (J[q], Pj[q])):
                v = np.column_stack([(z - c0) / (x[0] * cam.f), np.ones(len(z))]) @ (body_to_world(roll[i], pitch[i], head[i]) @ C).T
                g.append(np.array([e[i], n[i]]) + v[:, :2] * (h[i] / np.maximum(-v[:, 2:3], 0.1)))
            out.append(g[1] - g[0])
        return np.array(out)

    def solve(delay, starts, idx):
        return min((least_squares(lambda x: residual(x, delay, idx).ravel(), x0, loss="soft_l1", f_scale=1.0,
                                  bounds=([0.3, -20], [3, 20])) for x0 in starts), key=lambda r: r.cost)

    def fit(idx, x0, around, step):
        grid = around + step * np.arange(-3, 4)
        fits = [solve(v, [x0], idx) for v in grid]
        c = np.array([r.cost for r in fits])
        i = int(np.clip(c.argmin(), 1, len(c) - 2))
        d = grid[i] + step / 2 * float(np.clip((c[i-1] - c[i+1]) / max(c[i-1] - 2*c[i] + c[i+1], 1e-9), -2, 2))
        return fits[int(c.argmin())].x, d
    every = np.arange(len(data))
    x = solve(now, [[z, np.radians(m)] for z in (0.8, 1.0, 1.25) for m in range(0, 360, 60)], every[::max(1, len(data)//25)]).x
    has_log = bool(cfg["data"].get("raw_log")) and os.path.exists(cfg["data"]["raw_log"])
    delay, good = now, every
    for rnd in range(3):
        if has_log:
            x, delay = fit(good, x, delay if rnd else 0.2, [0.15, 0.05, 0.03][rnd])
        x = solve(delay, [x], good).x
        miss = np.median(np.linalg.norm(residual(x, delay, every), axis=2), axis=1)
        good = every[miss < max(3 * np.median(miss), 1.0)]
    # uncertainty: refit on resampled blocks of neighbouring pairs
    rng, boot, blocks = np.random.default_rng(0), [], np.array_split(good, min(10, len(good) // 3))
    for _ in range(12):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        boot.append(fit(idx, x, delay, 0.05) if has_log else (solve(delay, [x], idx).x, delay))
    fov = lambda z: 2 * np.degrees(np.arctan(cam.width / 2 / (z * cam.f)))                   # noqa: E731
    sd = np.std([[fov(b[0][0]), np.degrees(b[0][1]), b[1]] for b in boot], axis=0)
    hf, mount = fov(x[0]), np.degrees(x[1]) % 360
    print(f"{len(good)} of {tried} picture pairs used ({tried - len(data)} not matched, {len(data) - len(good)} did not fit), "
          f"typical mismatch {np.median(miss[good]):.1f} m on the ground")
    print(f"  hfov_deg:      {hf:.1f}   (was {cfg['camera']['hfov_deg']}), roughly +/- {2*sd[0]:.1f}")
    print(f"  mount_yaw_deg: {mount:.1f}   (was {cfg['camera']['mount_yaw_deg']}), roughly +/- {2*sd[1]:.1f}")
    if has_log:
        print(f"  image_delay_s: {delay:.2f}   (was {now}), roughly +/- {2*sd[2]:.2f}")
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(dict(frame_a=s.index[K], frame_b=s.index[J], mismatch_m=miss, used=np.isin(every, good))).to_csv(
        os.path.join(a.out, "calibration_pairs.csv"), index=False)
    sure = 2*sd[0] < 6 and 2*sd[1] < 6 and 2*sd[2] < 0.15 and len(good) > 0.6 * len(data)
    if not sure:
        print("These are NOT reliable enough to use yet, so config.yaml was not changed.")
    elif a.no_save:
        print("Looks reliable. Not saved, because of --no-save.")
    else:
        import re
        text = open(a.config).read()
        for key, v in (("hfov_deg", f"{hf:.1f}"), ("mount_yaw_deg", f"{mount:.1f}"), ("image_delay_s", f"{delay:.2f}")):
            text = re.sub(rf"(?m)^(\s*{key}:\s*)\S+", rf"\g<1>{v}", text)
        open(a.config, "w").write(text)
        print("Looks reliable, so the values are now saved in config.yaml.")
    print("This step uses GPS, so report results on other frames.")


def cmd_check(cfg, a):
    """Measures the camera angle and field of view from the map itself. Turns and resizes the map until LoFTR agrees, as
    run_loftr_sat.py did, so it works even when config.yaml is badly wrong. Uses the GPS position of a few photos."""
    import cv2
    from msckf.filter import MSCKF
    from msckf.geometry import LocalFrame, body_to_world
    from msckf.matcher import magsac_homography, make_matcher
    from msckf.satmap import SatMap, make_pair
    d = load_telemetry(cfg["data"])[0].loc[212:max(cfg["data"]["end"], 300)]
    lf, cc = LocalFrame(d.lat.iloc[0], d.lon.iloc[0]), cfg["camera"]
    cam = Camera(cc)
    im = Images(cfg["data"]["images"], cfg["data"]["image_pattern"], cam)
    sat, name = SatMap(cfg["satellite"]["image"], cfg["satellite"]["bounds"], lf, cc.get("colour_fix", True)), cfg["satellite"]["matcher"]
    matcher, still = make_matcher(name, cfg["device"]), 0 if cc["stabilised"] else 1
    calm = d[(d.roll.abs() < 0.25) & (d.pitch.abs() < 0.2)].index.to_numpy()
    early, late = calm[calm < 300], calm[calm >= 300]
    frames = [int(g[k]) for g, n in ((early, 10),) if len(g) for k in np.unique(np.linspace(0, len(g)-1, n).astype(int))]
    f0, found, pics = cam.f, [], []
    print("frame | agreeing points | camera angle | field of view | map is off by")
    for f in frames:
        img, x = im(f), d.loc[f]
        if img is None:
            print(f"{f:5d} | no photo")
            continue
        cam.set_height(img.shape[0])
        e, n = lf.to_en(x.lat, x.lon)
        best = None
        for zoom in (1.0, 0.8, 1.25):
            for turn in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                mount = cc["mount_yaw_deg"] + turn
                cam.f = f0 * zoom
                flt = MSCKF(cfg["filter"], cam.f, np.radians(mount), body_to_world(x.roll*still, x.pitch*still, x.heading),
                            [float(e), float(n), x.baro if d.attrs.get("height_known") else x.alt])
                small, view, _, scale = make_pair(img, sat, flt, cam, 1.5)
                if view is None:
                    continue
                p, q, _ = matcher(small, view)
                M, m = magsac_homography(p, q, 5.0)
                if M is None or m.sum() < 12:
                    continue
                c = np.array([small.shape[1] / 2, small.shape[0] / 2])
                J = cv2.perspectiveTransform(np.float64([[c, c + [60, 0], c + [0, 60]]]), M)[0]
                u, v = (J[1] - J[0]) / 60 / scale, (J[2] - J[0]) / 60 / scale
                area = u[0]*v[1] - u[1]*v[0]
                if area <= 0:
                    continue
                size, rot = np.sqrt(area), np.degrees(np.arctan2(u[1] - v[0], u[0] + v[1]))
                if abs(rot) > 25 or not 0.7 < size < 1.43 or np.linalg.norm(u - np.array([v[1], -v[0]])) > 0.35 * size:
                    continue
                if best is None or m.sum() > best[0]:
                    off = np.linalg.norm(J[0] - [view.shape[1] / 2, view.shape[0] / 2]) / scale * flt.p[2] / (cam.f * small.shape[1] / cam.width)
                    fov = 2 * np.degrees(np.arctan(cam.width / 2 / (cam.f / size)))
                    best = (int(m.sum()), (mount + rot) % 360, fov, off, small, view, p[m], q[m], len(p))
            if best is not None and best[0] >= 40:
                break
        cam.f = f0
        if best is None:
            print(f"{f:5d} | none", flush=True)
            continue
        print(f"{f:5d} | {best[0]:4d} of {best[8]:<5d}   | {best[1]:6.1f}       | {best[2]:5.1f}         | {best[3]:.0f} m", flush=True)
        found.append((f, *best[:4]))
        small, view = best[4], best[5]
        pad = np.zeros((max(0, view.shape[0] - small.shape[0]), small.shape[1]), np.uint8)
        both = cv2.cvtColor(np.hstack([np.vstack([small, pad]), view]), cv2.COLOR_GRAY2BGR)
        for u, v in list(zip(best[6], best[7]))[::max(1, best[0] // 40)]:
            cv2.line(both, tuple(int(z) for z in u), (int(v[0]) + small.shape[1], int(v[1])), (0, 220, 255), 1)
        cv2.putText(both, f"frame {f}: {best[0]} points", (10, 24), 0, 0.7, (0, 0, 255), 2)
        pics.append(cv2.resize(both, (1280, int(both.shape[0] * 1280 / both.shape[1]))))
    os.makedirs(a.out, exist_ok=True)
    if pics:
        cv2.imwrite(os.path.join(a.out, "check_map.jpg"), np.vstack(pics), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(f"Saved {a.out}/check_map.jpg: photo on the left, map on the right.")

    def agree(rows):
        """The largest group of photos that give nearly the same camera angle and field of view."""
        near = [[r for r in rows if abs((r[2] - s[2] + 180) % 360 - 180) < 6 and abs(r[3] - s[3]) < 6] for s in rows]
        return max(near, key=len) if near else []
    group, only_early = agree([r for r in found if r[0] < 300]), True
    if len(group) < 3:
        group, only_early = agree(found), False
    if len(group) < 3:
        print("\nNo three photos agree, so the camera values cannot be measured from this map. config.yaml was not changed.\n"
              "Please run  python3 run.py pack  and send sample_for_claude.zip.")
        return
    w = np.array([r[1] for r in group], float)
    z = np.sum(w * np.exp(1j * np.radians([r[2] for r in group])))
    mount, fov = np.degrees(np.angle(z)) % 360, float(np.average([r[3] for r in group], weights=w))
    print(f"\n{len(group)} of {len(frames)} photos agree:  mount_yaw_deg {mount:.1f} (was {cc['mount_yaw_deg']}),  hfov_deg {fov:.1f} (was {cc['hfov_deg']})")
    if not only_early:
        print("Note: some of these photos are from frame 300 or later, so they are not independent of the test run.")
    if a.no_save:
        return
    save_values(a.config, hfov_deg=f"{fov:.1f}", mount_yaw_deg=f"{mount:.1f}")
    print("Saved in config.yaml. Now run:  python3 fly.py")


def save_values(path, **values):
    import re
    text = open(path).read()
    for key, v in values.items():
        text = re.sub(rf"(?m)^(\s*{key}:\s*)\S+", rf"\g<1>{v}", text)
    open(path, "w").write(text)


def cmd_pack(cfg, a):
    import cv2
    import zipfile
    s0, s1 = map(int, a.frames.split("-")) if a.frames != DEFAULT_CAL else (331, 480)
    im = Images(cfg["data"]["images"], cfg["data"]["image_pattern"], Camera(cfg["camera"]))
    n = 0
    with zipfile.ZipFile("sample_for_claude.zip", "w") as z:
        for f in range(s0, s1 + 1):
            g = im(f)
            if g is not None:
                z.writestr(f"images/image_{f:04d}.jpg", cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
                n += 1
        z.write(a.config, "config.yaml")
        if os.path.exists(os.path.join(a.out, "track.csv")):
            z.write(os.path.join(a.out, "track.csv"), "track.csv")
    print(f"Saved sample_for_claude.zip: {n} grey photos, {os.path.getsize('sample_for_claude.zip')/1e6:.0f} MB")


DEFAULT_CAL = "212-299"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["inspect", "map", "run", "compare", "calibrate", "check", "pack"])
    p.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--out", default="out")
    p.add_argument("--no-satellite", action="store_true", help="run: VIO only")
    p.add_argument("--segments", help="compare: stretches such as 300-690,690-900,900-1380")
    p.add_argument("--frames", default=DEFAULT_CAL, help="calibrate: stretch to use")
    p.add_argument("--no-save", action="store_true", help="calibrate: do not write the result into config.yaml")
    p.add_argument("--zoom", type=int, default=18, help="map: tile zoom, 18 is about 0.5 m per pixel")
    p.add_argument("--matcher", choices=["loftr", "sift"], help="use this for both seeding and map matching")
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.start is not None:
        cfg["data"]["start"] = a.start
    if a.end is not None:
        cfg["data"]["end"] = a.end
    if a.matcher:
        cfg["tracker"]["seed"] = cfg["satellite"]["matcher"] = a.matcher
    {"inspect": cmd_inspect, "map": cmd_map, "run": cmd_run, "compare": cmd_compare, "calibrate": cmd_calibrate, "check": cmd_check, "pack": cmd_pack}[a.command](cfg, a)


if __name__ == "__main__":
    sys.exit(main())
