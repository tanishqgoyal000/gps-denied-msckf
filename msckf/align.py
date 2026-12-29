"""One-time set-up: how the camera is tilted on the drone, and any small shift of the map. Uses GPS of the photos BEFORE
the test flight (frames 212 to 299) and nothing from frame 300 on. The drone turns in that part, which is what tells a
tilted camera (error turns with the drone) from a shifted map (error stays in one direction)."""
import numpy as np
import yaml
from scipy.optimize import least_squares
from .data import Camera, Images
from .filter import MSCKF
from .geometry import LocalFrame, body_to_world, cam_to_body
from .matcher import make_matcher
from .satmap import SatMap
from .wide import LOOKS, WideMap, _wrap


def align(cfg, tel, lo, hi, path, out):
    T = tel.loc[lo:hi]
    T = T[np.degrees(np.hypot(T.roll, T.pitch)) < 20]
    T = T.iloc[np.unique(np.linspace(0, len(T) - 1, min(24, len(T))).astype(int))]
    lf, cam = LocalFrame(T.lat.iloc[0], T.lon.iloc[0]), Camera(cfg["camera"])
    images = Images(cfg["data"]["images"], cfg["data"]["image_pattern"], cam)
    images(T.index[0])
    sc = cfg["satellite"]
    sat = SatMap(sc["image"], sc["bounds"], lf, True)
    wide = WideMap(sc, sat, cam, images, make_matcher(sc["matcher"], cfg["device"]), out)
    got, turn, zoom = [], 0.0, 1.0
    print(f"Comparing {len(T)} photos (frames {lo} to {hi}, before the test) with the map ...")
    for i, (f, x) in enumerate(T.iterrows()):
        photo = images.photo(f)
        if photo is None:
            continue
        cam.set_height(photo.shape[0])
        e, n = lf.to_en(x.lat, x.lon)
        flt = MSCKF(cfg["filter"], cam.f, np.radians(cfg["camera"]["mount_yaw_deg"]), body_to_world(x.roll, x.pitch, x.heading),
                    [float(e), float(n), x.baro])
        r = wide.search(photo, flt, 60, [(l, 480) for l in LOOKS], (turn,) if got else (0, 20, -20), (zoom,) if got else ((1.0, 1.15)[i % 2],))
        ok = r is not None and r["n"] >= 14
        wide.save(f, r, "align_ok" if ok else "align_no")
        print(f"  frame {f}: {r['n'] if r else 0} of {r['raw'] if r else 0} points agree"
              + (f", off by {np.linalg.norm(r['move']):.0f} m" if ok else ""), flush=True)
        if ok:
            got.append((f, x, float(e), float(n), r))
            turn, zoom = float(np.median([g[4]["turn"] for g in got])), float(np.median([g[4]["zoom"] for g in got]))
    near = [[g for g in got if abs(_wrap(g[4]["turn"] - h[4]["turn"])) < 10 and abs(g[4]["zoom"] / h[4]["zoom"] - 1) < 0.12] for h in got]
    got = max(near, key=len) if near else []
    if len(got) < 5:
        print(f"Only {len(got)} photos agree, 5 are needed. Nothing was changed; fly2.py still works without this step.")
        return False
    data = []
    for f, x, e, n, r in got:
        s = np.linspace(0, r["n"] - 1, min(40, r["n"])).astype(int)
        xy = (r["px"][s] - [cam.width / 2, cam.height / 2])       # focal length is a free value here
        data.append((x, e, n, xy, r["map_en"][s]))

    def miss(p, d):
        x, e, n, xy, m = d
        R = body_to_world(x.roll + p[0], x.pitch + p[1], x.heading) @ cam_to_body(p[2])
        v = np.column_stack([xy / p[3], np.ones(len(xy))]) @ R.T
        return np.array([e, n]) - v[:, :2] * (x.baro / v[:, 2:]) - m - p[4:6] * 100

    def cost(p):                                                  # metres / 4, plus weak starting beliefs
        r = [miss(p, d).ravel() / 4 / np.sqrt(d[3].shape[0] / 4) for d in data]
        return np.concatenate(r + [p[:2] / np.radians(8), p[4:6] * 100 / 10])
    p = np.array([0, 0, np.radians(cfg["camera"]["mount_yaw_deg"] + turn), cam.f * zoom, 0, 0])
    for _ in range(3):
        scale = np.array([0.05, 0.05, 0.05, 50, 0.1, 0.1])
        fit = least_squares(cost, p, x_scale=scale, loss="soft_l1")
        p = fit.x
        good = [d for d in data if np.median(np.linalg.norm(miss(p, d), axis=1)) < 12]
        if len(good) < 5 or len(good) == len(data):
            break
        data = good
    left = [np.median(np.linalg.norm(miss(p, d), axis=1)) for d in data]
    sd = np.sqrt(np.diag(np.linalg.inv(fit.jac.T @ fit.jac)))
    fov = 2 * np.degrees(np.arctan(cam.width / 2 / p[3]))
    v = dict(roll_trim_deg=float(np.degrees(p[0])), pitch_trim_deg=float(np.degrees(p[1])), mount_yaw_deg=float(np.degrees(p[2]) % 360),
             hfov_deg=float(fov), map_shift_m=[float(a * 100) for a in p[4:6]])
    print(f"\n{len(data)} photos used, typical miss {np.median(left):.1f} m")
    print(f"  camera tilted on the drone: {v['roll_trim_deg']:.1f} deg in roll (+/- {np.degrees(sd[0]):.1f}), {v['pitch_trim_deg']:.1f} deg in pitch (+/- {np.degrees(sd[1]):.1f})")
    print(f"  camera angle {v['mount_yaw_deg']:.1f}, field of view {fov:.1f}")
    print(f"  map shift: {v['map_shift_m'][0]:.1f} m east, {v['map_shift_m'][1]:.1f} m north")
    if np.median(left) > 8 or max(np.degrees(sd[:2])) > 3 or max(abs(p[:2])) > np.radians(20):
        print("Not consistent enough, so nothing was saved.")
        return False
    yaml.safe_dump(v, open(path, "w"))
    print(f"Saved in {path}. fly2.py will use it.")
    return True
