#!/usr/bin/env python3
"""The whole system in one run:  python3 fly.py

Uses the GPS coordinate of the first frame and nothing else from GPS:
  colour fix -> LoFTR picks points -> KLT follows them -> MAGSAC cleans them -> MSCKF
  with gyro, air pressure and a cruise speed, corrected by LoFTR matches to the satellite map.

The GPS track is locked away in a separate table that only the error report reads.
"""
import argparse
import os
import numpy as np
from msckf.data import Camera, Images, load_telemetry, speed_before
from msckf.geometry import LocalFrame
from msckf.pipeline import run, score
from msckf.wide import NoMap
from run import HERE, load_config, plots


def pick(x, n):
    return [x[i] for i in np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int))] if x else []


def pack(a, cfg, im, done=False):
    """A small file with the comparison pictures and a few photos, for finding out why matches fail."""
    import glob
    import zipfile
    import cv2
    path = os.path.join(a.out, "send_to_claude.zip")
    with zipfile.ZipFile(path, "w") as z:
        for p in pick(sorted(glob.glob(os.path.join(a.out, "matches", "*.jpg"))), 50):
            z.write(p, "matches/" + os.path.basename(p))
        for f in pick(list(range(a.start, a.end + 1)), 50):
            img = im.photo(f)
            if img is not None:
                z.writestr(f"photos/image_{f:04d}.jpg", cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        for q in ("summary.txt", "every_50.csv", "track.csv", "track.png"):
            if done and os.path.exists(os.path.join(a.out, q)):
                z.write(os.path.join(a.out, q), q)
        al = os.path.join(os.path.dirname(os.path.abspath(a.config)), "align.yaml")
        if os.path.exists(al):
            z.write(al, "align.yaml")
        z.write(cfg["satellite"]["image"], "map.png")
        z.write(cfg["satellite"]["bounds"], "map.yaml")
        z.write(a.config, "config.yaml")
    print(f"Saved {path} ({os.path.getsize(path)/1e6:.0f} MB): attach it in the chat if the map was not found or the error is large.")


def main(wide=False, board=None, argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    p.add_argument("--start", type=int, default=300)
    p.add_argument("--end", type=int, default=1300)
    p.add_argument("--every", type=int, default=50, help="report every N frames")
    p.add_argument("--lat", type=float, help="start latitude (default: GPS at the start frame)")
    p.add_argument("--lon", type=float, help="start longitude")
    p.add_argument("--matcher", choices=["loftr", "sift"])
    if wide:
        p.add_argument("--speed", type=float, help="cruise speed in m/s (default: the average before the start)")
        p.add_argument("--few-points", action="store_true", help="also accept 7 to 19 map points that agree with the filter. This rule was made after "
                       "looking at photos from frame 520 on, so report it separately, never as the main result")
        p.add_argument("--seed", choices=["loftr", "sift", "light"], help="who finds new ground points. light = fast corners, "
                       "ORB as the rescue and at most 2 LoFTR calls per map match: for a small board")
        p.add_argument("--align", action="store_true", help="measure the camera's tilt from the photos before frame 300")
    p.add_argument("--out", default="out_fly2" if wide else "out_fly")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    cfg["data"].update(start=a.start, end=a.end, known_until=a.start)
    if wide:
        cfg["data"]["speed"] = a.speed or "auto"
        cfg["camera"]["colour_frames"] = [cfg["camera"].get("colour_frames", [212])[0], a.start - 1]
    if wide:
        try:
            os.nice(10)                                           # other apps go first
        except (AttributeError, OSError):
            pass
        al = os.path.join(os.path.dirname(os.path.abspath(a.config)), "align.yaml")
        if a.align:
            from msckf.align import align
            if a.matcher:
                cfg["satellite"]["matcher"] = a.matcher
            align(cfg, load_telemetry(cfg["data"])[0], 212, a.start - 1, al, os.path.join(a.out, "matches_align"))
            return
        if os.path.exists(al):
            import yaml
            v = yaml.safe_load(open(al))
            cfg["satellite"]["move_m"] = v.pop("map_shift_m")
            cfg["camera"].update(v)
            print(f"using align.yaml: camera tilt {v['roll_trim_deg']:.1f} roll, {v['pitch_trim_deg']:.1f} pitch")
        import yaml
        b = yaml.safe_load(open(cfg["satellite"]["bounds"]))
        print(f"map corners: north {b['north']:.6f}, west {b['west']:.6f}, south {b['south']:.6f}, east {b['east']:.6f}")
        cfg["satellite"].update(style="wide", every=5, few_points=a.few_points)
        cfg["filter"].update(heading_sigma0_deg=8.0, mount_sigma_deg=5.0)
    if a.matcher:
        cfg["tracker"]["seed"] = cfg["satellite"]["matcher"] = a.matcher
    if wide and a.seed:
        cfg["tracker"]["seed"] = a.seed
        if a.seed == "light":
            cfg["satellite"]["max_calls"] = 2
    if cfg["data"].get("speed", "airspeed") == "airspeed":
        raise SystemExit("data.speed is set to the logged airspeed, which comes from GPS in this log. Set a cruise speed, e.g. 11.0")
    tel = load_telemetry(cfg["data"])[0]
    if a.start not in tel.index:
        raise SystemExit(f"Frame {a.start} is not in the telemetry")
    if not tel.attrs.get("height_known"):
        raise SystemExit("Height needs air pressure: set data.ground_pressure_hpa")

    cfg["data"]["speed"] = tel["airspeed"] = speed_before(tel, a.start, cfg["data"]["speed"])
    truth = tel.loc[a.start:a.end, ["lat", "lon"]].copy()             # only for scoring
    lat0, lon0 = (a.lat, a.lon) if a.lat is not None and a.lon is not None else tuple(truth.iloc[0])
    blind = tel.drop(columns=[c for c in ("alt", "groundspeed") if c in tel])
    blind["lat"], blind["lon"] = np.nan, np.nan                       # the filter cannot see GPS
    blind.loc[a.start, ["lat", "lon"]] = lat0, lon0
    blind.attrs = tel.attrs
    lf = LocalFrame(lat0, lon0)

    im = Images(cfg["data"]["images"], cfg["data"]["image_pattern"], Camera(cfg["camera"]))
    if im(a.start) is None:
        raise SystemExit(f"Cannot read the first photo: {im.path(a.start)}")
    os.makedirs(a.out, exist_ok=True)
    if wide:                                                      # clear pictures from an earlier run
        import glob
        for q in glob.glob(os.path.join(a.out, "matches", "*.jpg")):
            os.remove(q)
    if im.fix:
        import cv2
        g = im.photo(a.start)
        cv2.imwrite(os.path.join(a.out, "colour_fix.jpg"), np.hstack([g, im.fix.colour(g)]))

    c = cfg["camera"]
    print(f"camera: field of view {c['hfov_deg']}, mounted at {c['mount_yaw_deg']} deg, photo delay {cfg['data'].get('image_delay_s', 0)} s"
          f" | cruise speed {cfg['data']['speed']} m/s | matcher {cfg['satellite']['matcher']}")
    print(f"\nSTART  frame {a.start}   {lat0:.6f}, {lon0:.6f}   GPS is not used after this\n")
    used, tried, errors = [0], [0], []

    def report(f, lat, lon, row, tally):
        used[0] += row["sat_used"]
        e, n = lf.to_en(truth.lat[f], truth.lon[f])
        errors.append(float(np.hypot(row["east"] - e, row["north"] - n)))
        if (f - a.start) % a.every == 0 or f == a.end:
            if f == a.start:
                print("frame | start position         | predicted position     | true position (GPS)    | error   | map matches")
            tried[0] = sum(tally.values()) if wide else len(tally.get("_raw", [])) + tally.get("outside the map", 0)
            print(f"{f:5d} | {lat0:.6f}, {lon0:.6f}   | {lat:.6f}, {lon:.6f}   | {truth.lat[f]:.6f}, {truth.lon[f]:.6f}   "
                  f"| {errors[-1]:5.1f} m | {used[0]} of {tried[0]}", flush=True)
    try:
        out, st = run(cfg, blind, verbose=False, on_frame=report, wide_out=os.path.join(a.out, "matches") if wide and board is None else None,
                      matchers=board.matchers(cfg) if board else None, board=board)
    except (NoMap, KeyboardInterrupt) as ex:
        if not wide:
            raise
        print("\n" + (str(ex) or "Stopped by you."))
        if board is None:
            pack(a, cfg, im)
        return
    e, n = lf.to_en(truth.lat.to_numpy(), truth.lon.to_numpy())
    out["gps_east"], out["gps_north"], out["error"] = e, n, errors
    out["true_lat"], out["true_lon"] = truth.lat.to_numpy(), truth.lon.to_numpy()
    out.to_csv(os.path.join(a.out, "track.csv"), index=False)
    out[(out.frame - a.start) % a.every == 0][["frame", "lat", "lon", "true_lat", "true_lon", "error"]].to_csv(
        os.path.join(a.out, "every_50.csv"), index=False)
    plots({"Predicted": out}, os.path.join(a.out, "track.png"))
    s = score(out)
    text = (f"Frames {a.start} to {a.end}, {s['distance_m']:.0f} m flown\n"
            f"Typical error (RMSE)  {s['rmse_m']:.1f} m ({s['rmse_pct']:.1f}% of distance)\n"
            f"Median error          {s['median_m']:.1f} m\nFinal error           {s['final_m']:.1f} m\n"
            f"Largest error         {s['max_m']:.1f} m\n" + "\n".join(f"{k:21s} {v:.0f}" for k, v in st.items()))
    open(os.path.join(a.out, "summary.txt"), "w").write(text + "\n")
    print("\n" + text + f"\n\nSaved in {a.out}: track.png, every_50.csv, track.csv, colour_fix.jpg, summary.txt" + (", and the matches folder" if wide else ""))
    if wide and board is None:
        pack(a, cfg, im, True)


if __name__ == "__main__":
    main()
