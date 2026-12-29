"""Runs the whole system over a flight. GPS sets the start point and scores the result, nothing else."""
import time
import cv2
import numpy as np
import pandas as pd
from .data import Camera, Images
from .filter import MSCKF
from .geometry import LocalFrame, body_to_world, exp_so3, heading_of
from .matcher import make_matcher
from .satmap import SatMap, match_satellite
from .tracker import Tracker


def run(cfg, tel, vision=True, satellite=None, verbose=True, matchers=None, on_frame=None, wide_out=None, board=None):
    dc, sc = cfg["data"], dict(cfg["satellite"])
    use_sat = vision and (sc["enabled"] if satellite is None else satellite)
    frames = [f for f in tel.index if dc["start"] <= f <= dc["end"]]
    if len(frames) < 5:
        raise SystemExit(f"Only {len(frames)} telemetry rows between frames {dc['start']} and {dc['end']}")
    cam = Camera(cfg["camera"])
    images = Images(dc["images"], dc["image_pattern"], cam)
    T = tel.loc[frames]
    first = T.iloc[0]
    lf = LocalFrame(first.lat, first.lon)
    e, n = lf.to_en(T.lat.to_numpy(), T.lon.to_numpy())
    # Start point: from the config if given, otherwise the first GPS fix. GPS is not read again except for scoring.
    start = dc.get("start_position")
    e0, n0 = lf.to_en(*start) if start else (0.0, 0.0)
    if verbose:
        lat0, lon0 = start or (first.lat, first.lon)
        print(f"  start: frame {frames[0]} at {lat0:.6f}, {lon0:.6f} ({'config' if start else 'first GPS fix'}), "
              f"heading {np.degrees(first.heading) % 360:.0f} deg", flush=True)
    matchers = matchers if matchers is not None else {}

    def get(name):
        if name not in matchers:
            matchers[name] = make_matcher(name, cfg["device"])
        return matchers[name]
    sat = SatMap(sc["image"], sc["bounds"], lf, cfg["camera"].get("colour_fix", True), sc.get("move_m", (0, 0))) if use_sat else None
    sat_matcher = get(sc["matcher"]) if use_sat else None
    seed = cfg["tracker"]["seed"]
    trk = Tracker(cfg["tracker"], cam, None if seed in ("sift", "light") else get(seed)) if vision else None

    stab = cfg["camera"]["stabilised"]
    roll, pitch = (T.roll.to_numpy()*0, T.pitch.to_numpy()*0) if stab else (T.roll.to_numpy(), T.pitch.to_numpy())
    roll = roll + np.radians(cfg["camera"].get("roll_trim_deg", 0.0))       # camera not quite level on the drone
    pitch = pitch + np.radians(cfg["camera"].get("pitch_trim_deg", 0.0))
    t, turn, air = T.t.to_numpy(), T.turn.to_numpy(), T.airspeed.to_numpy()
    height = T.baro.to_numpy() if tel.attrs.get("height_known") else first.alt + T.baro.to_numpy() - first.baro
    if height[0] < 20:
        print(f"warning: the start altitude is {height[0]:.0f} m. It should be height above the ground.")
    if height[0] > 500:
        print(f"warning: the start altitude is {height[0]:.0f} m, which looks like height above sea level, not ground."
              "\n         Set data.columns.alt to a relative-altitude column.")
    yaw = first.heading                                  # compass, first frame only
    att = body_to_world(roll[0], pitch[0], yaw)
    flt = MSCKF(cfg["filter"], cam.f, np.radians(cfg["camera"]["mount_yaw_deg"]), att, [float(e0), float(n0), height[0]])
    wide = None
    if use_sat and sc.get("style") == "wide":
        from .wide import WideMap
        images(frames[0])                                 # learns the colour fix
        wide = WideMap(sc, sat, cam, images, sat_matcher, wide_out)
    if board is not None:                                 # a model of a slower computer (jetson_sim)
        wide.defer = True
        images.photo = board.wrap_photo(images.photo)
    waiting, last_try = None, 0
    rows, missing, tic, tally, last_tiny, repeats = [], 0, time.time(), {}, None, 0
    for k, f in enumerate(frames):
        dt = t[k] - t[k-1] if k else 0.0
        dropped = board is not None and board.begin(f, t[k], t[k+1] if k + 1 < len(frames) else np.inf)
        if k:
            yaw += turn[k] - turn[k-1]                   # gyro turn
            new = body_to_world(roll[k], pitch[k], yaw)
            flt.propagate(att.T @ new, 0.5 * (air[k] + air[k-1]), max(dt, 1e-3))
            att = new
        fix, npts = None, 0
        if waiting is not None and board.now() >= waiting[0]:                # a map match has come back
            _, frame, job, n_, q_ = waiting
            waiting = None
            i = next((i for i, c in enumerate(flt.clones) if c.frame == frame), None)
            ok_ = job is not None and i is not None and job(flt, i)
            if job is not None:
                fix = (n_, q_, bool(ok_))
                why = "used" if ok_ else "too late" if i is None else "disagrees with the track"
                tally[why] = tally.get(why, 0) + 1
        if vision:
            if k and dt > dc["max_gap_s"]:
                flt.update_tracks(trk.reset())
                while flt.clones:
                    flt.drop_clone(0)
            img = None if dropped else images(f)
            if img is not None:                           # the same picture saved twice says nothing new
                tiny = cv2.resize(img, (240, 135), interpolation=cv2.INTER_AREA).astype(float)
                if last_tiny is not None and np.abs(tiny - last_tiny).mean() < 0.6:
                    img, repeats = None, repeats + 1
                else:
                    last_tiny = tiny
            if img is None:
                missing += not dropped
            else:
                if cam.height != img.shape[0]:
                    cam.set_height(img.shape[0])
                flt.add_clone(f)
                last = next((c for c in flt.clones if c.frame == trk.prev_frame), None)
                done = trk.step(img, f, lambda z: flt.predict_rays(z, last, flt.R, flt.p) if last is not None else z)
                full = len(flt.clones) >= cfg["filter"]["window"]
                if full:
                    done += trk.cut(flt.clones[0].frame)
                done = sorted((o for o in done if len(o) >= 3), key=len, reverse=True)[:40]
                flt.update_tracks(done)
                if full:
                    flt.drop_clone(0)
                npts = len(trk.tracks)
        if k:
            flt.update_height(height[k])
            flt.update_tilt(body_to_world(roll[k], pitch[k], 0.0))
        every = 10 if wide is not None and wide.solved and wide.fails == 0 else sc["every"]
        if board is not None:
            board.end_tracking()
            if img is not None and waiting is None and k - last_try >= every and board.gpu_idle():
                last_try, wide.height, wide.job = k, height[k], None
                with board.job() as j:
                    n_, q_, _, why_ = wide.fix(images.photo(f), f, flt, cfg["filter"]["sat_pixel_sigma"] / (cam.f * 512 / cam.width))
                if j.gpu_calls:
                    waiting = (j.done, f, wide.job, n_, q_)
                if wide.job is None:
                    tally[why_] = tally.get(why_, 0) + 1
        elif use_sat and img is not None and k and k % every == 0:
            if wide is not None:
                wide.height = height[k]
                n_, q_, ok_, why_ = wide.fix(images.photo(f), f, flt, cfg["filter"]["sat_pixel_sigma"] / (cam.f * 512 / cam.width))
                fix = (n_, q_, ok_)
                tally[why_] = tally.get(why_, 0) + 1
        if use_sat and wide is None and img is not None and k and k % sc["every"] == 0:
            before, seen = flt.p[:2].copy(), dict(tally)
            m = match_satellite(img, sat, flt, cam, sat_matcher, sc, tally)
            if m is not None:
                px = cfg["filter"]["sat_pixel_sigma"] / (cam.f * 512 / cam.width)
                ok = flt.update_satellite(m["rays"], m["map_en"], m["conf"], m["quality"], px, sc["mode"])
                fix = (m["inliers"], m["quality"], ok)
            if verbose:
                was = np.hypot(before[0] - e[k], before[1] - n[k])
                if fix is None:
                    why = next((w for w in tally if w[0] != "_" and tally[w] != seen.get(w, 0)), "no match")
                    found = f" ({tally['_inliers'][-1]} of {tally['_raw'][-1]})" if "points" in why and "_raw" in tally else ""
                    print(f"  frame {f}: map NO  {why}{found}; error {was:.1f} m", flush=True)
                else:
                    now = np.hypot(flt.p[0] - e[k], flt.p[1] - n[k])
                    print(f"  frame {f}: map {'YES' if fix[2] else 'NO  disagrees with the track,'} {fix[0]} points, "
                          f"moved {np.hypot(*(flt.p[:2] - before)):.1f} m; error {was:.1f} -> {now:.1f} m", flush=True)
        rows.append(dict(frame=f, t=t[k], east=flt.p[0], north=flt.p[1], up=flt.p[2], gps_east=e[k], gps_north=n[k],
                         error=np.hypot(flt.p[0]-e[k], flt.p[1]-n[k]), claimed_sigma=flt.position_sigma(),
                         heading_deg=np.degrees(heading_of(flt.R)) % 360, wind_east=flt.w[0], wind_north=flt.w[1],
                         airspeed_scale=flt.scale, baro_offset=flt.baro_offset, mount_yaw_deg=np.degrees(flt.mount), points=npts,
                         sat_inliers=fix[0] if fix else 0, sat_quality=fix[1] if fix else np.nan,
                         sat_used=bool(fix and fix[2])))
        if on_frame is not None:
            on_frame(f, *lf.to_latlon(flt.p[0], flt.p[1]), rows[-1], tally)
        if verbose and k and k % 100 == 0:
            print(f"  frame {f}: error {rows[-1]['error']:.1f} m, {npts} points, "
                  f"{flt.stats['fixes_used']} map matches used, {(time.time()-tic)/k:.2f} s/frame", flush=True)
    if vision and missing == len(frames):
        raise SystemExit(f"No images could be read. The first one expected was: {images.path(frames[0])}")
    missing -= repeats
    if repeats:
        print(f"  note: {repeats} pictures were repeats of the one before, and were skipped")
    if missing:
        print(f"  note: {missing} of {len(frames)} images were missing")
    if wide is not None:
        tally.pop("_raw", None)
    elif use_sat and tally:
        raw, inl = tally.pop("_raw", [0]), tally.pop("_inliers", [0])
        print(f"  map: {len(raw)} tries, typically {np.median(raw):.0f} LoFTR/SIFT matches and {np.median(inl):.0f} that agree; "
              f"{flt.stats['fixes_used']} used, {flt.stats['fixes_rejected']} disagreed with the track"
              + "".join(f", {v} {k}" for k, v in tally.items()))
    out = pd.DataFrame(rows)
    out["lat"], out["lon"] = lf.to_latlon(out.east, out.north)
    stats = dict(flt.stats, **(trk.stats if trk else {}), missing_images=missing, repeated_images=repeats, seconds=time.time()-tic)
    return out, stats


def score(out):
    d = float(np.hypot(np.diff(out.gps_east), np.diff(out.gps_north)).sum())
    e = out.error.to_numpy()
    rmse = float(np.sqrt((e**2).mean()))
    return dict(rmse_m=rmse, median_m=float(np.median(e)), final_m=float(e[-1]), max_m=float(e.max()),
                rmse_pct=100*rmse/max(d, 1), final_pct=100*e[-1]/max(d, 1), distance_m=d)
