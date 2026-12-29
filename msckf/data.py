"""Loads the telemetry table, whatever its column names, and the images."""
import os
import re
import cv2
import numpy as np
import pandas as pd

ALIASES = {  # first match wins; names are compared in lower case without punctuation
    "frame": ["frame", "frameid", "imageindex", "index", "image", "imagefilename", "filename", "imagename", "file"],
    "time": ["timeunix", "hosttimeepoch", "time", "timestamp", "t", "times", "timesec", "capturetimewall", "imagetime", "telemetrytime",
             "timebootms", "timeus", "datetime", "utc", "timeutc", "timestamputc"],
    "lat": ["lat", "latitude", "gpslat", "gpslatitude"],
    "lon": ["lon", "lng", "longitude", "gpslon", "gpslongitude"],
    "alt": ["relativealt", "relalt", "altrel", "altituderelative", "altrelative", "relativealtm", "agl", "altagl", "altitude",
            "alt", "altm", "altitudem"],
    "baro": ["baroalt", "baro", "baroaltitude", "altbaro", "barometricaltitude", "vfrhudalt", "vfralt", "alt",
             "altitude"],
    "roll": ["roll", "rollrad", "rolldeg"],
    "pitch": ["pitch", "pitchrad", "pitchdeg"],
    "heading": ["yaw", "heading", "compass", "hdg", "headingdeg", "yawdeg", "yawrad", "localheading"],
    "rollspeed": ["rollspeed", "rollrate", "p", "gyrox", "imugyrox"],
    "pitchspeed": ["pitchspeed", "pitchrate", "q", "gyroy", "imugyroy"],
    "yawspeed": ["yawspeed", "yawrate", "r", "gyroz", "imugyroz"],
    "airspeed": ["airspeed", "tas", "ias", "airspeedms", "vfrhudairspeed", "trueairspeed"],
    "pressure": ["abspressurehpa", "pressabs", "abspressure", "pressurehpa", "pressure"],
    "pitot": ["pressdiffhpa", "pressdiff", "diffpressure", "differentialpressure"],
    "groundspeed": ["groundspeed", "gpsspeed", "groundspeedms"],
}
# Column order of images_telemetry.csv when it has no header row (checked against telemetry_raw.csv and GPS motion).
HEADERLESS = ("image time_unix utc time_boot_ms roll pitch yaw rollspeed pitchspeed yawspeed altitude abs_pressure_hpa "
              "press_diff_hpa baro_temp_c groundspeed airspeed heading throttle climb lat lon gps_alt_m relative_alt_m "
              "age_a age_b age_c age_d").split()
REQUIRED = ["frame", "time", "lat", "lon", "alt", "roll", "pitch", "heading", "pitchspeed", "yawspeed", "airspeed"]


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def find_columns(df, override=None):
    names = {_norm(c): c for c in reversed(list(df.columns))}
    found = {}
    for key, options in ALIASES.items():
        found[key] = next((names[o] for o in options if o in names), None)
    for k, v in (override or {}).items():
        if k not in ALIASES:
            raise SystemExit(f"config data.columns: unknown field '{k}'. Use one of {', '.join(ALIASES)}")
        if v not in df.columns:
            raise SystemExit(f"config data.columns: there is no column '{v}' in the telemetry file")
        found[k] = v
    return found


def _frame_numbers(col):
    if pd.api.types.is_numeric_dtype(col):
        return col.astype(float)
    return col.astype(str).str.extract(r"(\d+)(?!.*\d)")[0].astype(float)


def _seconds(col):
    if pd.api.types.is_numeric_dtype(col):
        t = col.astype(float)
        step = np.nanmedian(np.diff(t.to_numpy()))
        for scale in (1.0, 1e3, 1e6, 1e9):  # s, ms, us, ns
            if step / scale < 5:
                return (t - t.iloc[0]) / scale
        return t - t.iloc[0]
    t = pd.to_datetime(col, format="mixed", utc=True)
    return (t - t.iloc[0]).dt.total_seconds()


def _radians(x, limit):
    x = x.astype(float)
    return np.radians(x) if np.nanpercentile(np.abs(x), 99.5) > limit else x


def _read_csv(path):
    """Reads a log with or without a header row."""
    first = pd.read_csv(path, header=None, nrows=1).iloc[0].astype(str)
    if first.str.fullmatch(r"[-+0-9.eE]+").sum() < 3:     # words: a normal header
        return pd.read_csv(path)
    if len(first) != len(HEADERLESS):
        raise SystemExit(f"{path} has no header row and {len(first)} columns; expected {len(HEADERLESS)}.\n"
                         "Add a first line with the column names.")
    return pd.read_csv(path, header=None, names=HEADERLESS)


def load_raw_log(path):
    """telemetry_raw.csv: attitude and gyro at a higher rate. Skips broken or glued lines."""
    with open(path) as f:
        head = f.readline().strip().split(",")
        rows = [r for r in (ln.rstrip("\n").split(",") for ln in f) if len(r) == len(head)]
    d = pd.DataFrame(rows, columns=head)
    need = ["host_time_epoch", "time_boot_ms", "roll", "pitch", "yaw", "pitchspeed", "yawspeed"]
    if any(c not in head for c in need):
        raise SystemExit(f"{path} should have the columns {', '.join(need)}")
    gps = [c for c in ("lat", "lon", "age_gps_s") if c in head]
    d = d[need + gps].apply(pd.to_numeric, errors="coerce").dropna(subset=need)
    return d.sort_values("host_time_epoch").reset_index(drop=True)


def _use_raw(d, raw, unix, boot_ms, delay, known):
    """Replace the per-image attitude, which can be up to a second old, with the raw log at the picture's time."""
    clock = np.median((unix - boot_ms / 1e3)[known])               # the log can hold several autopilots: keep ours
    q = raw[np.abs(raw.host_time_epoch - raw.time_boot_ms / 1e3 - clock) < 3]
    q = q[(q.host_time_epoch > unix.min() - 5) & (q.host_time_epoch < unix.max() + 5)]
    q = q.drop_duplicates("time_boot_ms").sort_values("time_boot_ms")
    if len(q) < 1.2 * len(d):
        print("note: the raw log does not cover this stretch, so per-image attitude is used")
        return d
    boot = q.time_boot_ms.to_numpy() / 1e3
    lag = q.host_time_epoch.to_numpy() - boot
    late = np.percentile(lag[q.host_time_epoch.to_numpy() <= unix[known].max()], 2)      # only from before the start
    t = unix - delay - late                    # picture time on the autopilot's clock
    rate = (q.pitchspeed * np.sin(q.roll) + q.yawspeed * np.cos(q.roll)) / np.cos(q.pitch)
    rate = rate.to_numpy()
    turn = np.r_[0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(boot))]
    d["turn"] = np.interp(t, boot, turn)
    d["roll"] = np.interp(t, boot, np.unwrap(q.roll))
    d["pitch"] = np.interp(t, boot, q.pitch)
    d["heading"] = np.interp(t, boot, np.unwrap(q.yaw))
    if "age_gps_s" in q:                                  # positions are often repeats: put each fix at its true time
        g = q[(q.lat.abs() > 1) & q.age_gps_s.notna()]
        g = g[(g.lat.diff() != 0) | (g.lon.diff() != 0)]
        tg = g.host_time_epoch.to_numpy() - g.age_gps_s.to_numpy() - late
        o = np.argsort(tg)
        if len(g) > 10:
            d["lat"], d["lon"] = np.interp(t, tg[o], g.lat.to_numpy()[o]), np.interp(t, tg[o], g.lon.to_numpy()[o])
    return d


def load_telemetry(cfg, need=True, delay=None):
    """cfg: the `data` section. Returns the table, the columns used and the file as read."""
    path, override = cfg["telemetry"], cfg.get("columns")
    if not os.path.exists(path):
        raise SystemExit(f"Telemetry file not found: {path}")
    raw = _read_csv(path)
    cols = find_columns(raw, override)
    missing = [k for k in REQUIRED if cols[k] is None]
    if missing and need:
        raise SystemExit("Could not find these telemetry columns: " + ", ".join(missing)
                         + "\nThe file has: " + ", ".join(map(str, raw.columns))
                         + "\nName them in config.yaml, for example:  columns: {airspeed: my_airspeed_column}")
    if missing:
        return None, cols, raw
    d = pd.DataFrame({"frame": _frame_numbers(raw[cols["frame"]])})
    keep = d.frame.notna()
    raw, d = raw[keep], d[keep]
    d["t"] = _seconds(raw[cols["time"]])
    for k in ("lat", "lon", "alt", "airspeed"):
        d[k] = raw[cols[k]].astype(float)
    if d.lat.abs().max() > 90:  # MAVLink integers
        d["lat"] /= 1e7
        d["lon"] /= 1e7
    if d.alt.abs().median() > 20000:  # millimetres
        d["alt"] /= 1e3
    if cols["pressure"]:                                  # height from air pressure: no GPS in it
        p = raw[cols["pressure"]].astype(float)
        on_ground = (d.alt.abs() < 2) & (d.t <= d.t[d.alt > 20].min() if (d.alt > 20).any() else True)
        p0 = cfg.get("ground_pressure_hpa") or (p[on_ground].median() if on_ground.any() else None)
        d["baro"] = 29.27 * (273.15 + cfg.get("ground_temp_c", 27.0)) * np.log((p0 or p.iloc[0]) / p)
        d.attrs["height_known"] = p0 is not None
    else:
        d["baro"] = raw[cols["baro"]].astype(float) if cols["baro"] else d.alt
        d.attrs["height_known"] = False
    if d.baro.abs().median() > 20000:
        d["baro"] /= 1e3
    d["roll"], d["pitch"] = (_radians(raw[cols[k]], 3.2) for k in ("roll", "pitch"))
    h = raw[cols["heading"]].astype(float)
    d["heading"] = np.radians(h / 100) if h.abs().max() > 1000 else _radians(h, 6.4)
    for k in ("pitchspeed", "yawspeed"):
        d[k] = _radians(raw[cols[k]], 4.0)
    d["yawrate"] = (d.pitchspeed * np.sin(d.roll) + d.yawspeed * np.cos(d.roll)) / np.cos(d.pitch)
    d["turn"] = np.r_[0, np.cumsum(0.5 * (d.yawrate.to_numpy()[1:] + d.yawrate.to_numpy()[:-1]) * np.diff(d.t))]
    if cols["groundspeed"]:
        d["groundspeed"] = raw[cols["groundspeed"]].astype(float)
    delay = cfg.get("image_delay_s", 0.0) if delay is None else delay
    known = (d.frame < cfg.get("known_until", 300)).to_numpy()    # rows that exist when the run starts
    if known.sum() < 20:
        known = np.arange(len(d)) < max(20, known.sum())
    rp = cfg.get("raw_log")
    if rp and os.path.exists(rp) and {"time_unix", "time_boot_ms"} <= set(raw.columns):
        d = _use_raw(d, load_raw_log(rp), raw.time_unix.to_numpy(float), raw.time_boot_ms.to_numpy(float), delay, known)
    d.attrs["pitot"] = None if not cols["pitot"] else bool(raw[cols["pitot"]].astype(float).abs().max() > 0)
    speed = cfg.get("speed", "airspeed")
    if speed != "airspeed":
        d["airspeed"] = np.nan if speed == "auto" else float(speed)
    elif d.attrs["pitot"] is False:
        print("warning: the pitot pressure is always zero, so this airspeed is computed by the autopilot from GPS.\n"
              "         Set data.speed to a cruise speed in m/s for a GPS-free result.")
    attrs = dict(d.attrs)
    d["frame"] = d.frame.astype(int)
    d = d.drop_duplicates("frame").sort_values("frame").set_index("frame")
    used = ["t", "lat", "lon", "alt", "baro", "roll", "pitch", "heading", "turn", "airspeed"]
    gaps = d[[c for c in used if not (c == "airspeed" and speed == "auto")]].isna().any(axis=1)
    if gaps.any():
        print(f"warning: dropping {int(gaps.sum())} telemetry rows with empty values")
        d = d[~gaps]
    d.attrs = attrs
    return d, cols, raw


def speed_before(tel, start, given):
    """Cruise speed. `auto` = the average logged speed before the start, so nothing from the test flight is used."""
    if given != "auto":
        return float(given)
    v = tel.loc[start - 90:start - 1, "groundspeed"]
    if len(v) < 30:
        raise SystemExit("Not enough rows before the start to measure the cruise speed. Set data.speed to a number.")
    return round(float(v.mean()), 1)


class ColourFix:
    """Removes what stays the same in every photo: the pink cast, dark corners, and marks on the lens.

    The ground changes from photo to photo and the camera's own faults do not, so averaging many photos shows the faults.
    Each colour is then divided by its own fault picture, which also balances the colours."""

    def __init__(self, photos):
        logs = np.array([np.log(np.maximum(p.astype(np.float32), 0) + 4) for p in photos])
        logs -= np.median(logs, axis=(1, 2), keepdims=True)              # ignore exposure changes
        h, w = logs.shape[1:3]
        mean = np.median(logs, axis=0)
        cast = cv2.GaussianBlur(cv2.resize(mean, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), w / 60)
        cast = cv2.resize(cast, (w, h), interpolation=cv2.INTER_CUBIC)
        fine = np.array([g - cv2.GaussianBlur(g, (0, 0), 6) for g in logs])
        m, se = fine.mean(0), fine.std(0) / np.sqrt(len(photos)) + 1e-4
        marks = np.where(np.abs(m) > 3 * se, m, 0)                       # keep only marks that are clearly real
        self.gain = np.exp(-(cast - cast.mean((0, 1)) + marks))
        level = np.array([np.exp(np.median(np.log(p.astype(np.float32) + 4), axis=(0, 1))) for p in photos])
        self.balance = 110 / np.median(level, axis=0)
        self.cast_strength = float(np.exp(np.ptp(cast, axis=(0, 1)).max()) - 1)
        self.marked = float((np.abs(marks).max(-1) > 0.01).mean())

    def colour(self, img):
        return np.clip((img.astype(np.float32) + 4) * self.gain * self.balance - 4, 0, 255).astype(np.uint8)

    def __call__(self, img):
        """Green only: plants glow pink in near-infrared, which spoils red and blue but hardly touches green."""
        return np.ascontiguousarray(self.colour(img)[:, :, 1])


def look_like_map(green, map_levels):
    """From run_loftr_sat.py (green-clahe-match): give the photo the map's brightness levels, then boost local contrast."""
    h = np.bincount(green.ravel(), minlength=256).astype(float)
    lut = np.interp(np.cumsum(h) / h.sum(), map_levels, np.arange(256))
    return clahe(lut[green].astype(np.uint8))


def clahe(g):
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)


class Images:
    learned = {}                                          # one colour fix per photo folder

    def __init__(self, folder, pattern, camera):
        self.folder, self.pattern, self.cam, self.fix = folder, pattern, camera, None

    def path(self, frame):
        return os.path.join(self.folder, self.pattern.format(frame))

    def photo(self, frame):
        """Colour photo at the working size, or None."""
        img = cv2.imread(self.path(frame), cv2.IMREAD_COLOR)
        if img is None:
            return None
        h = int(round(img.shape[0] * self.cam.width / img.shape[1]))
        return cv2.resize(img, (self.cam.width, h), interpolation=cv2.INTER_AREA)

    def _learn(self):
        key = (self.folder, self.cam.width, self.cam.colour_frames)
        if key not in self.learned:
            self._measure()
            self.learned[key] = self.fix
        self.fix = self.learned[key]

    def _measure(self):
        lo, hi = self.cam.colour_frames
        have = [f for f in range(lo, hi + 1) if os.path.exists(self.path(f))]
        if len(have) < 30:
            have = [f for f in range(0, hi + 1) if os.path.exists(self.path(f))]        # never a photo from the test itself
        photos = [p for p in (self.photo(have[i]) for i in np.unique(np.linspace(0, len(have) - 1, min(60, len(have))).astype(int)))
                  if p is not None] if have else []
        self.fix = False
        if len(photos) >= 15:
            self.fix = ColourFix(photos)
            print(f"  colour fix: learned from {len(photos)} photos; cast up to {100*self.fix.cast_strength:.0f}%, "
                  f"fixed marks on {100*self.fix.marked:.1f}% of the picture", flush=True)

    def __call__(self, frame):
        """Grey, colour-corrected picture at the working size, or None."""
        img = self.photo(frame)
        if img is None:
            return None
        if self.cam.colour_fix and self.fix is None:
            self._learn()
        if self.fix:
            return self.fix(img)
        return np.ascontiguousarray(img[:, :, 1]) if self.cam.colour_fix else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


class Camera:
    def __init__(self, cfg):
        self.width = int(cfg["work_width"])
        self.f = self.width / 2 / np.tan(np.radians(cfg["hfov_deg"]) / 2)
        self.height = None
        self.dist = np.array(cfg["distortion"], float)
        self.colour_fix = cfg.get("colour_fix", True)
        self.colour_frames = tuple(cfg.get("colour_frames", (212, 299)))

    def set_height(self, h):
        self.height = h
        self.K = np.array([[self.f, 0, self.width / 2], [0, self.f, h / 2], [0, 0, 1.0]])

    def to_rays(self, px):
        """Pixels to undistorted x/z, y/z."""
        return cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)

    def to_pixels(self, xy):
        xyz = np.column_stack([xy, np.ones(len(xy))])
        return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.K, self.dist)[0].reshape(-1, 2)
