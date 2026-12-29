"""The satellite map: loading it, viewing it from the drone's guessed pose, and downloading it."""
import math
import os
import urllib.request
import cv2
import numpy as np
import yaml
from .data import clahe, look_like_map

ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


class SatMap:
    def __init__(self, image, bounds, frame, green=True, move=(0, 0)):
        for p in (image, bounds):
            if not os.path.exists(p):
                raise SystemExit(f"Satellite map file not found: {p}\nMake it with:  python3 run.py map")
        rgb = cv2.imread(image, cv2.IMREAD_COLOR)
        self.green, self.levels = green, None
        if green:                                         # same treatment as the photos
            g = np.ascontiguousarray(rgb[:, :, 1])
            h = np.bincount(g.ravel(), minlength=256).astype(float)
            self.levels = np.cumsum(h) / h.sum()
            self.img = np.maximum(clahe(g), 1)
        else:
            self.img = np.maximum(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), 1)
        b = yaml.safe_load(open(bounds))
        self.e0, self.n0 = frame.to_en(b["north"], b["west"])
        e1, n1 = frame.to_en(b["south"], b["east"])
        shift = move                # metres east, north
        self.e0, e1, self.n0, n1 = self.e0 + shift[0], e1 + shift[0], self.n0 + shift[1], n1 + shift[1]
        self.mx, self.my = (e1 - self.e0) / self.img.shape[1], (self.n0 - n1) / self.img.shape[0]

    def to_en(self, px):
        return np.column_stack([self.e0 + px[:, 0] * self.mx, self.n0 - px[:, 1] * self.my])

    def to_px(self, en):
        return np.column_stack([(en[:, 0] - self.e0) / self.mx, (self.n0 - en[:, 1]) / self.my])

    def view(self, flt, cam, margin, size, scale=1.0):
        """Map warped to what the camera should see, `margin` times wider. scale 1 keeps the photo's metres per pixel."""
        a = margin * np.array(size) / (2 * cam.f * size[0] / cam.width)
        w, h = (int(round(v * margin * scale / 8)) * 8 for v in size)
        rays = np.array([[-a[0], -a[1]], [a[0], -a[1]], [a[0], a[1]], [-a[0], a[1]]])
        X = [flt.ground_point(flt.R, flt.p, z) for z in rays]
        if any(x is None for x in X):
            return None, None
        m = self.to_px(np.array(X)[:, :2] - flt.shift)
        H, W = self.img.shape
        if (np.abs(m) > 1e6).any() or m[:, 0].max() < 0 or m[:, 1].max() < 0 or m[:, 0].min() > W or m[:, 1].min() > H:
            return None, None
        T = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(m))
        out = cv2.warpPerspective(self.img, T, (w, h), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
        return (None, None) if (out > 0).mean() < 0.6 else (out, T)


def make_pair(img, sat, flt, cam, margin):
    """The photo and the expected map view, both cleaned the same way and at the same metres per pixel."""
    if sat.green:
        img = look_like_map(img, sat.levels)
    w = 512
    h = int(round(img.shape[0] * w / img.shape[1] / 8)) * 8
    scale = min(1.0, 832 / (w * margin))
    view, T = sat.view(flt, cam, margin, (w, h), scale)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), view, T, scale


def match_satellite(img, sat, flt, cam, matcher, cfg, tally=None):
    """One map match. Returns a dict for the filter, or None if it is not good enough. tally counts the reasons."""
    from .matcher import magsac_homography

    def no(why):
        if tally is not None:
            tally[why] = tally.get(why, 0) + 1
    half = flt.p[2] * cam.width / (2 * cam.f)              # look wider when the position is less certain
    margin = min(cfg["margin"] + 2 * flt.position_sigma() / half, 2.5)
    small, view, T, scale = make_pair(img, sat, flt, cam, margin)
    h, w = small.shape
    if view is None:
        return no("outside the map")
    a, b, conf = matcher(small, view)
    M, m = magsac_homography(a, b, cfg.get("magsac_px", 6.0))
    if tally is not None:
        tally["_raw"], tally["_inliers"] = tally.get("_raw", []) + [len(a)], tally.get("_inliers", []) + [int(m.sum())]
    if M is None or m.sum() < cfg["min_inliers"]:
        return no("too few matching points")
    # The map is already turned and scaled to the expected view, so a true match is nearly a pure shift.
    J = cv2.perspectiveTransform(np.float64([[[w/2, h/2], [w/2 + 50, h/2], [w/2, h/2 + 50]]]), M)[0]
    ux, uy = (J[1] - J[0]) / 50 / scale, (J[2] - J[0]) / 50 / scale
    turn = abs(math.degrees(math.atan2(ux[1], ux[0])))
    size = math.sqrt(abs(ux[0] * uy[1] - ux[1] * uy[0]))
    if turn > 15 or not 0.75 < size < 1.33 or ux[0] * uy[1] - ux[1] * uy[0] < 0:
        return no("wrong rotation or size")
    ratio = m.mean()
    a, b, conf = a[m], b[m], conf[m]
    if cv2.contourArea(cv2.convexHull(np.float32(a))) / (w * h) < 0.05:
        return no("points bunched in one corner")
    pick, seen = [], set()
    for i in np.argsort(-conf):                           # best 40, spread over the picture
        k = (int(a[i, 0]) // 64, int(a[i, 1]) // 64)
        if k not in seen:
            seen.add(k)
            pick.append(i)
        if len(pick) == 40:
            break
    a, b, conf = a[pick], b[pick], conf[pick]
    mp = cv2.perspectiveTransform(np.float64(b).reshape(-1, 1, 2), T).reshape(-1, 2)
    full = np.array([img.shape[1] / w, img.shape[0] / h])
    quality = float(np.clip(conf.mean() * math.sqrt(ratio), 0.1, 1.0))
    if not cfg["use_confidence"]:
        conf, quality = np.full(len(conf), 0.6), 0.5
    return dict(rays=cam.to_rays(a * full), map_en=sat.to_en(mp), conf=np.clip(conf, 0.1, 1.0), quality=quality,
                inliers=int(m.sum()), ratio=float(ratio))


def download_map(lat, lon, out_png, out_yaml, zoom=18, pad_m=350, url=ESRI):
    """Download tiles covering the flight plus a border and stitch them into one north-up picture."""
    def tile(la, lo):
        n = 2**zoom
        return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
    dlat = pad_m / 111000
    dlon = dlat / math.cos(math.radians(np.mean(lat)))
    x0, y0 = (int(v) for v in tile(max(lat) + dlat, min(lon) - dlon))
    x1, y1 = (int(v) for v in tile(min(lat) - dlat, max(lon) + dlon))
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    if nx * ny > 1500:
        raise SystemExit(f"That area needs {nx * ny} tiles. Use a lower --zoom.")
    print(f"downloading {nx * ny} map tiles at zoom {zoom} ...")
    try:                                                  # Python from python.org on a Mac often lacks certificates
        import ssl
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    big, bad = np.zeros((ny * 256, nx * 256, 3), np.uint8), 0
    for j in range(ny):
        for i in range(nx):
            try:
                req = urllib.request.Request(url.format(z=zoom, x=x0 + i, y=y0 + j), headers={"User-Agent": "drone-msckf"})
                t = cv2.imdecode(np.frombuffer(urllib.request.urlopen(req, timeout=20, context=ctx).read(), np.uint8), cv2.IMREAD_COLOR)
                big[j*256:(j+1)*256, i*256:(i+1)*256] = t
            except Exception as e:
                bad += 1
                if bad == 1:
                    print("  first failed tile:", e)
    if bad > 0.1 * nx * ny:
        raise SystemExit(f"{bad} of {nx * ny} tiles failed, so the map was not saved. Check the connection or try --zoom 17.")

    def corner(x, y):
        n = 2**zoom
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))), x / n * 360 - 180
    north, west = corner(x0, y0)
    south, east = corner(x1 + 1, y1 + 1)
    for p in (out_png, out_yaml):                         # keep the first map
        old = os.path.splitext(p)[0] + "_old" + os.path.splitext(p)[1]
        if os.path.exists(p) and not os.path.exists(old):
            os.replace(p, old)
    cv2.imwrite(out_png, big)
    yaml.safe_dump(dict(north=north, south=south, west=west, east=east), open(out_yaml, "w"))
    print(f"saved {out_png} ({big.shape[1]} x {big.shape[0]} px) and {out_yaml}")
