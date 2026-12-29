"""Map matching the way run_loftr_sat.py did it, driving the filter.

Each photo is laid flat on the ground, north up, at the map's own metres per pixel, using the filter's pose (so tilt is
removed too). LoFTR then compares it with a square of the untouched map that is wide enough to hold the true position.
Rotation is swept when a match fails, and a big correction needs two matches that agree with each other.
No GPS here: everything starts from the start point and the filter's own estimate.
"""
import os
import time
import cv2
import numpy as np
from .data import clahe, look_like_map

LOOKS = ("plain", "green", "flat")      # green = run_loftr_sat.py's green-clahe-match, flat = with lens marks removed, plain = grey


def _wrap(a):
    return (a + 180) % 360 - 180


def _pad(img, n):
    n = int(np.ceil(n / 8)) * 8
    out = np.zeros((n, n), np.uint8)
    out[:min(n, img.shape[0]), :min(n, img.shape[1])] = img[:n, :n]
    return out


class NoMap(Exception):
    pass


class WideMap:
    def __init__(self, cfg, sat, cam, images, matcher, out=None):
        self.c, self.sat, self.cam, self.images, self.matcher, self.out = cfg, sat, cam, images, matcher, out
        bgr = cv2.imread(cfg["image"], cv2.IMREAD_COLOR)
        g = np.ascontiguousarray(bgr[:, :, 1])
        self.levels = np.cumsum(np.bincount(g.ravel(), minlength=256)) / g.size
        self.maps = dict(green=clahe(g), plain=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        self.maps["flat"] = self.maps["green"]
        self.gsd = 0.5 * (sat.mx + sat.my)
        self.defer, self.job = False, None                # on a slow computer the filter is corrected later, see jetson_sim
        self.solved, self.votes, self.tries, self.height = False, [], 0, None
        self.recipe = None                                # (look, enlargement) that has worked
        self.pending, self.fails, self.travel, self.last_p, self.saved = None, 0, 0.0, None, 0
        self.turn_k, self.calls, self.calls_before = 0, 0, 0
        if out:
            os.makedirs(out, exist_ok=True)

    def look(self, photo, name):
        if name == "plain":
            return cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        g = np.ascontiguousarray(photo[:, :, 1])
        if name == "flat" and self.images.fix:
            g = self.images.fix(photo)
        return look_like_map(g, self.levels)

    def attempt(self, pic, look, flt, radius, k, turn=0.0, zoom=1.0, near=None):
        """One comparison. turn (deg) and zoom are guesses added to the camera angle and focal length."""
        limit = self.c.get("max_calls")                   # small boards: an answer that takes many tries comes too late to use
        if limit and self.calls - self.calls_before >= limit:
            return None
        cam, mount, f = self.cam, flt.mount, self.cam.f
        flt.mount = mount + np.radians(turn)
        cam.f = f * zoom
        cam.set_height(pic.shape[0])
        try:
            h, w = pic.shape
            X = [flt.ground_point(flt.R, flt.p, z) for z in cam.to_rays([[0, 0], [w, 0], [w, h], [0, h]])]
            if any(x is None for x in X):
                return None
            q = self.sat.to_px(np.array(X)[:, :2] - flt.shift)
            lo, hi = q.min(0), q.max(0)
            if (hi - lo).max() > 2500 or (hi - lo).min() < 40:
                return None
            r, side = radius / self.gsd, k
            room = side * 3 // 2                              # the map piece; both are padded to these sizes below
            k = min(side / (hi - lo).max(), room / ((hi - lo).max() + 2 * r), 1.7)
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32((q - lo) * k))
            size = tuple(int(np.ceil(v / 8)) * 8 for v in (hi - lo) * k)
            shrink = max(1.0, w / max(np.linalg.norm(q[1] - q[0]) * k, 1))
            if shrink > 1.5:                              # avoid speckle when the photo is much sharper than the map
                pic = cv2.GaussianBlur(pic, (0, 0), 0.4 * shrink)
            flat = cv2.warpPerspective(pic, H, size, flags=cv2.INTER_LINEAR)
            M = self.maps[look]
            x0, y0 = np.floor(np.maximum(lo - r, 0)).astype(int)
            x1, y1 = np.ceil(np.minimum(hi + r, [M.shape[1], M.shape[0]])).astype(int)
            if x1 - x0 < 60 or y1 - y0 < 60:
                return None
            tw, th = (int((v * k) // 8) * 8 for v in (x1 - x0, y1 - y0))
            tile = cv2.resize(M[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
            tk = np.array([tw / (x1 - x0), th / (y1 - y0)])
            self.calls += 1
            old = getattr(self.matcher, "max_width", None)        # the size is chosen here, so no second resize
            self.matcher.max_width = 1300
            try:
                a, b, conf = self.matcher(_pad(flat, side), _pad(tile, room))     # constant sizes: the graphics chip is
            finally:                                              # slow and memory-hungry with a new size every time
                self.matcher.max_width = old
            time.sleep(0.03)                                      # lets the laptop's screen and other apps have a turn
            if len(a) < 8:
                return dict(n=0, raw=len(a), flat=flat, tile=tile)
            back = cv2.perspectiveTransform(np.float64(a).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
            ok = (back > 4).all(1) & (back[:, 0] < w - 4) & (back[:, 1] < h - 4)       # not on the black border
            a, b, conf, back = a[ok], b[ok], conf[ok], back[ok]
            raw, best = len(a), None
            pm = b / tk + [x0, y0]                       # map pixels
            pg = a / k + lo                              # where the filter says the same points are
            close = np.ones(raw, bool) if near is None else np.linalg.norm(pm - pg, axis=1) < near / self.gsd
            for cmin in (0.5, 0.2):
                s = np.flatnonzero((conf >= cmin) & close)
                if len(s) < (8 if near is None else 6):
                    continue
                A, m = cv2.estimateAffinePartial2D(pg[s], pm[s], method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=5000)
                if A is not None and (best is None or m.sum() > 1.3 * best[1].size):
                    best = A, s[m.ravel().astype(bool)]
            if best is None:
                return dict(n=0, raw=raw, flat=flat, tile=tile)
            A, s = best
            Hm, m = cv2.findHomography(pg[s], pm[s], cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.999) if len(s) >= 8 else (None, None)
            if m is not None and m.sum() >= 0.6 * len(s):     # MAGSAC cleans what the rigid fit found
                s = s[m.ravel().astype(bool)]
            size_, rot = np.hypot(A[0, 0], A[1, 0]), np.degrees(np.arctan2(A[1, 0], A[0, 0]))
            here = self.sat.to_px((flt.p[:2] - flt.shift)[None])[0]
            move = A[:, :2] @ here + A[:, 2] - here
            hull = cv2.contourArea(cv2.convexHull(np.float32(back[s]))) / (w * h) if len(s) > 2 else 0
            good = 0.7 < size_ < 1.43 and abs(rot) < 40 and hull > 0.06
            if near is not None:                      # few points are enough when they agree with the filter in every way
                good = abs(size_ - 1) < 0.1 and abs(rot) < 6 and hull > 0.02
            return dict(n=len(s) if good else 0, raw=raw, ratio=len(s) / max(int(close.sum()), 1), turn=turn + rot, zoom=zoom / size_,
                        move=np.array([move[0] * self.sat.mx, -move[1] * self.sat.my]), px=back[s], map_en=self.sat.to_en(pm[s]),
                        conf=conf[s], flat=flat, tile=tile, a=a[s], b=b[s], look=look, k=side)
        finally:
            flt.mount, cam.f = mount, f
            cam.set_height(pic.shape[0])

    def search(self, photo, flt, radius, recipes, turns, zooms=(1.0,), enough=40):
        best = None
        pics = {}
        for zoom in zooms:
            for look, k in recipes:
                if look not in pics:
                    pics[look] = self.look(photo, look)
                for t in turns:
                    r = self.attempt(pics[look], look, flt, radius, k, t, zoom)
                    if r and (best is None or (r["n"], r["raw"]) > (best["n"], best["raw"])):
                        best = r
                    if best and best["n"] >= enough:
                        return best
        return best

    # ---------- camera angle and field of view, from the first level photos ----------
    SIZES = (480, 560)                                    # small on purpose: LoFTR's memory grows with the fourth power
    GIVE_UP = 30

    def solve_camera(self, photo, f, flt, radius):
        """Called on level photos until three of them give the same camera angle and field of view. Uses no GPS."""
        n, self.tries = self.tries, self.tries + 1
        if self.votes:                                            # something matched before: look there first
            v = self.votes[-1]
            turns, zooms = (float(v["turn"]),), (float(v["zoom"]),)
            recipes = [(v["look"], v["k"])] + [(l, self.SIZES[0]) for l in LOOKS if l != v["look"]]
        else:                                                     # quick guesses first, the whole circle every third time
            turns = ((0, 20, -20), (0, 20, -20), (180, 45, -45, 90, -90, 135, -135))[n % 3]
            zooms = ((1.0, 1.2, 0.85)[(n // 3 + n) % 3],)
            recipes = [(l, self.SIZES[(n // 3) % 2]) for l in (LOOKS if n % 3 < 2 else LOOKS[:1])]
        r = self.search(photo, flt, radius, recipes, turns, zooms)
        got = r is not None and r["n"] >= 14
        self.save(f, r, "start_ok" if got else "start_no")
        if not got:
            if n < 12 or n % 5 == 0:
                print(f"  looking for the map, frame {f}: best {r['n'] if r else 0} of {r['raw'] if r else 0} points agree"
                      f" (searched {radius:.0f} m around the estimate)", flush=True)
            if not self.votes and self.tries >= self.GIVE_UP:
                raise NoMap(f"Stopped at frame {f}: {self.tries} level photos were compared with the map and none matched.")
            if self.votes and n - self.votes[-1]["try"] > 3:
                self.votes.pop()
            return r["n"] if r else 0
        r["try"] = n
        r["f"] = self.cam.f * r["zoom"] * self.height / flt.p[2]
        self.votes.append(r)
        angle = (np.degrees(flt.mount) + r["turn"]) % 360
        fov = 2 * np.degrees(np.arctan(self.cam.width / 2 / r["f"]))
        print(f"  looking for the map, frame {f}: FOUND, {r['n']} of {r['raw']} points agree. camera angle {angle:.1f}, "
              f"field of view {fov:.1f}, track off by {np.linalg.norm(r['move']):.0f} m ({r['look']}, {r['k']})", flush=True)
        g = [v for v in self.votes if abs(_wrap(v["turn"] - r["turn"])) < 8 and abs(v["f"] / r["f"] - 1) < 0.1
             and np.linalg.norm(v["move"] - r["move"]) < 30]
        if len(g) >= 3 or (len(g) == 2 and min(v["n"] for v in g) >= 40):
            def lock(flt, clone=None):
                self._lock(g, r, f, flt, photo.shape[0])
                return True
            if self.defer:
                self.job = lock
            else:
                lock(flt)
        return r["n"]

    def _lock(self, g, r, f, flt, photo_height):
        if True:
            w = np.array([v["n"] for v in g], float)
            # The map gives metres per pixel. With the height from air pressure, that gives the focal length.
            self.cam.f = float(np.average([v["f"] for v in g], weights=w))
            self.cam.set_height(photo_height)
            turn = r["turn"] + np.average([_wrap(v["turn"] - r["turn"]) for v in g], weights=w)
            stats, xy = flt.stats, flt.p[:2] + r["move"]          # start the filter afresh here with the right camera
            flt.__init__(dict(flt.c, mount_sigma_deg=3.0, ground_sigma0=3.0), self.cam.f, flt.mount + np.radians(turn), flt.R, [*xy, self.height])
            flt.stats = stats
            flt.slide(np.zeros(2), 8.0)
            self.solved, self.recipe, self.fails, self.travel = True, (r["look"], r["k"]), 0, 10.0
            self.last_p = flt.p[:2].copy()
            print(f"  LOCKED on the map at frame {f}: camera angle {np.degrees(flt.mount) % 360:.1f}, field of view "
                  f"{2*np.degrees(np.arctan(self.cam.width/2/self.cam.f)):.1f}", flush=True)

    # ---------- during the flight ----------
    def fix(self, photo, f, flt, moved_px_sigma):
        """Returns (points, quality, used, note)."""
        self.calls_before = self.calls
        if self.last_p is not None:
            self.travel += np.linalg.norm(flt.p[:2] - self.last_p)
        self.last_p = flt.p[:2].copy()
        sigma = max(flt.position_sigma(), 0.12 * self.travel)     # the filter can be too sure of itself, so also use distance
        radius = float(np.clip(20 + 2 * sigma, 25, self.c.get("max_radius_m", 160)))
        tilt = np.degrees(np.arccos(np.clip(flt.R[2, 2] * -1 if flt.R[2, 2] < 0 else flt.R[2, 2], -1, 1)))
        if not self.solved:
            if tilt > 8:
                return 0, 0.0, False, "turning"
            n = self.solve_camera(photo, f, flt, float(np.clip(40 + sigma, 50, 160)))
            return n, 0.0, False, "looking for the map"
        every = [(l, k) for k in self.SIZES for l in LOOKS]
        first = [self.recipe] if self.recipe else every[:3]
        need = self.c.get("wide_min_inliers", 20)
        # Locked and recently confirmed: only believe points that land near where the filter expects them. Changed fields
        # give few matching points, but a handful that agree in place, turn and size is still a sure match.
        near = 10 + 1.5 * sigma
        if self.recipe is not None and near < 45:
            best = None
            for look, k in list(dict.fromkeys(first + every[:3])):
                t = self.attempt(self.look(photo, look), look, flt, near, k, near=near)
                if t and t["n"] >= (7 if self.c.get("few_points") else need) and (best is None or t["n"] > best["n"]):
                    best = t
                if best and best["n"] >= need:
                    break
            if best:
                q = float(np.clip(best["conf"].mean() * np.sqrt(best["ratio"]) * min(1, best["n"] / 20), 0.1, 1.0))
                return self.give(best, f, flt, q, moved_px_sigma, "ok" if best["n"] >= need else "few")
        r = self.search(photo, flt, radius, first, (0,))
        if (r is None or r["n"] < need) and self.fails:           # lost: sweep the rotation, one other recipe at a time
            other = every[self.turn_k % len(every)]
            self.turn_k += 1
            r2 = self.search(photo, flt, radius, list(dict.fromkeys(first[:1] + [other])), (0, 25, -25, 50, -50))
            if r2 and (r is None or r2["n"] > r["n"]):
                r = r2
        if r is None or r["n"] < 12:
            self.fails += 1
            self.save(f, r, "no")
            return (r["n"] if r else 0), 0.0, False, "no match"
        jump, turn = np.linalg.norm(r["move"]), r["turn"]
        strong = r["n"] >= need and r["ratio"] >= 0.2
        easy = strong and jump < 10 + 2.5 * sigma and abs(turn) < 12 and self.recipe is not None and self.fails < 4
        if not easy:                                              # surprising or weak: wait for a second one that agrees
            old, self.pending = self.pending, dict(move=r["move"].copy(), turn=turn, travel=self.travel, zoom=r["zoom"])
            agree = (old is not None and self.travel - old["travel"] < 150 and abs(_wrap(turn - old["turn"])) < 8
                     and abs(r["zoom"] / old["zoom"] - 1) < 0.12
                     and np.linalg.norm(r["move"] - old["move"]) < 10 + 0.15 * (self.travel - old["travel"]))
            if not agree:
                self.fails += 1
                self.save(f, r, "wait")
                return r["n"], 0.0, False, "waiting for a second match"
        q = float(np.clip(r["conf"].mean() * np.sqrt(r["ratio"]), 0.1, 1.0))
        return self.give(r, f, flt, q, moved_px_sigma, "ok", turn, jump)

    def give(self, r, f, flt, q, moved_px_sigma, tag, turn=0.0, jump=0.0):
        if self.defer:
            self.job = lambda flt, clone: self.apply(r, f, flt, q, moved_px_sigma, tag, turn, jump, clone)[2]
            return r["n"], q, False, "sent"
        return self.apply(r, f, flt, q, moved_px_sigma, tag, turn, jump)

    def apply(self, r, f, flt, q, moved_px_sigma, tag, turn=0.0, jump=0.0, clone=None):
        # nudge the filter to the right neighbourhood first, so that its correction is a small one
        if abs(turn) > 6:
            flt.turn_about_here(np.radians(-turn))
        if jump > 8:
            flt.slide(r["move"], jump / 2)
        order, pick, seen = np.argsort(-r["conf"]), [], set()
        cell = self.cam.width / 8
        for i in order:                                           # best 40, spread over the photo
            c = tuple((r["px"][i] // cell).astype(int))
            if c not in seen:
                seen.add(c)
                pick.append(i)
        for i in order:
            if len(pick) >= 40:
                break
            if i not in pick:
                pick.append(i)
        pick = pick[:40]
        ok = flt.update_satellite(self.cam.to_rays(r["px"][pick]), r["map_en"][pick], np.clip(r["conf"][pick], 0.1, 1), q, moved_px_sigma, clone=clone)
        if ok:
            self.recipe, self.pending, self.fails, self.travel = (r["look"], r["k"]), None, 0, 0.0
            self.last_p = flt.p[:2].copy()
        else:
            self.fails += 1
        self.save(f, r, tag if ok else "no")
        return r["n"], q, ok, "used" if ok else "disagrees with the track"

    def save(self, f, r, tag):
        """Photo laid on the ground (left) and the piece of map (right), with lines between agreeing points."""
        if not self.out or r is None or self.saved >= 400:
            return
        self.saved += 1
        a, b = r["flat"], r["tile"]
        hh = max(a.shape[0], b.shape[0])
        pad = [cv2.copyMakeBorder(i, 0, hh - i.shape[0], 0, 0, cv2.BORDER_CONSTANT) for i in (a, b)]
        both = cv2.cvtColor(np.hstack(pad), cv2.COLOR_GRAY2BGR)
        for u, v in list(zip(r.get("a", []), r.get("b", [])))[::max(1, r["n"] // 40)]:
            cv2.line(both, tuple(int(z) for z in u), (int(v[0]) + a.shape[1], int(v[1])), (0, 220, 255), 1)
        cv2.imwrite(os.path.join(self.out, f"{f:04d}_{tag}_{r['n']}of{r['raw']}.jpg"), both, [cv2.IMWRITE_JPEG_QUALITY, 85])
