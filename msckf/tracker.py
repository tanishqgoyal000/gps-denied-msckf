"""LoFTR (or SIFT) picks points, KLT follows them, MAGSAC removes the bad ones."""
import cv2
import numpy as np
from .matcher import OrbMatcher, SiftMatcher, magsac_homography


class Track:
    __slots__ = ("obs", "px")

    def __init__(self, frame, ray, px):
        self.obs, self.px = [(frame, ray)], px


class Tracker:
    def __init__(self, cfg, cam, seeder):
        self.c, self.cam, self.seeder = cfg, cam, seeder
        self.light = cfg.get("seed") == "light"
        self.backup = OrbMatcher(2000) if self.light else SiftMatcher(2000)
        self.corners = cv2.SIFT_create(1500, contrastThreshold=0.01)
        w = int(cfg["klt_window"])
        self.lk = dict(winSize=(w, w), maxLevel=4, criteria=(3, 30, 0.01), minEigThreshold=1e-4)
        self.tracks, self.prev, self.prev_frame, self.since_seed = [], None, None, 10**9
        self.stats = dict(klt_frames=0, sift_rescues=0, seeds=0, stuck_points=0)

    def reset(self):
        done = [t.obs for t in self.tracks]
        self.tracks, self.prev = [], None
        return done

    def _klt(self, img, guess):
        p0 = np.float32([t.px for t in self.tracks]).reshape(-1, 1, 2)
        g = p0.reshape(-1, 2).copy()
        ok = np.isfinite(guess).all(1)
        g[ok] = guess[ok]
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.prev, img, p0, np.float32(g).reshape(-1, 1, 2).copy(),
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
        back, s2, _ = cv2.calcOpticalFlowPyrLK(img, self.prev, p1, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
        a, b = p0.reshape(-1, 2), p1.reshape(-1, 2)
        good = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm(a - back.reshape(-1, 2), axis=1) < 1.0)
        # Dirt on the lens, a landing leg or a text overlay stays put while the ground should be moving.
        move = np.linalg.norm(g - a, axis=1)
        stuck = good & (move > 5) & (np.linalg.norm(b - a, axis=1) < np.minimum(1.0, 0.2 * move))
        self.stats["stuck_points"] += int(stuck.sum())
        good &= ~stuck
        good &= self._same_patch(self.prev, img, a, b, good)
        good &= (b[:, 0] > 3) & (b[:, 1] > 3) & (b[:, 0] < img.shape[1] - 3) & (b[:, 1] < img.shape[0] - 3)
        keep = np.flatnonzero(good)
        _, m = magsac_homography(a[keep], b[keep], self.c["magsac_px"])
        return keep[m], b

    def _same_patch(self, A, B, a, b, todo, r=10):
        """On bare ground KLT can stay at the predicted spot and look fine. Require the little pictures to agree,
        and to agree clearly better than a neighbouring spot does."""
        out = np.zeros(len(a), bool)
        A, B = cv2.GaussianBlur(A, (0, 0), 1.5), cv2.GaussianBlur(B, (0, 0), 1.5)      # sensor noise is not texture
        size, big = (2*r + 1, 2*r + 1), (2*r + 9, 2*r + 9)
        for i in np.flatnonzero(todo):
            pa = cv2.getRectSubPix(A, size, tuple(map(float, a[i])))
            if pa.std() < 1:
                continue
            pb = cv2.getRectSubPix(B, big, tuple(map(float, b[i])))
            c = cv2.matchTemplate(pb, pa, cv2.TM_CCOEFF_NORMED)          # 9 x 9 offsets, ours in the middle
            y, x = np.unravel_index(c.argmax(), c.shape)
            out[i] = c[4, 4] > self.c.get("min_similarity", 0.5) and abs(x - 4) <= 2 and abs(y - 4) <= 2
        return out

    def _sharpen(self, img, pts):
        """Move each new point to the most distinctive spot within 10 px, and drop points on bare ground."""
        e = cv2.cornerMinEigenVal(cv2.GaussianBlur(img, (0, 0), 1.0), 7)
        floor, out, keep = 0.02 * np.percentile(e, 99), [], []
        for i, (x, y) in enumerate(np.asarray(pts)):
            x0, y0 = int(x) - 10, int(y) - 10
            if x0 < 5 or y0 < 5 or x0 + 26 > img.shape[1] or y0 + 26 > img.shape[0]:
                continue
            w = e[y0:y0+21, x0:x0+21]
            v, u = np.unravel_index(w.argmax(), w.shape)
            if w[v, u] > floor:
                out.append((x0 + u, y0 + v))
                keep.append(i)
        return np.array(out, float).reshape(-1, 2), keep

    def _add(self, img, frame, prev_pts, cur_pts):
        """New tracks, spread out and away from existing ones. prev_pts may be None."""
        cell = max(12, int(np.sqrt(img.size / self.c["max_points"]) * 0.7))
        taken = {(int(t.px[0]) // cell, int(t.px[1]) // cell) for t in self.tracks}
        for i, q in enumerate(cur_pts):
            if len(self.tracks) >= self.c["max_points"]:
                break
            k = (int(q[0]) // cell, int(q[1]) // cell)
            if k in taken:
                continue
            taken.add(k)
            t = Track(frame, self.cam.to_rays(q)[0], np.array(q, float))
            if prev_pts is not None:
                t.obs.insert(0, (self.prev_frame, self.cam.to_rays(prev_pts[i])[0]))
            self.tracks.append(t)

    def step(self, img, frame, predict):
        """predict(rays) -> expected rays in this frame, from the gyro and airspeed. Returns finished tracks."""
        done = []
        if self.prev is not None and self.tracks:
            guess = predict(np.array([t.obs[-1][1] for t in self.tracks]))
            ok = np.isfinite(guess).all(1)
            px = np.full_like(guess, np.nan)
            if ok.any():
                px[ok] = self.cam.to_pixels(guess[ok])
            keep, b = self._klt(img, px)
            rays = self.cam.to_rays(b)
            alive = set(keep.tolist())
            for i, t in enumerate(self.tracks):
                if i in alive:
                    t.px = b[i].astype(float)
                    t.obs.append((frame, rays[i]))
                else:
                    done.append(t.obs)
            self.tracks = [t for i, t in enumerate(self.tracks) if i in alive]
            self.stats["klt_frames"] += 1
        low = len(self.tracks) < self.c["min_points"]
        if self.prev is not None and low:                 # KLT lost the scene: match by fingerprint
            a, b, conf = self.backup(self.prev, img)
            far = np.linalg.norm(a - b, axis=1) > 1.0 if len(a) else np.zeros(0, bool)
            a, b, conf = a[far], b[far], conf[far]
            _, m = magsac_homography(a, b, self.c["magsac_px"])
            if m.sum() >= 20:
                o = np.argsort(-conf[m])
                self._add(img, frame, a[m][o], b[m][o])
                self.stats["sift_rescues"] += 1
        self.since_seed += 1
        need = len(self.tracks) < 0.7 * self.c["max_points"]
        if need and (self.since_seed >= self.c["seed_every"] or len(self.tracks) < self.c["min_points"]):
            self.since_seed = 0
            self.stats["seeds"] += 1
            if self.seeder is not None and self.prev is not None:
                a, b, conf = self.seeder(self.prev, img)
                _, m = magsac_homography(a, b, self.c["magsac_px"])
                o = np.argsort(-conf[m])
                self._add(img, frame, None, self._sharpen(img, b[m][o])[0])    # KLT measures them from here on
        if len(self.tracks) < 0.7 * self.c["max_points"] and (self.seeder is None or self.prev is None
                                                              or len(self.tracks) < self.c["min_points"]):
            if self.light:
                q = cv2.goodFeaturesToTrack(cv2.GaussianBlur(img, (0, 0), 1.0), 2 * self.c["max_points"], 0.01, 12)
                pts = [] if q is None else [tuple(map(float, z)) for z in q[:, 0]]
                self._add(img, frame, None, [z for z in pts if 5 < z[0] < img.shape[1]-5 and 5 < z[1] < img.shape[0]-5])
                self.prev, self.prev_frame = img, frame
                return done
            kp = sorted(self.corners.detect(img, None), key=lambda k: -k.response)
            self._add(img, frame, None, [k.pt for k in kp if 5 < k.pt[0] < img.shape[1]-5 and 5 < k.pt[1] < img.shape[0]-5])
        self.prev, self.prev_frame = img, frame
        return done

    def cut(self, oldest):
        """Hand over tracks that began at the pose about to be removed, and keep following the points."""
        out = []
        for t in self.tracks:
            if t.obs[0][0] <= oldest and len(t.obs) > 1:
                out.append(t.obs)
                t.obs = [t.obs[-1]]
        return out
