"""MSCKF driven by gyro, airspeed and barometer, because this data set has no accelerometer.

World frame: x east, y north, z = height above flat ground (ground is z = 0).

Error state:
  0:3 attitude  3:6 position  6:9 wind (z = climb rate)  9:12 gyro bias  12 scale
  13 barometer offset  14:16 satellite-map shift  16 camera mount yaw  then 6 per saved pose (attitude, position)

True values, with th = attitude error and s = scale error:
  R = Exp(th) R_est      p = exp(s) Exp(th) p_est + dp      wind = exp(s) Exp(th) wind_est + dw
  airspeed factor = exp(s) factor_est                       the rest are simple sums

Why this form: a downward camera cannot see global heading, position, or scale (twice as high and twice as fast looks
the same). Here each of those is a fixed direction of the error state, so tracked points can never pretend to measure
them. With plain additive errors the filter slowly shrank the whole track. Scale comes from height, airspeed and the map.
"""
import numpy as np
from scipy.stats import chi2
from .geometry import skew, exp_so3, cam_to_body, body_to_world

TH, P_, W_, BG, SC, BO, MO, MY, CORE = 0, 3, 6, 9, 12, 13, 14, 16, 17
EZ = np.array([0, 0, 1.0])


class Clone:
    __slots__ = ("R", "p", "frame")

    def __init__(self, R, p, frame):
        self.R, self.p, self.frame = R.copy(), p.copy(), frame


class MSCKF:
    def __init__(self, cfg, cam_f, mount_yaw, R0, p0):
        d = np.radians
        self.c = cfg
        self.f = cam_f
        self.R, self.p = R0.copy(), np.array(p0, float)
        self.w, self.bg = np.zeros(3), np.zeros(3)
        self.scale, self.baro_offset, self.shift, self.mount = 1.0, 0.0, np.zeros(2), mount_yaw
        s = np.zeros(CORE)
        s[0:2], s[2] = d(cfg["tilt_sigma_deg"]), d(cfg["heading_sigma0_deg"])
        s[3:6] = 0.5, 0.5, 1.0
        s[6:9] = cfg["wind_sigma0"], cfg["wind_sigma0"], 1.0
        s[9:12] = d(cfg["gyro_bias_sigma_deg"])
        s[12], s[13], s[14:16], s[16] = 0.05, cfg["ground_sigma0"], cfg["map_shift_sigma"], d(cfg["mount_sigma_deg"])
        self.P = np.diag(s**2)
        T = np.eye(CORE)
        T[P_:P_ + 3, :3], T[P_:P_ + 3, SC], T[P_ + 2, BO] = skew(self.p), -self.p, -1
        self.P = T @ self.P @ T.T
        self.clones = []
        self.rejected_fixes = 0
        self.stats = dict(tracks_used=0, tracks_rejected=0, fixes_used=0, fixes_rejected=0)

    # ---------- prediction ----------
    @staticmethod
    def nose(R):
        x = R[:, 0]
        h = np.array([x[0], x[1], 0.0])
        n = np.linalg.norm(h)
        return x, h / n, n

    def propagate(self, dR, airspeed, dt):
        """dR: body rotation from the last frame to this one (gyro turn plus autopilot tilt)."""
        c, d = self.c, np.radians
        R0 = self.R
        R1 = R0 @ dR @ exp_so3(-self.bg * dt)
        x, h, n = self.nose(0.5 * (R0 + R1))    # nose direction half way through the step
        va = airspeed * self.scale
        p1 = self.p + (va * h + self.w) * dt
        F = np.eye(CORE)
        horiz = (np.eye(3) - np.outer(h, h)) @ np.diag([1, 1, 0.0])
        Dh = -horiz @ skew(x) / n               # how the nose direction moves with attitude
        Db = -horiz @ skew(0.5 * R1[:, 0]) / n  # gyro bias only turns the end of the step
        D = Dh + skew(h)                        # zero for a pure heading error
        F[TH:TH+3, BG:BG+3] = -R1 * dt
        F[P_:P_+3, TH:TH+3] = va * dt * D
        F[P_:P_+3, W_:W_+3] = np.eye(3) * dt
        F[P_:P_+3, BG:BG+3] = -(skew(p1) + va * dt * Db) @ R1 * dt
        F[W_:W_+3, BG:BG+3] = -skew(self.w) @ R1 * dt
        G = np.zeros((CORE, 3))                 # rotation noise, seen by attitude, position and wind
        G[TH:TH+3], G[P_:P_+3], G[W_:W_+3] = R1, skew(p1) @ R1, skew(self.w) @ R1
        a = np.exp(-dt / c["map_shift_time_s"])
        F[MO, MO] = F[MO+1, MO+1] = a
        Q = G @ G.T * d(c["rotation_sigma_deg"])**2
        for i, s in [(P_, c["airspeed_sigma"]), (P_+1, c["airspeed_sigma"]), (P_+2, 0.3), (W_, c["wind_walk"]),
                     (W_+1, c["wind_walk"]), (W_+2, 0.7), (BO, c["baro_walk"])]:
            Q[i, i] += s * s * dt
        for i in range(3):
            Q[BG+i, BG+i] += d(0.005)**2 * dt
        Q[MO, MO] = Q[MO+1, MO+1] = (1 - a * a) * c["map_shift_sigma"]**2
        P = self.P
        P[:CORE] = F @ P[:CORE]
        P[:, :CORE] = P[:, :CORE] @ F.T
        P[:CORE, :CORE] += Q
        self.P = 0.5 * (P + P.T)
        self.R, self.p, self.shift = R1, p1, self.shift * a

    def add_clone(self, frame):
        n = len(self.P)
        J = np.zeros((6, n))
        J[:3, :3], J[3:, 3:6] = np.eye(3), np.eye(3)
        JP = J @ self.P
        self.P = np.block([[self.P, JP.T], [JP, JP @ J.T]])
        self.clones.append(Clone(self.R, self.p, frame))

    def drop_clone(self, i):
        k = CORE + 6 * i
        keep = np.r_[0:k, k + 6:len(self.P)]
        self.P = self.P[np.ix_(keep, keep)]
        self.clones.pop(i)

    # ---------- update ----------
    def inject(self, d):
        E, g = exp_so3(d[:3]), np.exp(d[SC])
        self.R, self.p, self.w = E @ self.R, g * E @ self.p + d[3:6], g * E @ self.w + d[6:9]
        self.bg += d[9:12]
        self.scale *= g
        self.baro_offset += d[BO]
        self.shift = self.shift + d[MO:MO+2]
        self.mount += d[MY]
        for i, c in enumerate(self.clones):
            q = d[CORE + 6*i:CORE + 6*i + 6]
            E = exp_so3(q[:3])
            c.R, c.p = E @ c.R, g * E @ c.p + q[3:]

    def update(self, H, r, R=None):
        """Standard EKF update in Joseph form. R=None means the rows are already whitened."""
        if R is None:
            if len(r) > H.shape[1]:              # QR compression
                Q, T = np.linalg.qr(H)
                H, r = T, Q.T @ r
            R = np.eye(len(r))
        PH = self.P @ H.T
        K = np.linalg.solve(H @ PH + R, PH.T).T
        A = np.eye(len(self.P)) - K @ H
        P = A @ self.P @ A.T + K @ R @ K.T
        self.P = 0.5 * (P + P.T)
        self.inject(K @ r)

    def update_height(self, z):
        H = np.zeros((1, len(self.P)))
        H[0, :3], H[0, P_+2], H[0, SC], H[0, BO] = -skew(self.p)[2], 1, self.p[2], 1
        self.update(H, np.array([z - self.p[2] - self.baro_offset]), np.array([[self.c["baro_sigma"]**2]]))

    def update_tilt(self, R_meas):
        """Roll and pitch from the autopilot. Carries no heading information."""
        H = np.zeros((3, len(self.P)))
        H[:, :3] = self.R.T @ skew(EZ)
        self.update(H, (R_meas.T - self.R.T) @ EZ, np.eye(3) * np.radians(self.c["tilt_sigma_deg"])**2)

    # ---------- camera ----------
    def cam_R(self, R_body):
        return R_body @ cam_to_body(self.mount)

    def _project(self, Rb, p, X):
        """Predicted ray for world point X and its slopes: (z, d/dX, d/d(mount yaw))."""
        Rcw = self.cam_R(Rb).T
        v = X - p
        q = Rcw @ v
        if q[2] < 1.0:
            return None
        J = np.array([[1/q[2], 0, -q[0]/q[2]**2], [0, 1/q[2], -q[1]/q[2]**2]])
        JR = J @ Rcw
        return q[:2] / q[2], JR, JR @ skew(v) @ Rb[:, 2]

    def ground_point(self, Rb, p, ray):
        d = self.cam_R(Rb) @ np.array([ray[0], ray[1], 1.0])
        if d[2] > -0.1:
            return None
        return p - d * p[2] / d[2]

    def predict_rays(self, rays, clone, Rb, p):
        """Where rays seen from an old pose should appear from a new one, if the ground is flat."""
        out = np.full((len(rays), 2), np.nan)
        for i, z in enumerate(rays):
            X = self.ground_point(clone.R, clone.p, z)
            pr = None if X is None else self._project(Rb, p, X)
            if pr is not None:
                out[i] = pr[0]
        return out

    def track_system(self, obs):
        """One tracked point -> residual and slopes with the unknown 3D point projected out."""
        idx = {c.frame: i for i, c in enumerate(self.clones)}
        obs = [(idx[f], z) for f, z in obs if f in idx]
        M = len(obs)
        if M < 3:
            return None
        i0, z0 = obs[-1]
        X = self.ground_point(self.clones[i0].R, self.clones[i0].p, z0)
        if X is None:
            return None
        s, st = self.c["pixel_sigma"] / self.f, self.c["terrain_sigma"]
        for it in range(5):
            Hf, r, rows = np.zeros((2*M+1, 3)), np.zeros(2*M+1), []
            for j, (i, z) in enumerate(obs):
                pr = self._project(self.clones[i].R, self.clones[i].p, X)
                if pr is None:
                    return None
                r[2*j:2*j+2], Hf[2*j:2*j+2] = (z - pr[0]) / s, pr[1] / s
                rows.append(pr[2] / s)
            r[-1], Hf[-1, 2] = -X[2] / st, 1 / st     # the point lies near the ground
            if it < 4:
                X = X + np.linalg.lstsq(Hf, r, rcond=None)[0]
        H = np.zeros((2*M+1, len(self.P)))
        for j, (i, _) in enumerate(obs):
            a = CORE + 6*i
            H[2*j:2*j+2, a:a+3] = Hf[2*j:2*j+2] @ skew(X)
            H[2*j:2*j+2, a+3:a+6] = -Hf[2*j:2*j+2]
            H[2*j:2*j+2, MY] = rows[j]
        H[-1, SC] = X[2] / st
        Q, _ = np.linalg.qr(Hf, mode="complete")
        A = Q[:, 3:].T
        return A @ H, A @ r

    def update_tracks(self, tracks):
        """All finished tracks in one correction, after dropping any that disagree too strongly."""
        Hs, rs = [], []
        for obs in tracks:
            sys_ = self.track_system(obs)
            if sys_ is None:
                continue
            H, r = sys_
            S = H @ self.P @ H.T + np.eye(len(r))
            if r @ np.linalg.solve(S, r) > chi2.ppf(0.99, len(r)):
                self.stats["tracks_rejected"] += 1
                continue
            Hs.append(H)
            rs.append(r)
        if Hs:
            self.stats["tracks_used"] += len(Hs)
            self.update(np.vstack(Hs), np.concatenate(rs))

    # ---------- satellite ----------
    def update_satellite(self, rays, map_en, conf, quality, px_sigma, mode="points", clone=None):
        """rays: where the camera saw each point. map_en: its metres east/north on the map.
        conf: score per point (0..1). quality: score of the whole match."""
        # clone: the saved pose of the photo, for a match whose answer arrives after the drone has moved on
        R, p, at_R, at_p = (self.R, self.p, 0, P_) if clone is None else (self.clones[clone].R, self.clones[clone].p, CORE + 6*clone, CORE + 6*clone + 3)
        n, K = len(self.P), len(rays)
        H, Hc, r = np.zeros((2*K, n)), np.zeros((2*K, 2)), np.zeros(2*K)
        for j in range(K):
            X = np.array([map_en[j, 0] + self.shift[0], map_en[j, 1] + self.shift[1], 0.0])
            pr = self._project(R, p, X)
            if pr is None:
                return False
            z, JX, jm = pr
            Rj = JX @ np.diag([0.25, 0.25, self.c["terrain_sigma"]**2]) @ JX.T + np.eye(2) * (px_sigma / conf[j])**2
            Li = np.linalg.inv(np.linalg.cholesky(Rj))
            s = slice(2*j, 2*j+2)
            r[s] = Li @ (rays[j] - z)
            H[s, at_R:at_R+3], H[s, at_p:at_p+3] = Li @ JX @ skew(X), -Li @ JX
            H[s, MO:MO+2], H[s, SC], H[s, MY] = Li @ JX[:, :2], -Li @ JX @ p, Li @ jm
            Hc[s] = Li @ JX[:, :2]
        sw = self.c["sat_match_sigma"] / quality          # error shared by the whole match, metres
        HH = Hc.T @ Hc
        G = np.linalg.solve(HH, Hc.T)
        u, GH_ = G @ r, G @ H
        Su = GH_ @ self.P @ GH_.T + np.eye(2) * sw**2 + np.linalg.inv(HH)
        d2 = u @ np.linalg.solve(Su, u)
        if d2 > 13.8:                                     # 99.9% gate, with re-lock after 3 misses in a row
            self.rejected_fixes += 1
            self.stats["fixes_rejected"] += 1
            if self.rejected_fixes < 3:
                return False
            sw *= np.sqrt(d2) / 2
        else:
            self.rejected_fixes = 0
        self.stats["fixes_used"] += 1
        if mode == "position":
            self.update(GH_, u, np.eye(2) * sw**2 + np.linalg.inv(HH))
            return True
        L = np.linalg.cholesky(np.eye(2*K) + sw**2 * Hc @ Hc.T)
        self.update(np.linalg.solve(L, H), np.linalg.solve(L, r))
        return True

    def turn_about_here(self, a):
        """Turn the whole estimate (heading, wind, saved poses) about the current position, and be less sure of the heading."""
        E, p = exp_so3(np.array([0, 0, a])), self.p.copy()
        g = np.zeros(len(self.P))
        g[TH+2] = 1
        g[P_:P_+3] = skew(p) @ EZ
        for i, c in enumerate(self.clones):
            c.R, c.p = E @ c.R, p + E @ (c.p - p)
            g[CORE + 6*i + 2], g[CORE + 6*i + 3:CORE + 6*i + 6] = 1, skew(p) @ EZ
        self.R, self.w = E @ self.R, E @ self.w
        self.P += np.outer(g, g) * np.radians(5.0)**2
        self.P[MY, MY] += np.radians(3.0)**2

    def slide(self, move, sigma):
        """Move the whole estimate sideways and be less sure of where it is."""
        for ax in (0, 1):
            g = np.zeros(len(self.P))
            g[P_ + ax] = 1
            for i, c in enumerate(self.clones):
                g[CORE + 6*i + 3 + ax] = 1
                c.p = c.p + np.eye(3)[ax] * move[ax]
            self.p = self.p + np.eye(3)[ax] * move[ax]
            self.P += np.outer(g, g) * sigma**2

    def position_sigma(self):
        J = np.zeros((2, CORE))
        J[:, :3], J[0, 3], J[1, 4], J[:, SC] = -skew(self.p)[:2], 1, 1, self.p[:2]
        return float(np.sqrt(np.trace(J @ self.P[:CORE, :CORE] @ J.T)))
