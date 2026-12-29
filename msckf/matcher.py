"""Matches two grey images. Both matchers return pixels in image 1, pixels in image 2 and a 0..1 score per match."""
import os
import cv2
import numpy as np


class SiftMatcher:
    name = "sift"

    def __init__(self, n=4000, ratio=0.8):
        self.sift, self.ratio = cv2.SIFT_create(n, contrastThreshold=0.01), ratio

    def __call__(self, a, b):
        ka, da = self.sift.detectAndCompute(a, None)
        kb, db = self.sift.detectAndCompute(b, None)
        none = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        if da is None or db is None or len(kb) < 2:
            return none
        good = [(m[0].queryIdx, m[0].trainIdx, 1 - m[0].distance / max(m[1].distance, 1e-6))
                for m in cv2.BFMatcher().knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        if not good:
            return none
        i, j, c = map(np.array, zip(*good))
        return (np.array([ka[k].pt for k in i]), np.array([kb[k].pt for k in j]), np.clip(0.4 + c, 0.1, 1.0))


class OrbMatcher:
    """Much lighter than SIFT, for small boards. Used to pick up the track again after KLT lost it."""
    name = "orb"

    def __init__(self, n=2000):
        self.orb = cv2.ORB_create(n, fastThreshold=7)

    def __call__(self, a, b):
        ka, da = self.orb.detectAndCompute(a, None)
        kb, db = self.orb.detectAndCompute(b, None)
        if da is None or db is None:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
        return (np.array([ka[i.queryIdx].pt for i in m]).reshape(-1, 2), np.array([kb[i.trainIdx].pt for i in m]).reshape(-1, 2),
                np.array([np.clip(1 - i.distance / 100, 0.1, 1) for i in m]))


class LoftrMatcher:
    """LoFTR from kornia. The first run downloads the outdoor weights (about 45 MB)."""
    name = "loftr"
    max_width = 840

    def __init__(self, device="auto", min_conf=0.2, pretrained="outdoor"):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch
            from kornia.feature import LoFTR
        except ImportError:
            raise SystemExit("LoFTR needs PyTorch and kornia:  pip3 install torch kornia\n"
                             "Or set the matcher and seed to 'sift' in config.yaml.")
        self.torch, self.min_conf = torch, min_conf
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
        self.check_mps = device == "auto" and not torch.cuda.is_available() and torch.backends.mps.is_available()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.net = LoFTR(pretrained=pretrained).eval().to(device)

    def _tensor(self, img):
        return self.torch.from_numpy(img.astype(np.float32) / 255)[None, None].to(self.device)

    def _run(self, a, b):
        with self.torch.inference_mode():
            out = self.net({"image0": self._tensor(a), "image1": self._tensor(b)})
        res = tuple(out[k].cpu().numpy() for k in ("keypoints0", "keypoints1", "confidence"))
        del out
        if self.device == "mps":                          # give memory back at once, or the whole laptop slows down
            self.torch.mps.empty_cache()
        return res

    def __call__(self, a, b):
        def fit(img):                                     # sides divisible by 8, and not too big
            s = 640 / img.shape[1] if img.shape[1] > self.max_width else 1.0
            w, h = (max(8, int(round(v * s / 8)) * 8) for v in (img.shape[1], img.shape[0]))
            return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), np.array([img.shape[1] / w, img.shape[0] / h])
        a, sa = fit(a)
        b, sb = fit(b)
        pa, pb, c = self._run(a, b)
        if self.check_mps:                                # a Mac's graphics chip can give wrong answers: compare once
            self.check_mps, fast = False, self.device
            self.net, self.device = self.net.to("cpu"), "cpu"
            ca, cb, cc = self._run(a, b)
            same = {tuple(np.round(np.r_[p, q] / 4).astype(int)) for p, q in zip(pa, pb)}
            hit = np.mean([tuple(np.round(np.r_[p, q] / 4).astype(int)) in same for p, q in zip(ca, cb)]) if len(ca) else 1.0
            if hit > 0.8 and abs(len(pa) - len(ca)) <= 0.2 * max(len(ca), 1):
                self.net, self.device = self.net.to(fast), fast
                print(f"  LoFTR: graphics chip agrees with the processor ({100*hit:.0f}%), using the graphics chip", flush=True)
            else:
                print(f"  LoFTR: graphics chip DISAGREES with the processor ({len(pa)} vs {len(ca)} matches), "
                      "using the processor (slower but right)", flush=True)
                pa, pb, c = ca, cb, cc
        ok = c >= self.min_conf
        return pa[ok] * sa, pb[ok] * sb, c[ok]


def make_matcher(name, device="auto"):
    if name == "sift":
        return SiftMatcher()
    if name == "loftr":
        return LoftrMatcher(device)
    raise SystemExit(f"Unknown matcher '{name}': use loftr or sift")


def magsac_homography(a, b, px):
    """Inlier mask of the one flat-ground motion that most matches agree on."""
    if len(a) < 8:
        return None, np.zeros(len(a), bool)
    H, m = cv2.findHomography(np.float64(a), np.float64(b), cv2.USAC_MAGSAC, px, maxIters=5000, confidence=0.999)
    return H, (np.zeros(len(a), bool) if m is None else m.ravel().astype(bool))
