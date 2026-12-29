"""Rotations and local coordinates. World frame: x east, y north, z up. Body: x nose, y right, z down."""
import numpy as np

NED2ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_so3(w):
    t = np.linalg.norm(w)
    K = skew(w)
    if t < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + np.sin(t) / t * K + (1 - np.cos(t)) / t**2 * K @ K


def body_to_world(roll, pitch, yaw):
    """Angles in radians, aviation convention (yaw clockwise from north)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return NED2ENU @ Rz @ Ry @ Rx


def heading_of(R):
    """Nose direction, radians clockwise from north."""
    return np.arctan2(R[0, 0], R[1, 0])


def cam_to_body(mount_yaw):
    """Downward camera. Image-up points `mount_yaw` radians clockwise from the nose."""
    up = np.array([np.cos(mount_yaw), np.sin(mount_yaw), 0])
    right = np.array([-np.sin(mount_yaw), np.cos(mount_yaw), 0])
    return np.column_stack([right, -up, [0, 0, 1.0]])


class LocalFrame:
    """Latitude/longitude to metres east/north of a start point (WGS84, good over a few km)."""

    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        a, e2, s = 6378137.0, 6.69437999014e-3, np.sin(np.radians(lat0))
        w = np.sqrt(1 - e2 * s * s)
        self.kn = np.radians(1) * a * (1 - e2) / w**3
        self.ke = np.radians(1) * a / w * np.cos(np.radians(lat0))

    def to_en(self, lat, lon):
        return (np.asarray(lon) - self.lon0) * self.ke, (np.asarray(lat) - self.lat0) * self.kn

    def to_latlon(self, e, n):
        return self.lat0 + np.asarray(n) / self.kn, self.lon0 + np.asarray(e) / self.ke
