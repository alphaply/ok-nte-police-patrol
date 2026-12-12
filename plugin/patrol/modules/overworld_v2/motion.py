import cv2
import numpy as np

from ..overworld.overworld_field import cone_bearing, cone_ring, minimap


def cone_change(before, after):
    a, b = [cone_ring(minimap(frame)) for frame in (before, after)]
    background = np.minimum(a, b)
    old, new = cone_bearing(a, background), cone_bearing(b, background)
    if old is not None and new is not None:
        return round((new - old + 180) % 360 - 180, 2)


def walking_expansion(before, after):
    """Estimate outward motion on both road shoulders, masking the avatar and fixed HUD."""
    gray = [cv2.cvtColor(cv2.resize(f, (768, 432)), cv2.COLOR_BGR2GRAY) for f in (before, after)]
    detector = cv2.SIFT_create(nfeatures=2200, contrastThreshold=0.018)
    mask = np.zeros_like(gray[0])
    mask[85:340, 50:696] = 255
    mask[141:340, 323:447] = mask[:125, :115] = 0
    (a, da), (b, db) = [detector.detectAndCompute(f, mask) for f in gray]
    if da is None or db is None or len(db) < 2:
        return None
    pairs = [
        (a[m.queryIdx].pt, b[m.trainIdx].pt)
        for m, n in cv2.BFMatcher().knnMatch(da, db, k=2)
        if m.distance < 0.76 * n.distance
    ]
    if len(pairs) < 6:
        return None
    source, target = [np.ascontiguousarray(v) for v in np.float32(pairs).transpose(1, 0, 2)]
    affine, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=2.1)
    if affine is None:
        return None
    landmarks = source[inliers.ravel().astype(bool)]
    if len(landmarks) < 6 or len(np.unique(landmarks // 70, axis=0)) < 3 or np.ptp(landmarks[:, 0]) < 80:
        return None
    return round(float(np.linalg.norm(affine[0, :2]) - 1), 5)
