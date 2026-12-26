"""Homography estimation (normalised DLT + RANSAC, written in NumPy) and stitching.

python stitch.py                          # controlled experiment with known homography
python stitch.py --left a.jpg --right b.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage import data

OUT = Path("results")


def normalise(pts):
    """Hartley normalisation: zero mean, average distance sqrt(2)."""
    mean = pts.mean(0)
    s = np.sqrt(2) / (np.linalg.norm(pts - mean, axis=1).mean() + 1e-12)
    T = np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]])
    return pts * s - s * mean, T


def dlt(src, dst):
    a, Ta = normalise(src)
    b, Tb = normalise(dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    H = np.linalg.inv(Tb) @ H @ Ta
    return H / H[2, 2]


def project(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:]


def ransac(src, dst, thresh=3.0, iters=2000, seed=0):
    rng = np.random.default_rng(seed)
    best = np.zeros(len(src), bool)
    for _ in range(iters):
        idx = rng.choice(len(src), 4, replace=False)
        H = dlt(src[idx], dst[idx])
        with np.errstate(all="ignore"):
            inliers = np.linalg.norm(project(H, src) - dst, axis=1) < thresh
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 4:
        raise RuntimeError("RANSAC found no consistent homography")
    return dlt(src[best], dst[best]), best


def match(img1, img2, ratio=0.75):
    """SIFT keypoints with Lowe's ratio test."""
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(img1, None)
    k2, d2 = sift.detectAndCompute(img2, None)
    pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 4:
        raise RuntimeError("Not enough matches: images need more overlap or texture")
    return (np.float64([k1[m.queryIdx].pt for m in good]),
            np.float64([k2[m.trainIdx].pt for m in good]))


def stitch(left, right):
    """Warp `right` into the frame of `left`."""
    src, dst = match(right, left)
    H, _ = ransac(src, dst)
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]
    corners = np.vstack([project(H, np.float64([[0, 0], [w2, 0], [w2, h2], [0, h2]])),
                         [[0, 0], [w1, h1]]])
    lo, hi = np.floor(corners.min(0)), np.ceil(corners.max(0))
    size = (int(hi[0] - lo[0]), int(hi[1] - lo[1]))
    if max(size) > 4 * max(w1 + w2, h1 + h2):
        raise RuntimeError("Implausible homography; check image order and overlap")
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    total = np.zeros((size[1], size[0], 3))
    weight = np.zeros((size[1], size[0], 1))
    for img, M in ((left, T), (right, T @ H)):
        # feathering: weight grows with distance from the image border
        mask = np.zeros(img.shape[:2], np.uint8)
        mask[1:-1, 1:-1] = 1
        w = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        w = cv2.warpPerspective(w, M, size)[..., None]
        total += cv2.warpPerspective(img, M, size) * w
        weight += w
    return (total / np.maximum(weight, 1e-6)).astype(np.uint8)


def experiment(trials=30):
    """Corner error against a known random homography, with added image noise."""
    images = {n: cv2.cvtColor(getattr(data, n)(), cv2.COLOR_RGB2BGR)
              for n in ("astronaut", "immunohistochemistry")}
    rng = np.random.default_rng(42)
    lines = ["| noise sigma | method | median corner error (px) | success (<3 px) |", "|---|---|---|---|"]
    for sigma in (0, 10, 25):
        errors = {"least squares (no RANSAC)": [], "our RANSAC": [], "OpenCV RANSAC": []}
        for i in range(trials):
            img = list(images.values())[i % len(images)]
            h, w = img.shape[:2]
            c = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
            H_true = dlt(c, c + rng.uniform(-60, 60, c.shape))
            warped = cv2.warpPerspective(img, H_true, (w, h))
            warped = np.clip(warped + rng.normal(0, sigma, warped.shape), 0, 255).astype(np.uint8)
            src, dst = match(img, warped)
            estimates = {
                "least squares (no RANSAC)": dlt(src, dst),
                "our RANSAC": ransac(src, dst, seed=i)[0],
                "OpenCV RANSAC": cv2.findHomography(src, dst, cv2.RANSAC, 3.0)[0],
            }
            for name, H in estimates.items():
                errors[name].append(np.linalg.norm(project(H, c) - project(H_true, c), axis=1).mean())
        for name, e in errors.items():
            lines.append(f"| {sigma} | {name} | {np.median(e):.2f} | {np.mean(np.array(e) < 3):.0%} |")
    table = "\n".join(lines)
    (OUT / "metrics.md").write_text(table + "\n")
    print(table)
    img = images["astronaut"]
    pano = stitch(img[:, :320], img[:, 190:])
    cv2.imwrite(str(OUT / "panorama_demo.png"), pano)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left")
    ap.add_argument("--right")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.left and args.right:
        left, right = cv2.imread(args.left), cv2.imread(args.right)
        if left is None or right is None:
            raise SystemExit("Could not read input images")
        cv2.imwrite(str(OUT / "panorama.png"), stitch(left, right))
    else:
        experiment()


if __name__ == "__main__":
    main()
