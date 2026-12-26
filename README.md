# Panorama Stitching with a From-Scratch Homography Estimator

Normalised DLT and RANSAC written in NumPy, used to align and blend two overlapping photos. SIFT features and image warping come from OpenCV.

![demo](results/panorama_demo.png)

## Run
    pip install -r requirements.txt
    python stitch.py
    python stitch.py --left left.jpg --right right.jpg

## Experiment
30 random homographies per noise level on two sample images, compared with the known ground truth.

| noise sigma | method | median corner error (px) | success (<3 px) |
|---|---|---|---|
| 0 | least squares (no RANSAC) | 3.27 | 47% |
| 0 | our RANSAC | 0.10 | 100% |
| 0 | OpenCV RANSAC | 0.09 | 100% |
| 10 | least squares (no RANSAC) | 4.13 | 40% |
| 10 | our RANSAC | 0.11 | 100% |
| 10 | OpenCV RANSAC | 0.12 | 100% |
| 25 | least squares (no RANSAC) | 9.36 | 10% |
| 25 | our RANSAC | 0.17 | 100% |
| 25 | OpenCV RANSAC | 0.30 | 100% |

## Limitations
- The test warps are synthetic, so there is no parallax or lighting change
- The demo splits one image into two crops, which is an easy case
- A homography assumes a planar scene or a purely rotating camera
