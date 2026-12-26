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
