# Checkerboard grasp fit

The visual attachment is estimated independently from the calibration results. For each Checkerboard capture, `fit_board.py` detects the native 2K ChArUco corners and fits a pose using that frame’s intrinsics. A robust average combines the poses in the viewer TCP frame, `inv(T_base_tcp) @ T_base_camera_true @ T_camera_board`. The print center is used for the positional residuals below (the exported origin remains the pattern’s upper-left corner).

No sustained shift across adjacent observations was confirmed, so the released streams use one grasp per placement rather than step-specific overrides. Short-lived excursions include up to 15.3 mm at placement 12 (step 2 only), and 10.9 mm at placement 20. These residuals include ground-truth and capture/model alignment error and are not a direct measure of slipping. For placement 21 only one frame yielded usable corners, so in-run spread cannot be measured. The five fallback poses copy the closest numbered placement with a fit, preferring the earlier placement in a tie. These are display approximations.

| Placement | Views fit | Median center / angle | Max center / angle | Fallback from |
|---|---:|---:|---:|---:|
| 1 | 9 | 4.2 mm / 0.5° | 4.9 mm / 0.9° | — |
| 2 | 0 | — | — | 1 |
| 3 | 9 | 2.2 mm / 0.5° | 4.9 mm / 1.0° | — |
| 4 | 0 | — | — | 3 |
| 5 | 8 | 2.8 mm / 0.5° | 5.3 mm / 0.8° | — |
| 6 | 9 | 4.0 mm / 0.4° | 5.9 mm / 0.8° | — |
| 7 | 5 | 3.6 mm / 0.8° | 4.7 mm / 1.9° | — |
| 8 | 8 | 4.8 mm / 0.4° | 8.3 mm / 0.9° | — |
| 9 | 0 | — | — | 8 |
| 10 | 8 | 2.7 mm / 0.6° | 4.7 mm / 1.2° | — |
| 11 | 5 | 2.8 mm / 0.6° | 9.9 mm / 1.1° | — |
| 12 | 9 | 4.8 mm / 0.5° | 15.3 mm / 2.0° | — |
| 13 | 0 | — | — | 12 |
| 14 | 4 | 1.2 mm / 0.3° | 2.1 mm / 0.7° | — |
| 15 | 9 | 3.4 mm / 0.6° | 6.8 mm / 0.8° | — |
| 16 | 8 | 2.7 mm / 0.6° | 4.5 mm / 0.8° | — |
| 17 | 5 | 3.5 mm / 0.9° | 5.9 mm / 1.4° | — |
| 18 | 9 | 3.9 mm / 0.5° | 6.3 mm / 1.0° | — |
| 19 | 9 | 2.5 mm / 0.3° | 6.3 mm / 0.7° | — |
| 20 | 7 | 7.7 mm / 0.9° | 10.9 mm / 1.5° | — |
| 21 | 1 | — | — | — |
| 22 | 7 | 2.7 mm / 0.4° | 5.2 mm / 1.0° | — |
| 23 | 6 | 3.5 mm / 0.8° | 4.0 mm / 1.0° | — |
| 24 | 0 | — | — | 23 |
| 25 | 9 | 3.4 mm / 0.5° | 9.0 mm / 0.8° | — |
