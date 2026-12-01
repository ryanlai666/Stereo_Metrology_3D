# Data

All data is public and is fetched by `bash scripts/download_data.sh` into `data/raw/` (gitignored).
That is about 0.45 GB of downloads and 0.97 GB once unpacked. SHA-256 checksums are written to
`data/raw/SHA256SUMS.txt`.

| Dataset | Files used | Download size | Used for | License / terms |
|---|---|---|---|---|
| OpenCV sample stereo chessboard set | `left01-14.jpg`, `right01-14.jpg` (no `*10`; 13 pairs, 640×480, 9×6 inner corners) from `opencv/opencv` `samples/data` | 0.7 MB | single-camera and stereo calibration, leave-one-out metrology | Apache-2.0 (OpenCV repository) |
| Middlebury MiddEval3 training set | `MiddEval3-data-{Q,H}.zip`, `MiddEval3-GT0-{Q,H}.zip` (15 pairs at quarter and half resolution, with GT disparity and non-occlusion masks) | 30 + 13 + 105 + 51 MB | disparity benchmark, depth metrology | Free for research; cite Scharstein et al., GCPR 2014 |
| Middlebury 2014 "imperfect" scenes | `Adirondack-imperfect.zip`, `Motorcycle-imperfect.zip`, `Piano-imperfect.zip` (2872×1984 and similar, with GT `disp0.pfm` and vertical disparity `disp0y.pfm`) | 73 + 71 + 66 MB | uncalibrated rectification, scored on dense GT correspondences | as above |
| Bundle Adjustment in the Large (BAL) | `problem-49-7776-pre` (Ladybug), `problem-21-11315-pre` (Trafalgar), `problem-16-22106-pre` (Dubrovnik) | 0.4 + 0.6 + 1.2 MB | bundle-adjustment benchmark | Research use; cite Agarwal et al., ECCV 2010 |

URLs:
- https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/left01.jpg (and siblings)
- https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip (and `-GT0-Q`, `-data-H`, `-GT0-H`)
- https://vision.middlebury.edu/stereo/data/scenes2014/zip/Adirondack-imperfect.zip (and the Motorcycle and Piano zips)
- https://grail.cs.washington.edu/projects/bal/data/ladybug/problem-49-7776-pre.txt.bz2 (and the trafalgar and dubrovnik files)

The square size of the OpenCV chessboard is not published. All lengths measured on that rig are therefore
expressed in **board squares**. Every Middlebury length is in **mm**, taken from each scene's `calib.txt`.

Sign convention (checked against SIFT matches): for the imperfect scenes, the pixel `(x, y)` in `im0` matches
`(x - disp0, y + disp0y)` in `im1`.

## SHA-256 of the archives

```
d5e6dc86f318e549e4e0884a77752bf00c1c9a466938fb3993b75e678849d2cc  middlebury/Adirondack-imperfect.zip
28191d1fc5d9bd9f85abb5b802563dd6c830a7ecd73949e88517a81d03d0ca32  middlebury/Motorcycle-imperfect.zip
bddf35c1a1d9b097949a82c0353a598bd2448355a748b012c6f094f63bbc3b92  middlebury/Piano-imperfect.zip
a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09  middlebury/MiddEval3-data-Q.zip
489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45  middlebury/MiddEval3-GT0-Q.zip
2fc24f494a1e62066d0519cf86b759f344fc7bf0f49785632b582763fb0770a8  middlebury/MiddEval3-data-H.zip
c6537f6ee9debcf2a2ec605e69950b5feecb3c5df369f313bb22761acf74025c  middlebury/MiddEval3-GT0-H.zip
1ccb15701a92a8ad909d30860a0108cd3f2d7916c1ecf2851e59a6198b9de6b0  bal/problem-49-7776-pre.txt.bz2
4a4ed35e334af9a60661bf83f1e86842e772f22a967113932456c5ebcf40e5e6  bal/problem-21-11315-pre.txt.bz2
0d695947deb3fc3026e5434a904151b18fe8e60c0176e430dcb5e7a3da039ca5  bal/problem-16-22106-pre.txt.bz2
```

## Citations

- D. Scharstein, H. Hirschmüller, Y. Kitajima, G. Krathwohl, N. Nešić, X. Wang, P. Westling. *High-resolution
  stereo datasets with subpixel-accurate ground truth.* GCPR 2014.
- S. Agarwal, N. Snavely, S. M. Seitz, R. Szeliski. *Bundle Adjustment in the Large.* ECCV 2010.
