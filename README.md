<div align="center">

# Face Landmark Tracker

**Video-based facial geometry extraction with OpenCV DNN, Facemark LBF and temporal smoothing.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.2-013243?logo=numpy&logoColor=white)
![Landmarks](https://img.shields.io/badge/Landmarks-68-159A9C)
![Inference](https://img.shields.io/badge/Inference-CPU-lightgrey)

[Architecture](#architecture) · [Quick start](#quick-start) · [Recorded output](#recorded-output) · [Configuration](#configuration) · [Technical article](https://dev.to/ertugrulmutlu/-face-landmarks-detection-opencv-dnn-facemark-440d)

</div>

A local computer-vision pipeline that detects a face in a video, estimates 68 facial landmarks, stabilizes their coordinates over time, and exports an annotated video and optional structured CSV. It is an offline single-face geometry extraction prototype, not face recognition or identity tracking.

## At a glance

| Component | Implementation |
| --- | --- |
| Face detection | OpenCV DNN, SSD-style Caffe detector, 300 × 300 input, CPU |
| Landmark estimation | OpenCV Facemark LBF, 68 two-dimensional points |
| Face selection | Largest detected bounding box; 1.25× padded region |
| Temporal smoothing | Exponential moving average (EMA), previous-frame weight 0.7 |
| Frame skipping | Hold last successful landmarks between detection frames |
| Output | Annotated video and optional 137-column CSV |
| Input | Local video file, including the archived example |

## Architecture

```mermaid
flowchart LR
    A[Video frames] --> B[SSD face detection]
    B --> C[Largest face and padded ROI]
    C --> D[Facemark LBF]
    D --> E[68 x 2 landmark array]
    E --> F[EMA smoothing]
    F --> G[Landmark overlay]
    G --> H[Annotated video]
    F --> I[Optional CSV]
    F --> J[Last valid landmarks]
    J -->|Skipped frames| G
```

Each detected face is represented by 17 jaw points, 10 eyebrow points, 9 nose points, 12 eye points and 20 lip points. The overlay connects those anatomical regions with polylines. Coordinates are expressed in input-video pixels.

### Temporal stabilization

For raw landmarks $L_t$ and smoothed landmarks $S_t$, the implementation uses

$$S_t = \alpha S_{t-1} + (1-\alpha)L_t.$$

At the default $\alpha=0.7$, the current detection contributes 30% of the update. A larger value increases smoothing but can add lag; zero disables temporal averaging. A missing face or failed fit clears cached points, and skipped frames reuse the last valid points without adding CSV rows. No identity association, optical flow, or multi-object tracking is performed.

## Recorded output

The repository includes an original landmark CSV with **364 rows**, covering frame indices **0–363**, and 68 x/y coordinate pairs per row. The following plot summarizes the actual archived landmark motion, without showing the source person's face.

![Mean RMS displacement over consecutive recorded frames](docs/assets/landmark-motion.png)

The plot uses consecutive pairs of frames, computing $d_t=\sqrt{\frac{1}{68}\sum_{i=0}^{67}[(x_{t,i}-x_{t-1,i})^2+(y_{t,i}-y_{t-1,i})^2]}$ and averaging in groups of 20 transitions (last group: 3). Across all 363 transitions the mean RMS displacement is approximately **6.87 pixels**. This measures coordinate motion, including actual head movement and estimator variation; it does not measure tracking accuracy or quantify the improvement from EMA. There is no ground-truth annotation or unsmoothed comparison in the archive.

[Archived CSV](output/landmarks.csv) · [Plot generation script](scripts/plot_landmark_motion.py)

## Quick start

Python 3.12 is recommended with the pinned dependencies. Use the repository root for these commands.

```bash
git clone https://github.com/Ertugrulmutlu/-Face-Landmark-Tracker.git face-landmark-tracker
cd face-landmark-tracker
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux/macOS.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic points and mock detector/landmark outputs; no downloaded model files or camera are required. The `opencv-contrib-python` package includes the `cv2.face` API. Avoid installing multiple OpenCV wheel variants in the same environment. The original `requirement.txt` is retained as a historical dependency snapshot.

### Obtain pretrained models

`model/deploy.prototxt` is already included. Download the two missing pretrained files from their original or referenced distribution locations (use the raw/download link, not an HTML page):

| File | Source |
| --- | --- |
| `lbfmodel.yaml` | [LBF model repository](https://github.com/kurnianggoro/GSOC2017/blob/master/data/lbfmodel.yaml) |
| `res10_300x300_ssd_iter_140000_fp16.caffemodel` | [OpenCV third-party face detector data](https://github.com/opencv/opencv_3rdparty/tree/dnn_samples_face_detector_20180205_fp16) |

Place them under `model/`. Review the upstream terms and provenance before downloading or redistributing weights. The model files are ignored by Git. The links are distribution references, not verified checksums.

### Process a video

```bash
python main.py --input video/example.mp4
```

The default outputs are `runs/annotated.mp4` and `runs/landmarks.csv`, leaving the archived CSV untouched. Choose a new output path or explicitly pass `--overwrite` to replace an existing result. Use `--no-csv` if you only need the annotated video. OpenCV writes the annotated frames without preserving the source audio track.

```bash
python main.py --input video/example.mp4 --output runs/preview.mp4 --csv runs/preview.csv --skip 2 --alpha 0.7
```

## Configuration

| Argument | Default | Meaning |
| --- | --- | --- |
| `--input` | `video/example.mp4` | Input video |
| `--output` | `runs/annotated.mp4` | Output video |
| `--csv` | `runs/landmarks.csv` | Output CSV |
| `--confidence` | `0.6` | Minimum detection confidence |
| `--alpha` | `0.7` | Previous landmarks' EMA weight |
| `--skip` | `0` | Skip N frames between detection passes |
| `--no-csv` | off | Disable coordinate export |
| `--overwrite` | off | Explicitly allow existing outputs to be replaced |
| `--proto`, `--weights`, `--lbf` | `model/` files | Override model paths |

Use `python main.py --help` for the full CLI. With `--skip 2`, detection runs on frames 0, 3, 6, …; the annotated video retains all decoded frames, but CSV rows are emitted only for successful fits. The CSV schema is `frame_idx,x0,...,x67,y0,...,y67` (all x values followed by all y values).

### Regenerate the plot

```bash
python -m pip install -r requirements-viz.txt
python scripts/plot_landmark_motion.py
```

The plot script reads the archived CSV by default and ignores gaps between frame indices. It requires strictly increasing single-face frame indices.

## Repository structure

```text
.
├── main.py                        # CLI and video pipeline
├── Utils/
│   ├── detector.py                # OpenCV DNN inference
│   ├── landmarks.py               # 68-point overlay drawing
│   └── helpers.py                 # I/O, geometry, EMA and frame processing
├── model/deploy.prototxt          # Detector configuration
├── video/example.mp4              # Archived input
├── output/landmarks.csv           # Archived result
├── docs/assets/landmark-motion.png
├── scripts/plot_landmark_motion.py
├── tests/test_tracker.py
├── requirements.txt
└── requirements-viz.txt
```

## Limitations and responsible use

- Designed for one prominent face; if two faces exchange size, smoothing can mix identities. No identity tracking or biometric identification is provided.
- Frontal visibility, lighting, occlusion and pose affect estimation; cached overlays can lag motion when skipping frames.
- CPU throughput and end-to-end accuracy have not been independently benchmarked. Output codec support depends on the OpenCV build.
- Process only footage you are authorized to use. Landmark data may be sensitive; keep generated videos/CSVs private and review permission for the already committed example before redistributing it.
- No standalone license was found in the repository; confirm reuse permissions with the author. External models and footage may have separate terms.

## Further reading

[Face Landmarks Detection — OpenCV DNN + Facemark](https://dev.to/ertugrulmutlu/-face-landmarks-detection-opencv-dnn-facemark-440d)

Created by Ertuğrul Mutlu as a computer-vision learning project.
