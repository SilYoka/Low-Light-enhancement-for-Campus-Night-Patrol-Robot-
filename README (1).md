# Low-Light Enhancement for a Campus Night Patrol Robot

Object detection for night-time campus surveillance. Dark frames are brightened with **Zero-DCE / Zero-3DCE** low-light enhancement, then passed to a **YOLO11s** detector so a patrol robot can find pedestrians and vehicles in poor lighting.

> Developed at Politeknik Negeri Batam as part of the Security Patrol Robot project.
> Paper: *[TODO: full paper title]*, 9th ICAE 2026. PDF is in [`docs/`](docs/).

<!-- TODO: add a before/after GIF or image here. It is the first thing a visitor should see. -->
<!-- ![demo](assets/demo.gif) -->

---

## Problem

A patrol robot has to work at night, but standard detectors lose accuracy on dark, noisy images. This project tests whether adding a lightweight, unsupervised enhancement step in front of YOLO11s improves night-time detection, while staying small enough to run on edge hardware.

## Pipeline

```
Night image / video frame
        │
        ▼
Low-light enhancement
  ├─ Zero-DCE (pre-trained)        → used on ExDark
  └─ Zero-3DCE (self-trained)      → trained on NightOwls + ExDark
        │
        ▼
YOLO11s detector
        │
        ▼
Bounding boxes + class labels
```

<!-- TODO: replace the diagram above with an image if you have one: ![pipeline](assets/pipeline.png) -->

## Datasets

| Dataset | Used for | Notes |
|---|---|---|
| [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) | Enhancement + detection | Annotations are in VOC format and converted to YOLO format with `convert_voc_to_yolo.py` |
| NightOwls | Zero-3DCE training / detection | Night-time pedestrian video dataset; [TODO: how you reconstructed or split it] |

**Classes:** [TODO: list the classes used, e.g. pedestrian, bicycle driver, motorbike driver, car, bus]

## Results

<!-- Fill this table with your real numbers from results.csv / the paper. Do not leave guesses in. -->

| Setup | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| YOLO11s, raw dark images (baseline) | TODO | TODO | TODO | TODO |
| Zero-DCE + YOLO11s | TODO | TODO | TODO | TODO |
| Zero-3DCE + YOLO11s | TODO | TODO | TODO | TODO |

Training curves and evaluation plots are included in [`results/`](results/): `results.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, `confusion_matrix_normalized.png`.

### Example outputs

<!-- TODO: add 2-3 before/after images -->
<!-- | Original | Enhanced | Detection | -->

## Repository contents

| File | Purpose |
|---|---|
| `zero_dce_model.py` | Zero-DCE network definition |
| `zero_dce_batch.py` | Batch enhancement of an image folder |
| `resize_exdark.py` | Resizes ExDark images before processing |
| `convert_voc_to_yolo.py` | Converts VOC XML annotations to YOLO txt labels |
| `enchance_exdark_yolo_optimized.py` | Enhancement + YOLO inference script |
| `best.pt` | Trained YOLO11s weights |
| `results.csv` | Per-epoch training metrics |

## Setup

```bash
git clone https://github.com/SilYoka/Low-Light-enhancement-for-Campus-Night-Patrol-Robot-.git
cd Low-Light-enhancement-for-Campus-Night-Patrol-Robot-
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # TODO: add requirements.txt (torch, torchvision, ultralytics, opencv-python, numpy, pillow)
```

## Usage

**1. Convert annotations (VOC → YOLO)**
```bash
python convert_voc_to_yolo.py   # TODO: add arguments / paths
```

**2. Enhance images**
```bash
python zero_dce_batch.py   # TODO: add arguments, e.g. --input data/dark --output data/enhanced
```

**3. Run detection on enhanced images**
```bash
yolo detect predict model=best.pt source=data/enhanced
```

**4. Train YOLO11s**
```bash
yolo detect train model=yolo11s.pt data=data.yaml epochs=[TODO] imgsz=[TODO] batch=[TODO]
```

## Edge deployment

<!-- Only keep this section if the scripts are in the repo. Remove or mark as "planned" otherwise. -->

The detector was exported to **TensorRT** and tested with a live webcam feed and on **NVIDIA Jetson AGX Xavier**.

| Platform | Format | FPS | Latency |
|---|---|---|---|
| [TODO: e.g. RTX 4050 laptop] | PyTorch / TensorRT | TODO | TODO |
| Jetson AGX Xavier | TensorRT | TODO | TODO |

## Limitations

- [TODO: e.g. performance drops in very dark or heavily noisy frames]
- [TODO: e.g. enhancement adds latency before detection]
- [TODO: e.g. evaluated on ExDark / NightOwls only, not on footage from the actual robot]

## Future work

- Test on footage recorded by the patrol robot itself
- Release Zero-3DCE training code and weights
- Reduce latency for real-time use on the Jetson

## Citation and references

- Guo, C. et al. *Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement.* CVPR 2020.
- Loh, Y. P. and Chan, C. S. *Getting to Know Low-light Images with the Exclusively Dark Dataset.* CVIU 2019.
- Ultralytics YOLO11: https://github.com/ultralytics/ultralytics

If you use this work, please cite the paper in [`docs/`](docs/).

## Author

**Silvanus Jokhanan Setijono**
Robotics Engineering, Politeknik Negeri Batam
[LinkedIn: TODO] · [Email: TODO]

## License

[TODO: pick one, e.g. MIT. Check the licenses of ExDark, NightOwls and the Zero-DCE code before choosing.]
