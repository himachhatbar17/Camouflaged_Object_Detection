# CamoNet

**When Cross-Spectral Pretraining Hurts: An Empirical Investigation of Negative Transfer in RGB-Only Camouflaged Object Detection**

Hima Chhatbar and Omprakash Suthar<br>
Department of Computer Engineering, Marwadi University, Rajkot, Gujarat, India

[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Can thermal data seen only during training help a model find camouflaged objects in ordinary RGB images? We tested this with a four-stage RGB–thermal curriculum and a matched ImageNet-initialized baseline. **In this setup it did not help: the full curriculum scored lower than the baseline on COD10K, CAMO and NC4K.**

[Findings](#key-findings) · [Method](#method) · [Results](#results) · [Repository status](#repository-status) · [Setup](#setup) · [Limitations](#limitations) · [Citation](#citation)

## Key findings

- **Negative transfer.** The curriculum lowers mean S-measure by 0.043 (COD10K), 0.040 (CAMO) and 0.037 (NC4K). All paired 95% image-bootstrap intervals exclude zero.
- **Attention helps within the curriculum.** Removing it costs a further 0.011–0.016 S-measure.
- **Other components have small or mixed effects.** This covers the illumination gate, the residual bias and the pseudo-ΔT generator.
- **Data leakage is disclosed.** Five COD10K test images are exact duplicates of training or validation images. Excluding them from scoring changes the gap by about 10⁻⁶, but the models were not retrained without them.

## Method

```mermaid
flowchart LR
    S1["<b>Stage 1</b> · LLVIP<br/>RGB–IR contrastive alignment"] --> S2["<b>Stage 2</b> · FLIR ADAS v2<br/>Illumination gate + box proxy"]
    S2 --> S3["<b>Stage 3</b> · VT5000<br/>Pseudo-ΔT + dense proxy"]
    S3 --> S4["<b>Stage 4</b> · COD10K + CAMO<br/>RGB-only fine-tuning"]
    IN["ImageNet initialization<br/>(baseline A0)"] --> S4
    S4 --> OUT["RGB image in,<br/>camouflage mask out"]
```

Thermal images are used only in Stages 1–3. Stage 4 and inference use RGB alone.

| Component | Design |
|---|---|
| RGB encoder | ResNet-18, ImageNet-initialized |
| Thermal encoder | ResNet-34 with one input channel; not needed at inference |
| ΔT residuals | Thermal features minus their local mean, with kernels 3, 7 and 11 |
| Pseudo-ΔT generator | Predicts those residuals from RGB features |
| Illumination gate | Spatial gate regularized by image luminance |
| Attention | RGB self-attention at Stage 4, biased by pseudo-ΔT |
| Decoder | FPN with edge supervision and a mask head |

ΔT here means a residual of *learned features*, not a temperature difference in degrees.

<details>
<summary><b>Training settings used in the paper</b></summary>

| Stage | Epochs | Batch | Learning rate | Checkpoint selected by |
|:-:|:-:|:-:|---|---|
| 1 | 15 | 16 | 1e-4 | Lowest validation InfoNCE |
| 2 | 15 | 8 | 5e-5 | Lowest validation proxy loss |
| 3 | 20 | 4 × 4 accumulated | 5e-5 | Lowest validation objective |
| 4 | 20 | 8 | 5e-6 (RGB), 5e-5 (head) | Highest validation S-measure |

All stages use AdamW (weight decay 1e-4), cosine decay to 1e-6 and 352 × 352 inputs. Stage 4 uses seeds 42, 123 and 2024.

</details>

## Results

All values are means over three seeds. **A0** is the ImageNet baseline and **A3** is the full curriculum. Predictions are scored at native annotation resolution.

| Test set | Images | Model | S-measure ↑ | Weighted F ↑ | E-measure ↑ | MAE ↓ |
|---|--:|---|--:|--:|--:|--:|
| COD10K | 2,026 | **A0** | **0.7468** | **0.5498** | **0.8164** | **0.0549** |
| | | A3 | 0.7034 | 0.4621 | 0.7683 | 0.0689 |
| CAMO | 250 | **A0** | **0.7281** | **0.5977** | **0.7764** | **0.1073** |
| | | A3 | 0.6877 | 0.5380 | 0.7381 | 0.1244 |
| NC4K | 4,121 | **A0** | **0.7899** | **0.6698** | **0.8398** | **0.0703** |
| | | A3 | 0.7525 | 0.6072 | 0.8046 | 0.0855 |

### Ablation (S-measure ↑)

| Variant | COD10K | CAMO | NC4K |
|---|--:|--:|--:|
| **A0: ImageNet only** | **0.7468** | **0.7281** | **0.7899** |
| A1: from Stage 1 | 0.7225 | 0.7114 | 0.7709 |
| A2: from Stage 2 | 0.7078 | 0.6880 | 0.7593 |
| A3: from Stage 3 (full) | 0.7034 | 0.6877 | 0.7525 |
| A3 without ΔT bias | 0.7034 | 0.6874 | 0.7530 |
| A3 without gate | 0.7025 | 0.6859 | 0.7523 |
| A3 without attention | 0.6916 | 0.6718 | 0.7413 |
| A3 without pseudo-ΔT | 0.7030 | 0.6884 | 0.7527 |

### Statistical comparison (S-measure)

| Test set | A3 − A0 | 95% interval, seeds | 95% interval, image bootstrap |
|---|--:|---|---|
| COD10K | −0.0433 | [−0.0468, −0.0398] | [−0.0475, −0.0392] |
| CAMO | −0.0404 | [−0.0529, −0.0279] | [−0.0554, −0.0262] |
| NC4K | −0.0374 | [−0.0408, −0.0340] | [−0.0401, −0.0346] |

### Qualitative examples

![Side-by-side predictions of the ImageNet baseline and the curriculum on eight COD10K images](assets/A0_vs_A3_qualitative.png)

*COD10K, seed 42. Rows from top: RGB, ground truth, A0 prediction, A3 prediction, A0 overlay, A3 overlay. The images were deliberately chosen: four largest losses, two large gains and two ties. They do not show how often each case occurs.*

<!-- REPOSITORY STATUS: START. Remove this section only after the paper's corrected code and results have been uploaded. -->
## Repository status

> [!IMPORTANT]
> The notebook, `Abilation_study/`, `tables/` and `Results_Diagrams/` come from an **earlier version of the experiments** and do not reproduce the tables above. Use the paper's numbers when citing this work.

| | Paper | Files currently in this repository |
|---|---|---|
| Stage 4 training data | 2,736 COD10K + 900 CAMO images | 6,000 COD10K images |
| Checkpoint selection | Held-out validation split | COD10K test set |
| COD10K test images | 2,026 (camouflaged only) | 4,000 |
| CAMO evaluation | Yes | No |
| Scoring resolution | Native | 352 × 352 |
| Effect of removing attention | Lowers S-measure | Raises S-measure |

In both versions the ImageNet baseline outperforms the full curriculum.
<!-- REPOSITORY STATUS: END -->

## Repository structure

```text
.
├── jupyter-notebook-implementation.ipynb   # Four-stage training, ablations, figures (earlier version)
├── Abilation_study/                        # Per-seed and per-image ablation scores (earlier version)
├── tables/                                 # Summary tables (earlier version)
├── Results_Diagrams/                       # PDF figures (earlier version)
├── backend/                                # FastAPI inference server
├── frontend/                               # Next.js demo interface
├── assets/                                 # README images
└── LICENSE
```

## Setup

### Notebook

```bash
git clone https://github.com/himachhatbar17/Camouflaged_Object_Detection.git
cd Camouflaged_Object_Detection
pip install torch torchvision numpy pandas scipy matplotlib seaborn pillow opencv-python jupyter
pip install git+https://github.com/lartpang/PySODMetrics.git
jupyter notebook jupyter-notebook-implementation.ipynb
```

Before running, edit `WORK_DIR` and the dataset paths near the top of the notebook. They currently point to the original training server. A CUDA GPU is strongly recommended.

### Datasets

The datasets are not included. Download them under their original licenses.

| Dataset | Used for | Kaggle copy |
|---|---|---|
| LLVIP | Stage 1 | `monishshrivastava1/llvip-dataset` |
| FLIR ADAS v2 | Stage 2 | `samdazel/teledyne-flir-adas-thermal-dataset-v2` |
| VT5000 | Stage 3 | `stoilacindy/vt5000-new` |
| COD10K | Stage 4 and testing | `ivanomelchenkoim11/cod10k-dataset` |
| CAMO | Stage 4 and testing (paper only) | Not used by the current notebook |
| NC4K | Testing only | `ivanomelchenkoim11/nc4k-dataset` |

### Web demo

The demo runs the RGB-only model on an uploaded image. **Model checkpoints are not included**, so predictions need your own Stage 4 weights. Name them as listed in [`backend/checkpoints/PLACE_CHECKPOINTS_HERE.txt`](backend/checkpoints/PLACE_CHECKPOINTS_HERE.txt).

```bash
# Terminal 1: API
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

```bash
# Terminal 2: interface
cd frontend
npm install
npm run dev
```

Open <http://localhost:3000>. API documentation is at <http://localhost:8000/docs>. In the demo, `scratch` means the ImageNet baseline and `init` means the full curriculum.

## Limitations

- Only three training seeds were used.
- The five duplicated images were removed from scoring, not from training. Near-duplicates were not audited.
- FLIR pairs are matched by video metadata; pixel-level alignment was not verified.
- The cause of the negative transfer was not established.
- The study compares CamoNet variants only and makes no state-of-the-art claim.

## Citation

The manuscript has not been published yet. Until it is, please cite:

```bibtex
@unpublished{chhatbar2026camonet,
  title  = {When Cross-Spectral Pretraining Hurts: An Empirical Investigation of
            Negative Transfer in {RGB}-Only Camouflaged Object Detection},
  author = {Chhatbar, Hima and Suthar, Omprakash},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and acknowledgements

The code is released under the [Apache License 2.0](LICENSE). Datasets keep their own licenses.

We thank the creators of LLVIP, FLIR ADAS v2, VT5000, COD10K, CAMO and NC4K, and the authors of [PySODMetrics](https://github.com/lartpang/PySODMetrics).

## Contact

Corresponding author: Omprakash Suthar, [opsuthar@gmail.com](mailto:opsuthar@gmail.com)<br>
Hima Chhatbar, [himachhatbar13@gmail.com](mailto:himachhatbar13@gmail.com)
