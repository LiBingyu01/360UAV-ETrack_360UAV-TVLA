<div align="center">

# Towards 360° Embodied UAV Tracking Without Turning

**360UAV-ETrack · 360UAV-TVLA**

Bingyu Li · Wu Du · Zhiyuan Zhao · Junyu Gao · Xuelong Li

[![Paper](https://img.shields.io/badge/arXiv-2611.33934-b31b1b?style=flat-square)](https://arxiv.org/abs/2611.33934)
[![Dataset](https://img.shields.io/badge/Hugging_Face-Dataset-ffcc4d?style=flat-square)](https://huggingface.co/datasets/kkk2026/360UAV-ETrack)
[![Weights](https://img.shields.io/badge/Hugging_Face-Weights-3776ab?style=flat-square)](https://huggingface.co/kkk2026/360UAV-TVLA)

[Project Page](https://libingyu01.github.io/360UAV-ETrack_360UAV-TVLA/) · [中文复现指南](docs/REPRODUCE_zh.md)

</div>

## 🚀 Updates

- **2026-12-04:** Released the code, training data, seven model checkpoints, and inference reproduction guide.

## Introduction

Can a UAV follow a target to its side or behind it **without turning**? We study embodied tracking with full-spherical panoramic observations and a fixed UAV heading. **360UAV-ETrack** provides the benchmark, while **360UAV-TVLA** connects visual target identification and motion reasoning to three-dimensional velocity control.

### 360UAV-ETrack: a full-spherical tracking benchmark

<p align="center">
  <img src="assets/figures/overview.png" alt="360UAV-ETrack overview: eight tracking tasks, panoramic observations, benchmark statistics and the TVLA framework" width="100%">
</p>

The benchmark contains **2,652 sequences**, **1,733,766 synchronized observation steps**, **8 tracking tasks**, and **150 held-out closed-loop scenarios**. Tasks cover front-initialized tracking, omnidirectional target acquisition, underpasses, approaches, target selection, and aerial targets.

### 360UAV-TVLA: panoramic vision–language–action

<p align="center">
  <img src="assets/figures/method.png" alt="360UAV-TVLA architecture with PVR, CTM, GTS and action-chunk prediction" width="100%">
</p>

- **Persistent Visual Referring (PVR):** keeps an instance-specific reference from the initial target observation.
- **Compressed Temporal Memory (CTM):** summarizes past panoramic observations for motion reasoning.
- **Geometry-Aligned Trajectory Supervision (GTS):** uses future target positions in the control frame as training-only supervision.

The policy predicts a chunk of 3D velocities and executes its first command before replanning, while maintaining the initial heading.

## Main results

Overall closed-loop results on the 150 held-out scenarios, using the paper's model-compute-delay protocol ([Table 2](https://arxiv.org/html/2611.33934v1#S4.T2)).

| Method | Normalized ATF ↑ (%) | Online SR ↑ (%) | FPS ↑ |
|---|---:|---:|---:|
| π₀ fine-tuned | 22.56 | 5.33 | 20.65 |
| **360UAV-TVLA (π₀)** | **35.28** | **10.67** | 19.56 |
| π₀․₅ fine-tuned | 25.68 | 6.67 | 19.56 |
| **360UAV-TVLA (π₀․₅)** | **33.64** | **10.67** | 18.90 |

See the [evaluation protocol](docs/ONLINE_PROTOCOL.md) for metric definitions and the [paper](https://arxiv.org/abs/2611.33934) for the full comparisons and ablations.

## Quick start

Use Linux, Python 3.11, and an NVIDIA CUDA GPU. The recorded verification environment uses an H100 80GB; see [verification details](verification/README.md).

```bash
git clone https://github.com/LiBingyu01/360UAV-ETrack_360UAV-TVLA.git
cd 360UAV-ETrack_360UAV-TVLA
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-inference.txt

python scripts/download_weights.py --model pi05 --output-dir weights
python scripts/verify_weights.py --weights-root weights --variant pi05
CUDA_VISIBLE_DEVICES=0 python infer.py --weights-root weights --variant pi05 \
  --input examples/observation.npz --output outputs/pi05.json
```

The bundled input is a real validation observation. Predictions contain ten XYZ velocity commands in m/s, in the initial-heading frame (+x forward, +y right, +z up).

Use `--model pi0` / `--variant pi0` for the other TVLA backbone, or `pi0_ft` / `pi05_ft` for the fine-tuned OpenPI comparisons. Run each variant in a separate process. The [full reproduction guide](docs/REPRODUCE_zh.md) also covers `temporal_bc`, `dvat_bc`, and `fastwam` through `infer_baseline.py`.

## Data and checkpoints

- **Training data:** [360UAV-ETrack on Hugging Face](https://huggingface.co/datasets/kkk2026/360UAV-ETrack) · [download and restore instructions](docs/DATA.md).
- **Released model weights:** [360UAV-TVLA on Hugging Face](https://huggingface.co/kkk2026/360UAV-TVLA), including both TVLA variants and the five comparison checkpoints.
- **Original upstream models:** [download links and recorded revisions](docs/UPSTREAM_WEIGHTS.md).

Released checkpoints include the full policy parameters, model configurations, normalization, and checksums. No base-weight download or retraining is needed for these fine-tuned checkpoints. Load the Orbax checkpoints with the provided OpenPI code.

<details>
<summary><strong>Released checkpoint details — 7 models, 68.724 GiB total</strong></summary>

| Model | Directory | Step | Checkpoint GiB | Val MAE (m/s) |
|---|---|---:|---:|---:|
| 360UAV-TVLA (π₀) | `pi0` | 19000 | 11.195 | 0.05247660 |
| 360UAV-TVLA (π₀․₅) | `pi05` | 20000 | 11.592 | 0.05033682 |
| π₀ fine-tuned | `baselines/pi0_ft` | 20000 | 11.189 | 0.05264194 |
| π₀․₅ fine-tuned | `baselines/pi05_ft` | 18000 | 11.586 | 0.05404269 |
| Temporal BC | `baselines/temporal_bc` | 15000 | 0.004 | 0.08915947 |
| D-VAT-BC | `baselines/dvat_bc` | 7000 | 0.049 | 0.10212998 |
| Fast-WAM fine-tuned | `baselines/fastwam` | 19000 | 23.109 | 0.07558573 |

Download only the model you need. The MAE values above are checkpoint-selection validation metrics; the paper's closed-loop results are shown separately under Main results.

</details>

## Citation

```bibtex
@article{li2026towards360,
  title={Towards 360 Degrees Embodied UAV Tracking Without Turning},
  author={Li, Bingyu and Du, Wu and Zhao, Zhiyuan and Gao, Junyu and Li, Xuelong},
  journal={arXiv preprint arXiv:2611.33934},
  year={2026}
}
```

## Acknowledgements

We thank the upstream projects and datasets that support this work. Implementation and model attribution are documented in [LICENSES.md](LICENSES.md). The two overview figures are from our paper; their sources and license are recorded [here](assets/figures/README.md).
