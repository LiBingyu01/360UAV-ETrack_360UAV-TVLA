# 360UAV-ETrack / 360UAV-TVLA reproducibility release

Paper: [Towards 360° Embodied UAV Tracking Without Turning](https://arxiv.org/abs/2611.33934).
Project repository: [LiBingyu01/360UAV-ETrack_360UAV-TVLA](https://github.com/LiBingyu01/360UAV-ETrack_360UAV-TVLA).
[Weights and this code snapshot](https://huggingface.co/kkk2026/360UAV-TVLA) · [Audited training data](https://huggingface.co/datasets/kkk2026/360UAV-ETrack).

This release uses the actual validation-selected checkpoints and the frozen model definitions used in evaluation. It includes full parameters, normalization, model configurations, provenance, checksums, a real validation observation, and portable inference entry points. No retraining or base-weight download is needed to run the released fine-tuned checkpoints. JAX/Orbax checkpoints must be loaded with the provided OpenPI definitions; they are not Transformers `from_pretrained` checkpoints.

**中文完整指南：[docs/REPRODUCE_zh.md](docs/REPRODUCE_zh.md)**

## Released checkpoints

| Model | Directory | Step | Checkpoint GiB | Val MAE (m/s) |
|---|---|---:|---:|---:|
| 360UAV-TVLA (π₀) | `pi0` | 19000 | 11.195 | 0.05247660 |
| 360UAV-TVLA (π₀․₅) | `pi05` | 20000 | 11.592 | 0.05033682 |
| π₀ fine-tuned | `baselines/pi0_ft` | 20000 | 11.189 | 0.05264194 |
| π₀․₅ fine-tuned | `baselines/pi05_ft` | 18000 | 11.586 | 0.05404269 |
| Temporal BC | `baselines/temporal_bc` | 15000 | 0.004 | 0.08915947 |
| D-VAT-BC | `baselines/dvat_bc` | 7000 | 0.049 | 0.10212998 |
| Fast-WAM fine-tuned | `baselines/fastwam` | 19000 | 23.109 | 0.07558573 |

Checkpoint files total **68.724 GiB**; download only the model you need. The two TVLA variants use PVR + CTM + GTS, with two past observations and the current ERP image.

## Quick start

Linux, Python 3.11, and an NVIDIA CUDA GPU. The release was tested on H100 80GB; smaller-GPU fit is not established by this release.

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

Use `--model pi0` / `--variant pi0` for the other TVLA backbone. For fine-tuned OpenPI comparisons use `pi0_ft` or `pi05_ft`. Run variants in separate processes because the preserved vendor trees share the original `openpi` module namespace.

```bash
python -m pip install -r requirements-wam.txt
python scripts/download_weights.py --model fastwam --output-dir weights
CUDA_VISIBLE_DEVICES=0 python infer_baseline.py --weights-root weights \
  --model fastwam --output outputs/fastwam.json
```

`infer_baseline.py` also supports `temporal_bc` and `dvat_bc`. Every model returns ten XYZ translational velocities in m/s, expressed in the initial-heading frame (+x forward, +y right, +z up). Execute only the first command before replanning. The controller, rather than the raw prediction file, applies the evaluation speed cap.

## Data, original checkpoints, and evaluation

- [Training data and immutable split hashes](docs/DATA.md)
- [Original upstream checkpoint downloads](docs/UPSTREAM_WEIGHTS.md)
- [Online protocol and scope of reproduced results](docs/ONLINE_PROTOCOL.md)
- [Executed verification results](verification/README.md)
- [Licenses and attribution](LICENSES.md)

The included observation is a real validation sample. It contains only causal images, a fixed first-frame reference, measured UAV velocity, history masks/offsets, and language. It contains no action labels, future images, or target trajectories. Expected outputs are in `verification/`.

## Citation

```bibtex
@article{li2026towards360,
  title={Towards 360 Degrees Embodied UAV Tracking Without Turning},
  author={Li, Bingyu and Du, Wu and Zhao, Zhiyuan and Gao, Junyu and Li, Xuelong},
  journal={arXiv preprint arXiv:2611.33934},
  year={2026}
}
```
