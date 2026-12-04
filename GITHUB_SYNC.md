# GitHub source and updates

The public source repository is [LiBingyu01/360UAV-ETrack_360UAV-TVLA](https://github.com/LiBingyu01/360UAV-ETrack_360UAV-TVLA). The release tag is `v1.0.2-20261204`.

```bash
git clone https://github.com/LiBingyu01/360UAV-ETrack_360UAV-TVLA.git
cd 360UAV-ETrack_360UAV-TVLA
git checkout v1.0.2-20261204
```

Follow [the reproduction guide](docs/REPRODUCE_zh.md) to install dependencies and download the released weights. Model checkpoints are hosted in [kkk2026/360UAV-TVLA](https://huggingface.co/kkk2026/360UAV-TVLA); the audited training data is hosted in [kkk2026/360UAV-ETrack](https://huggingface.co/datasets/kkk2026/360UAV-ETrack).

For subsequent source changes, work on `main` or a feature branch, stage only the intended files, review the staged diff, commit, and push to GitHub. Keep model weights, training data, local environments, generated outputs, and credentials outside Git. The repository's `.gitignore` covers the standard local directories.
