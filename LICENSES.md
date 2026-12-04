# Licenses and attribution

This repository aggregates checkpoints derived from several upstream projects. A single repository-level label does not replace the upstream notices. Preserve the notices packaged with each implementation and follow the upstream model/tokenizer terms.

- OpenPI-derived TVLA and fine-tuned π checkpoints: upstream `Physical-Intelligence/openpi`, revision `215abfb217dbac7d5f1273282331b9b1866c0479`; the retained Apache-2.0 code license and `LICENSE_GEMMA.txt` are in each `vendor/pi*/` directory. The full code archive includes those notices.
- Fast-WAM: retained evaluated source and its available upstream license/notices in `vendor/fastwam_project/model/03_wam/fastwam/`.
- D-VAT-BC is a supervised architecture adaptation using a ResNet18 initialization, not a re-release of an original D-VAT SAC checkpoint. Its architectural provenance is documented in the code and training configuration.
- Upstream direct-inference checkpoints and gated encoders remain at their original repositories. This release provides download instructions and recorded revisions rather than redistributing their original full model packages.

See `provenance/`, per-model training configurations and the upstream model cards for provenance. The original target model repository had an MIT metadata label; this multi-model release uses a mixed-upstream-licenses description to avoid implying that all included components have identical terms.
