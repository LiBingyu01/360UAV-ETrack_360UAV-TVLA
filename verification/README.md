# Executed verification

- All seven existing checkpoints were matched to their evaluation snapshots and selected steps; checkpoint bytes and frozen sources were verified before packaging. See `verified_sources.json` and `verified_baselines.json`.
- `smoke_*.json`: all seven policies strictly restore their native parameters, return finite `[1,10,3]` velocities from the bundled real validation observation, and repeat identically with the same seed. The four Orbax policies restore against the original native parameter tree; PyTorch loads use `strict=True`.
- `validation_pi0.json` / `validation_pi05.json`: all 2,048 fixed validation samples were evaluated with the original valid-future masks. These are a validation subset, not the entire 381,353-sample validation split. π₀ MAE = 0.05246806 m/s; π₀․₅ MAE = 0.05028366 m/s. Both pass the stated tolerance against the selected checkpoint records.
- `input_contract.json`: causal startup masks, invalid inputs, missing captures and first-action speed cap.
- `environment.json`: actual Linux/Python/GPU and library versions. Seven models ran with Transformers 5.5.0.
- `dependency_resolution_*.json`: pip's complete dependency resolution from package metadata, without downloading/installing the full wheel set. This establishes that the pins are resolvable, not that a fresh virtualenv or another GPU was tested.

The 150 CARLA closed-loop scenarios and the paper's offline expert-replay ADE were not rerun. Smoke timings include only the measurements named in each JSON; do not substitute them for paper FPS. Outputs are from an H100 80GB environment; smaller-GPU fit is not established.

Additional startup-only GPU attempts hit the shared host's native thread creation limit before completing inference; see `startup_inference_attempt.json`. Startup preprocessing/masks were tested successfully, but no startup-only GPU result is claimed.
