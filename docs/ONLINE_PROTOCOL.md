# Online protocol and reproduction scope

The released weights are the existing evaluated checkpoints. This packaging run independently checked their bytes, source snapshots, inference output, and TVLA validation action MAE. It did **not** rerun the 150 CARLA closed-loop scenarios, and does not claim a fresh reproduction of the paper's online ATF/SR or offline expert-replay ADE.

The public paper is authoritative: [arXiv:2611.33934v1](https://arxiv.org/html/2611.33934v1). The frozen model-compute-delay evaluations use:

- 150 held-out scenarios: Task I 51, Task II 99; 75 zero and 75 target-matched nonzero initial velocities.
- Full spherical current observations at 10 Hz; 30 Hz physics/control; fixed heading.
- A persistent reference from the initial public 2D target box. No subsequent or future target GT reaches the policy.
- TVLA history is the two preceding captures plus current capture, with missing history masked. Update the buffer even while inference is pending.
- Ten denoising steps, ten predicted XYZ velocities, only the first executed. Speed is capped to 6 m/s by the evaluation controller.
- At most one pending inference. Hold the previous command until the first 30 Hz boundary at or after observation/dispatch time plus the measured completed model computation time. A pending output from a terminated episode is discarded.
- The evaluated termination rule uses 15 invalid observation frames together with the frozen visibility/distance and fatal-event rules. Preserve scenario-specific horizons and distance constraints.
- Normalized ATF is the mean of per-episode ATF/horizon. It is not overall mean ATF divided by a single fixed horizon.
- Loading, compilation, image transfer, video encoding and simulator execution must not be silently included in or excluded from a differently named timing metric. Synchronous, end-to-end real-time and model-compute-delay protocols are different experiments.

`tvla.stream` provides the exact reference/history preprocessing and first-command speed cap. The original online test assets lived in a separate Windows CARLA workspace; that scenario workspace is not present in this Linux release workspace. Therefore no invented one-command 150-scenario launcher is supplied. To reproduce those tables, obtain that exact held-out scenario bundle and evaluator environment, preserve its scene assets and initialization seeds, and connect the released `Policy` to its input/output protocol. This requirement is independent of downloading the verified training data.

Paper Table 2 reference values (published results, not rerun here): TVLA π₀ overall ATF 375.29, normalized ATF 35.28%, SR 10.67%; TVLA π₀․₅ ATF 337.21, normalized ATF 33.64%, SR 10.67%.

The `evaluation/` directory contains the unchanged frozen evaluator modules and a sanitized exact 150-scenario index, including protocol hashes where recorded. This reference material does not include the absent scenario assets or constitute a tested portable launcher.
