# Frozen online evaluation reference

`pano_eval/` is the unchanged evaluator source captured in the evaluated TVLA π₀․₅ run. `scenarios_150.json` records the exact scenario IDs, initialization groups, maps, horizons and available protocol hashes from its plan. Infrastructure addresses, machine credentials and queue paths have been excluded from the index.

This is reference source, not a tested standalone CARLA launcher. The original test scenario/ground-truth and map assets were in a separate Windows CARLA workspace and are not present in this release. Some frozen evaluator defaults are platform specific. See `../docs/ONLINE_PROTOCOL.md` for the timing and control contract, required missing assets and explicit scope of verification. The training dataset does not substitute for the held-out 150-scenario bundle.
