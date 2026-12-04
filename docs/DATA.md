# Training-data contract

The data release is `kkk2026/360UAV-ETrack`, pinned by default to commit `ef8f46b9fc7c09604e6d9f66b801b4437955ecc7`.

- Train: 2,110 episodes; 1,349,761 usable action samples; scenes Town02/Town06/Town07/Town10HD.
- Val: 542 episodes; 381,353 usable action samples; scene Town05.
- Total: 2,652 episodes and 1,733,766 synchronized source observation steps. A source frame count differs from usable next-action sample count.
- Train manifest SHA256: `81201f41b71e2a34e0846f9104d3c94daae2fe545abe690e515af7b5ccc07649`.
- Val manifest SHA256: `aa5ad98637188b4eed971d81fca902336bb15b1a662bea9cc5b5cc61bd590eb0`.
- Normalization SHA256: `cd324d19a29f2d7f08fa62e24cadbbf305c254ad1adcdf857df4f91f49e3aa68`.

Both TVLA checkpoints' saved training contracts match these manifests byte-for-byte. Normalization is fitted on Train only. Inference uses action/state quantile normalization without clipping; the GTS target normalization is separate and never substituted for action statistics.

`primary` contains A1_FrontTrack, A2_FrontUnderpass, A3_FrontApproach, A4_FrontSelection, B1_NonFrontTrack, B2_DroneTrack, B3_NonFrontApproach, B4_NonFrontSelection, current sidecars and training metadata. `experiment_xyz_yaw` is for the A/C observation-control ablations, not the TVLA main-model input. Unused preview videos, annotator backups and unconsumed recovery augmentation were excluded from the data release.

Use `scripts/download_data.py` followed by the published `restore_dataset.py`. Keep the dataset root separate from the code checkout; `--data-root` explicitly controls path resolution. Downloaded shards require additional space for extracted data. Shards are ordered byte slices, not independently readable ZIP archives.

The 150 held-out closed-loop test scenarios are separate from this Train/Val collection. Do not treat the 542 validation episodes as the online benchmark or use test scenes for checkpoint selection.
