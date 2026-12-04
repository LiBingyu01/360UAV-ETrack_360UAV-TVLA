# 原始公开权重怎么下载

本次复现直接加载 `kkk2026/360UAV-TVLA` 中的完整训练后权重。下面列出原始作者权重，供重做初始化或直接推理对比使用；不要拿原始机器人任务权重替换已微调的 UAV 检查点。

| 模型/依赖 | 原始来源 | 本实验用途 |
|---|---|---|
| π₀ | `gs://openpi-assets/checkpoints/pi0_base`；[OpenPI](https://github.com/Physical-Intelligence/openpi) | π₀ 原始基座；与 π₀-FAST、DROID 等任务权重不同 |
| π₀․₅ | `gs://openpi-assets/checkpoints/pi05_base`；[OpenPI](https://github.com/Physical-Intelligence/openpi) | π₀․₅ 原始基座 |
| Uni-NaVid | [Jzzhang/Uni-NaVid](https://huggingface.co/Jzzhang/Uni-NaVid) | 论文直接推理基线；未将短程开发检查点当作正式微调权重发布 |
| OmTrackVLA | [omlab/OmTrackVLA-0.6B](https://huggingface.co/omlab/OmTrackVLA-0.6B) | 论文直接推理基线；还需下面的视觉/语言依赖 |
| OmTrackVLA DINOv3 | [facebook/dinov3-vits16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) | 按原下载验证记录固定 revision；受限仓库需使用已获访问权限的账号 |
| OmTrackVLA SigLIP | [google/siglip-so400m-patch14-384](https://huggingface.co/google/siglip-so400m-patch14-384) | 官方视觉编码器 |
| OmTrackVLA Qwen tokenizer | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 下载 tokenizer/config 即可，不能把它当作 OmTrackVLA 规划器 |
| Fast-WAM | [yuanty/fastwam](https://huggingface.co/yuanty/fastwam) 的 `libero_uncond_2cam224.pt` | 使用 LIBERO Base 初始化，不是后来的 Optional IDM 或 RoboTwin 版本 |
| Temporal BC | 无预训练策略下载 | 本实验从头训练，完整训练结果已发布 |
| D-VAT-BC | [torchvision ResNet18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) ImageNet1K V1 | ResNet18 初始化 + 新 actor/adaptation 层；不是原始 SAC 权重 |
| OpenWAM-alpha（研究过的额外模型） | [OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model) | 不在 arXiv v1 Table 2；没有把开发/mini 检查点标为完整正式微调结果 |

## 下载命令

```bash
python -m pip install huggingface_hub gcsfs
python scripts/download_upstream.py --list
python scripts/download_upstream.py --model pi0 --output-dir upstream/pi0_base
python scripts/download_upstream.py --model pi05 --output-dir upstream/pi05_base
python scripts/download_upstream.py --model uninavid --output-dir upstream/Uni-NaVid
python scripts/download_upstream.py --model omtrackvla --output-dir upstream/OmTrackVLA-0.6B
python scripts/download_upstream.py --model omtrackvla_dinov3-vits16-pretrain-lvd1689m --output-dir upstream/dinov3-vits16
python scripts/download_upstream.py --model omtrackvla_siglip-so400m-patch14-384 --output-dir upstream/siglip
python scripts/download_upstream.py --model omtrackvla_Qwen3-0.6B-tokenizer --output-dir upstream/Qwen3-tokenizer
python scripts/download_upstream.py --model fastwam_original --output-dir upstream/fastwam
python scripts/download_upstream.py --model openwam_alpha --output-dir upstream/openwam_alpha
```

`upstream_models.json` 包含固定 revision 和来源说明：OmTrackVLA 及其依赖使用原始下载审计保存的 revision；Uni-NaVid/Fast-WAM/OpenWAM 的公开 revision 是 2026-12-04 查询所得，并明确没有将其冒充为当时训练下载的历史 revision。GCS 基座的原始地址不提供同样的 Hugging Face revision 语义。

需访问受限仓库时运行 `hf auth login` 或使用你自己的 `HF_TOKEN` 环境变量。发布包不包含上传凭据。

## Fast-WAM 重新初始化时的额外依赖

原训练加载器还使用 `DiffSynth-Studio/Wan-Series-Converted-Safetensors` 中的 `models_t5_umt5-xxl-enc-bf16.safetensors`、`Wan2.2_VAE.safetensors`，以及 `Wan-AI/Wan2.1-T2V-1.3B` 中的 `google/umt5-xxl/` tokenizer。仅在从原始基座重新初始化时需要下载它们：

```bash
hf download DiffSynth-Studio/Wan-Series-Converted-Safetensors \
  models_t5_umt5-xxl-enc-bf16.safetensors Wan2.2_VAE.safetensors \
  --local-dir upstream/fastwam/dependencies/DiffSynth-Studio/Wan-Series-Converted-Safetensors
hf download Wan-AI/Wan2.1-T2V-1.3B --include 'google/umt5-xxl/*' \
  --local-dir upstream/fastwam/dependencies/Wan-AI/Wan2.1-T2V-1.3B
```

本发布的训练后 Fast-WAM 文件包含 VAE、T5、video/action expert 和 proprio encoder 的全部状态，因此 `infer_baseline.py --model fastwam` 不依赖上述大体积初始化权重。
