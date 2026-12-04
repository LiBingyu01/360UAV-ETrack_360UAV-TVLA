# 360UAV-TVLA 数据、权重与推理复现指南

本发布对应 **arXiv:2611.33934v1（2026-11-25）**。提供训练数据、模型权重和推理复现步骤。

## 1. 获取代码

从 GitHub 获取本次发布的完整代码：

```bash
git clone https://github.com/LiBingyu01/360UAV-ETrack_360UAV-TVLA.git
cd 360UAV-ETrack_360UAV-TVLA
git checkout v1.0.2-20261204
```

Hugging Face 同时保留可独立使用的代码快照：

```bash
python -m pip install huggingface_hub
hf download kkk2026/360UAV-TVLA code.tar.gz --revision v1.0.2-20261204 --local-dir tvla_release
mkdir -p tvla_code
tar -xzf tvla_release/code.tar.gz -C tvla_code
cd tvla_code
```

任选一种方式获取代码，再按以下步骤安装环境和下载模型。

## 2. 安装环境

测试环境为 Linux、Python 3.11.15、NVIDIA H100 80GB、JAX/JAXlib 0.5.3、Flax 0.10.2、Orbax 0.11.13、PyTorch 2.6.0。详细实际版本保存在 `verification/environment.json`。首次 JAX 调用包含编译时间，不能把它当作论文稳态 FPS。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-inference.txt
# 运行 Fast-WAM 时另外安装：
python -m pip install -r requirements-wam.txt
```

依赖文件经过元数据依赖求解；实际推理在记录的已有环境完成。未宣称在全新机器上重建过所有环境；详见 `verification/README.md`。

不要升级 JAX/Flax/Orbax 后直接假定旧检查点仍兼容。保留的四份 OpenPI 代码是分别冻结的实验版本，每个版本使用独立进程加载。推理代码会优先使用环境内 CUDA 12.9 的 `ptxas`；如果系统 CUDA 配置不同，请记录实际环境并重跑验证。

## 3. 下载模型与核验

```bash
python scripts/download_weights.py --model pi05 --output-dir weights
python scripts/verify_weights.py --weights-root weights --variant pi05
```

可选模型：`pi0`、`pi05`、`pi0_ft`、`pi05_ft`、`temporal_bc`、`dvat_bc`、`fastwam`。`--model all` 会下载全部，所需容量见根目录模型表。`pi0`/`pi05` 专指本发布的 TVLA；微调对比模型放在 `baselines/`，原始预训练模型见上游下载指南。

Orbax 的 `checkpoint/` 内所有文件构成一个完整检查点，不能只下载某一个 `ocdbt` 数据块。JSON 归一化和配置必须与该权重配套。检查点为完整策略参数；不用额外下载原始 π₀/π₀․₅ 基座。Fast-WAM 发布文件已包括微调后的 VAE、文本编码器和动作策略，另附 UMT5 tokenizer。

## 4. 最小真实数据推理

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py --weights-root weights --variant pi05 \
  --input examples/observation.npz --output outputs/tvla_pi05.json
CUDA_VISIBLE_DEVICES=0 python infer.py --weights-root weights --variant pi0 \
  --input examples/observation.npz --output outputs/tvla_pi0.json
```

该 NPZ 来自 Val 的全局样本 20，来源清单 SHA256 与原训练一致，具体字段及哈希见 `examples/observation.json`。输出为 `[1,10,3]`，单位 m/s，预测 t+1 至 t+10，每步间隔 0.1 秒。随机种子固定为 17，与冻结评测入口一致。`warm_call_s` 是当前机器实测，不等同于论文表格 FPS。

```bash
# 微调 OpenPI 对比模型
CUDA_VISIBLE_DEVICES=0 python infer.py --weights-root weights --variant pi0_ft
CUDA_VISIBLE_DEVICES=0 python infer.py --weights-root weights --variant pi05_ft
# 其他模型；先下载对应模型
CUDA_VISIBLE_DEVICES=0 python infer_baseline.py --weights-root weights --model temporal_bc
CUDA_VISIBLE_DEVICES=0 python infer_baseline.py --weights-root weights --model dvat_bc
CUDA_VISIBLE_DEVICES=0 python infer_baseline.py --weights-root weights --model fastwam
```

各命令默认会覆盖相同的输出文件，比较多个模型时应传不同的 `--output`。D-VAT-BC 是监督学习的 actor 架构适配，不是原论文 SAC 训练的原生控制器。Temporal BC 从头训练。

## 5. 下载真正训练使用的数据

```bash
python scripts/download_data.py --group primary --output-dir /your/download/etrack
python /your/download/etrack/restore_dataset.py \
  --download-dir /your/download/etrack --output-dir /your/data/etrack --group primary
```

请使用新的空输出目录。`primary` 已包括八类原始序列、当前 reference/文本等 sidecar、训练清单、缓存、归一化及 split。TVLA 主模型不需要 `experiment_xyz_yaw`，该目录属于 FoV/主动转向 A/C 消融；重现消融才用 `--group all`。ZIP 的 `.part-*` 是有序字节分块，不能把单块当成独立 ZIP 解压；恢复脚本会校验并跨分块读取。

从自己的恢复目录生成新的真实推理样本：

```bash
python scripts/prepare_example.py --data-root /your/data/etrack --split val \
  --index 20 --output examples/my_observation.npz
CUDA_VISIBLE_DEVICES=0 python infer.py --weights-root weights --variant pi05 \
  --input examples/my_observation.npz --output outputs/my_prediction.json
```

## 6. 复算验证集选模指标

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_validation.py \
  --data-root /your/data/etrack --weights-root weights --variant pi0 \
  --samples 2048 --output outputs/val_pi0.json
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_validation.py \
  --data-root /your/data/etrack --weights-root weights --variant pi05 \
  --samples 2048 --output outputs/val_pi05.json
```

使用固定均匀抽取的 2,048 个 Val 样本和有效未来动作掩码，不把 GT 动作输入策略。检查点记录与本次复算分别为：π₀ 0.05247660 / 0.05246806 m/s；π₀․₅ 0.05033682 / 0.05028366 m/s。两者通过 `rtol=0.002, atol=0.0001` 验证。完整结果见 `verification/validation_*.json`。这些是验证集速度 MAE，不是 150 条测试场景的 ADE、ATF 或 SR。

## 7. 接入实时观测

```python
from tvla.policy import Policy
from tvla.stream import EpisodeObservations, first_control_velocity

policy = Policy("weights", variant="pi05")
episode = EpisodeObservations(first_erp_rgb, initial_bbox_xyxy, instruction)
# 每个 10 Hz capture 都调用 observe，包括推理尚未完成时；每个新 episode 重建缓存。
sample = episode.observe(current_erp_rgb, timestamp_s, measured_velocity_xyz_mps)
actions = policy.predict([sample])[0]
command = first_control_velocity(actions, max_speed_mps=6.0)
```

ERP 为 RGB uint8、完整球面 2:1 图像，缩放至 448×224。reference 使用初始图的目标框扩张 2.5 倍、水平环绕、224×224 letterbox，并固定整个 episode。输入仅使用自机实测速度、语言、当前和两个过去观测；不使用后续目标框、目标真值坐标或未来图像。π₀ 的状态通过连续状态投影输入，π₀․₅ 通过离散文本 token 输入；不能交换其 tokenizer/state 处理方式。动作与状态坐标均为初始航向系：x 前、y 右、z 上，航向固定。GTS 分支保存在检查点中，但动作推理不执行它。

在线控制执行第一条速度，并由低层控制器保持航向。论文实时延迟协议还要求 30 Hz 物理时钟、10 Hz 观测、仅一个待处理预测、旧命令保持到新命令生效，详见 `ONLINE_PROTOCOL.md`。
