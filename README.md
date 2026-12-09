# AD-DINOv3: Enhancing DINOv3 for Zero-Shot Anomaly Detection with Anomaly-Aware Calibration

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2509.14084-b31b1b.svg)](https://arxiv.org/abs/2509.14084)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

![](asset/comparison.png)

## 论文冻结基线与 LD 全量复盘

论文定稿采用 **Coreset32 + fresh T3（`dual_hr`，无 Flow）**。见[基线主表与锁定口径](docs/paper_final_baseline.md)、
[论文框架](论文框架.md)、[消融](消融试验.md)和[对比](对比实验.md)。
用 [`run_coreset32_ld_report.sh`](run_coreset32_ld_report.sh) 从封存结果导出 [LD 251 张全量离线报告](docs/coreset32_ld_full_report.md)，无需重训或推理。

## 高分辨率 × 残差特征四组消融

独立入口 [`run_exp_factorial_ablation.sh`](run_exp_factorial_ablation.sh) 自动运行：
原图特征/残差特征 × 仅整图/整图加局部。四组使用相同约束器、Flow、文本差分和固定融合权重，
禁止距离回退，分别报告纯视觉与完整结构指标。实验设计、运行命令及自动填写的结果表见
[`消融试验.md`](消融试验.md)。旧实验入口与结果保留。

## Residual-first normal-reference / high-resolution / text-delta experiment

新增独立入口 [`run_exp_residual_text.sh`](run_exp_residual_text.sh)：冻结原始预训练 DINO，
查询与全部 K 张正常参考先匹配相减，再进行残差分布学习与冻结 CLIP 文本差异对齐。
全局/局部各自检测后晚融合；不使用旧 Base/HFA 分数直通，不运行 RL/VLM，不改写旧缓存。
包含全局/高分辨率距离、残差、文本及融合8组、源类别留出选模、目标预测先封存再评价及断点恢复。
完整运行、续训、可选源区域语义标注和结果说明见 [`docs/residual_first_hr_text.md`](docs/residual_first_hr_text.md)。

```bash
GPU_IDS=0,1 REFERENCE_COUNT=4 EPOCHS=15 TRAIN_UNTIL_EPOCH=5 \
  DINO_WEIGHTS=./dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  CLIP_WEIGHTS=./CLIP/ckpt/ViT-L-14-336px.pt \
  bash run_exp_residual_text.sh
```

此设置允许目标正常支持，不是无参考零样本；二值mask默认仅训练通用异常方向，不宣称细粒度缺陷语言理解。


## Abstract
Zero-Shot Anomaly Detection (ZSAD) seeks to identify anomalies from arbitrary novel categories, offering a scalable and annotation-efficient solution. Traditionally, most ZSAD works have been based on the CLIP model, which performs anomaly detection by calculating the similarity between visual and text embeddings. Recently, vision foundation models such as DINOv3 have demonstrated strong transferable representation capabilities. In this work, we are the first to adapt DINOv3 for ZSAD. However, this adaptation presents two key challenges: (i) the domain bias between large-scale pretraining data and anomaly detection tasks leads to feature misalignment; and (ii) the inherent bias toward global semantics in pretrained representations often leads to subtle anomalies being misinterpreted as part of the normal foreground objects, rather than being distinguished as abnormal regions. To overcome these challenges, we introduce AD-DINOv3, a novel vision-language multimodal framework designed for ZSAD. Specifically, we formulate anomaly detection as a multimodal contrastive learning problem, where DINOv3 is employed as the visual backbone to extract patch tokens and a CLS token, and the CLIP text encoder provides embeddings for both normal and abnormal prompts. To bridge the domain gap, lightweight adapters are introduced in both modalities, enabling their representations to be recalibrated for the anomaly detection task. Beyond this baseline alignment, we further design an Anomaly-Aware Calibration Module (AACM), which explicitly guides the CLS token to attend to anomalous regions rather than generic foreground semantics, thereby enhancing discriminability. Finally, anomaly localization are achieved by measuring the similarity between adapted visual features and prompt embeddings. Extensive experiments on eight industrial and medical benchmarks demonstrate that AD-DINOv3 consistently matches or surpasses state-of-the-art methods, verifying its effectiveness and broad applicability as a general zero-shot anomaly detection framework.

## Results
![](asset/visualization.png)

## Historical Flow-based network: four-dataset train and test

`run_four_datasets_with_html.sh` is the unified entry for the historical **DINO
residual + constraint/Flow + high-resolution + text** experiment. Default
`PIPELINE_MODE=auto` visualizes the existing v1 results without retraining;
`PIPELINE_MODE=train` trains on VisA, evaluates **MVTec, BTAD, MPDD and LD**, then
automatically builds the same HTML analysis. New training defaults: 15 epochs,
K=4, fixed HR/text fusion, T2 readout and two GPUs. Legacy sealed experiments
remain usable. See [the unified run modes](docs/four_dataset_dashboard.md).

For an already completed `residual_hr_text_four_datasets_v1` run, use
`bash run_build_four_dataset_dashboard.sh` to build an offline interactive HTML
report with dataset/category metrics, good/bad cases, false positives/negatives,
localization errors and text-branch comparisons. Reports render a uniform 10%
sample per dataset/category/image label by default, keep full-cohort summary
metrics, and show one dataset at a time in both galleries. Download and fully
extract `analysis_report.zip` to open `index.html` offline; all required assets
and their checksums are included. The training entry uses the same defaults.
See [HTML analysis](docs/four_dataset_dashboard.md).

To export full-color heatmaps and overlays from existing locked predictions,
run `bash run_render_four_dataset_heatmaps.sh`. It uses CPU/Pillow/NumPy and
provides a downloadable gallery without retraining; see [heatmap export](docs/four_dataset_heatmaps.md).

## Full normal memory + dual residuals, without Flow

`run_full_memory_residual.sh` indexes all eligible normal TRAIN patches by category, layer and view scale.
It keeps the raw nearest-neighbor distance, trains a fresh T3 projection head on the new VisA residuals,
and evaluates four matched readouts on MVTec, BTAD, MPDD and LD. It writes full metrics and a stratified
offline comparison gallery with its resource ZIP. See [the full-memory protocol and command](docs/full_memory_residual.md).

For the smaller **32-normal-image Coreset + freshly trained T3** baseline, run
`bash run_coreset32_residual.sh`. It uses exact nearest-neighbor residuals and a new work directory;
see [the Coreset32 protocol and command](docs/coreset32_residual_fresh_t3.md).

## HR normal-memory comparison

For the **same-DINO five-view HR comparison of the original four normal
references versus PatchCore-style normal memories**, run
`bash run_patchcore_hr_comparison.sh`. It reuses the frozen four-dataset v1
weights/predictions, compares six preset arms (including the exact original four
references and expanded random/coreset controls), calibrates image and pixel
thresholds separately on source normals, and exports full metrics plus a sampled
offline HTML/resource ZIP. No new Flow/Text training is performed. See
[comparison design and one-command run](docs/patchcore_hr_comparison.md).

## LD dataset: older CLIP+DINO / MARA frozen-model test

For **the historical Base versus the two sealed LD distance/residual methods**,
run `run_ld_base_comparison.sh`. It recovers only the Base predictions, calibrates
on the original VisA normal cohort, and exports three-method metrics plus separate
Base-vs-distance and Base-vs-residual offline pages and one complete ZIP.
See [the frozen Base comparison](docs/ld_base_comparison.md).

`run_test_ld.sh` evaluates the prepared LD dataset with an existing CLIP+DINO
Base or MARA checkpoint. It preserves the trained network and checkpoint gate
settings, verifies the data, resumes completed categories, and exports CSV/JSON,
heatmaps and `ld_test_report.zip`. No training or VLM is run.
Pass the actual checkpoint file/directory as `WEIGHT_PATH`; see
[LD preparation and one-command evaluation](docs/ld_dataset.md#一体化测试现有网络).
Single-label image AUROC is reported as N/A and excluded from its valid-category
macro average; pixel metrics explicitly use box-derived annotation masks.

## Quick Start 
### 1. Installation  
```bash
git clone https://github.com/Kaisor-Yuan/AD-DINOv3.git
cd AD-DINOv3
conda create -n AD-DINOv3 python=3.10  
conda activate AD-DINOv3  
pip install -r requirements.txt  
```
### 2. Datasets
The datasets evaluated in our paper include MVTec AD, VisA, MPDD, BTAD, ISIC, CVC-ColonDB, CVC-ClinicDB, TN3K. Please organize the datasets as follows:
```
./Data/Industrial_Datasets/
├── MVTecAD/
│ ├── bottle/
│ │ ├── test/
│ │ │ ├── broken_large/
│ │ │ ├── ...
│ │ │ └── good/
│ │ └── ground_truth/
│ │   ├── broken_large/
│ │   ├── ...
│ │   └── contamination/
│ ├── ...
│ └── zipper/
│
├── VisA_20220922/
│ ├── candle/
│ ├── ...
│ └── pipe_fryum/
│
├── MPDD/
│ ├── bracket_black/
│ ├── ...
│ └── tubes/
│
└── BTech_Dataset_transformed/
  ├── 01/
  ├── ...
  └── 03/

./Data/Medical_Datasets/
├── ISIC/
│ └── 01/
├── CVC-ColonDB/
│ └── 01/
├── CVC-ClinicDB/
│ └── 01/
└── TN3K/
  └── 01/
```

Put all the industrial datasets under ``./Data/Industrial_Datasets`` and Medical datasets under ``./Data/Medical_Datasets``. Please see the specific details in ``./Datasets/__init__.py``

### 3. Training & Evaluation
```bash
# training
python train.py --result_path $save_path --device $device --dataset $dataset
# evaluation
python test.py --result_path $save_path --dataset $dataset
# (Optional) we provide bash script for evaluating all the datasets
bash test.sh
```

### 4. Restored Mainline: CLIP + DINO

`run_exp.sh` now defaults to `BASE_ARCH=clip_dino` and runs the existing
`train_mara_visa.sh` pipeline: original dual-tower base -> MARA -> target tests.
This restores the architecture/entry point, not the exact numerical results of
an old checkpoint. The base trainer, HFA and semantic-anchor defaults are unchanged.
For strict reproduction, reuse the previously evaluated dual-tower checkpoint
and match its data/preprocessing settings. Single-tower checkpoints are rejected.

```bash
# Train the original base, then MARA, then evaluate.
nohup env BASE_ARCH=clip_dino RUN_BASE=1 RUN_MARA=1 RUN_TEST=1 \
  RUN_VLM_CACHE=0 RUN_VLM_DISTILL=0 GPU_IDS=0,1 NPROC_PER_NODE=2 \
  bash run_exp.sh > nohup_clip_dino_mara.out 2>&1 &

# Prefer this for reproducing a known base (replace the checkpoint path).
nohup env BASE_ARCH=clip_dino RUN_BASE=0 RUN_MARA=1 RUN_TEST=1 \
  RUN_VLM_CACHE=0 RUN_VLM_DISTILL=0 \
  BASE_CKPT=./checkpoint/base_visa_hfa3_xxx/ckpt/14.pth \
  GPU_IDS=0,1 NPROC_PER_NODE=2 \
  bash run_exp.sh > nohup_clip_dino_resume.out 2>&1 &
```

The original dual-tower **base trainer is single-GPU**, MARA uses two-GPU DDP,
and evaluation distributes target datasets across GPUs. Do not launch the
original `train.py` with torchrun: it does not implement DDP. Target checkpoint
selection defaults to the final epoch, not the highest target-test score.

### Frozen MARA gate sweep (G, dual 24 GB GPUs)

Use `run_exp_mara_gate_sweep.sh` for the corrected-state, frozen-checkpoint
threshold scan. It reuses verified old Base caches, runs independent GPU workers
with batch/OOM backoff, audits empty GT consistently, overlaps CPU metrics with
GPU work, and writes a small `gate_report.zip` rather than large prediction NPZs.
No training or VLM is run. G0-G4 scan 0/-0.01/-0.03/-0.05/-0.10; a bypass arm
and an explicit legacy-transition reference isolate the two interventions.
See [the protocol and complete two-4090 nohup command](docs/mara_gate_sweep.md).

### Frozen MARA early-stop diagnosis (A/B)

Use run_exp_mara_diagnose.sh with ONE explicit MARA checkpoint file:

    nohup env MARA_CKPT=./checkpoint/YOUR_MARA_RUN/ckpt/mara_epoch_029.pth \
      GPU_IDS=0,1 WORK_DIR=./checkpoint/mara_early_stop_ab_corrected_v2 \
      bash run_exp_mara_diagnose.sh > nohup_mara_early_stop_ab.out 2>&1 &

Experiment A records actions, quality components, costs, discounted returns,
STOP/inactive output drift and frozen-checkpoint policy-gradient probes.
Experiment B pairs D0-D3 (normal/forced continuation x original/bypassed gain
acceptance). Spatial fusion gates remain intact. Base evidence is exported once
per image and reused by all arms; there is no retraining, VLM call, target
checkpoint selection. Protocol v2 uses corrected no-op state semantics;
historical v1 results remain tied to their original code revision. Results are diagnostic.
See [protocol, outputs and resume settings](docs/mara_early_stop_ab.md).

Dual-tower **direct VLM ROI review is now available** through the separate
`run_exp_dual_vlm.sh` entry point below. Dual-tower VLM distillation/MARA integration
is still not implemented. Old single-tower VLM flags on `run_exp.sh` fail explicitly.
See [dual-tower VLM feasibility and ablations](docs/dual_tower_vlm_plan.md).

**Small-defect local review (new):** use `bash run_exp_dual_vlm_local.sh` with
the same dual-tower `BASE_CKPT`. It crops context/detail from the original image,
reviews ONE candidate per VLM request, and only changes compact candidate masks.
Default: enhancement only, at most 0.5% image area per candidate / 2% total;
no Base/MARA retraining. Normal TRAIN references and suppression comparisons
are opt-in. The old multi-ROI script stays available as a baseline.
See [the local-review launch command, P0/P1 ablations and diagnostic definitions](docs/local_vlm_experiment.md).

### 5. Dual Tower + VLM ROI Review (frozen-model pilot)

This experiment does NOT retrain Base or the 8B VLM, and bypasses MARA. It first
exports CLIP+DINO maps and four candidate ROIs per sample, exits all dual-tower
workers, runs one image-only FP8 VLM per GPU on disjoint shards, then unloads
the VLM and computes CPU metrics. Continue using the original training conda
environment plus the isolated `sra_vlm` environment; no new model is needed.

```bash
conda activate qfg_addino
nohup env \
  BASE_CKPT=/mnt/qfg/Tate_qfg/SRA-DINO/checkpoint/base_visa_hfa3_20260908_225850/ckpt \
  WORK_DIR=./checkpoint/dual_vlm_visa_pilot_v1 \
  DATASETS=visa MAX_PER_CATEGORY=40 \
  GPU_IDS=0,1 EXPORT_BS=4 \
  VLM_PYTHON=/root/miniconda3/envs/sra_vlm/bin/python \
  VLM_MODEL_ID=/mnt/qfg/Tate_qfg/models/Qwen3-VL-8B-Instruct-FP8 \
  CC=/usr/bin/gcc CXX=/usr/bin/g++ \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  VLM_GPU_MEMORY=0.70 VLM_IMAGE_SIZE=512 VLM_MAX_MODEL_LEN=4096 VLM_MAX_TOKENS=512 \
  VLM_HEATMAP=0 CALIBRATION_ALPHA=0.5 VLM_CONFIDENCE_THRESHOLD=0.8 \
  bash run_exp_dual_vlm.sh > nohup_dual_vlm_visa_pilot_v1.out 2>&1 &
```

- A checkpoint directory selects the highest **numeric** epoch filename and
  prints the resolved path; a MARA or single-tower checkpoint is rejected.
- The default pilot samples up to 40 images per VisA category with a fixed
  seed. It is a development diagnostic, NOT independent validation if these
  images were used to train Base. The sample is not selected by model score.
- After fixing settings using appropriate source data, full target evaluation
  uses the same command with `DATASETS="mvtec btad mpdd" MAX_PER_CATEGORY=0`
  and **a new** `WORK_DIR=./checkpoint/dual_vlm_targets_v1` and log filename.
  Do not tune calibration parameters on those target test results.
- There are no normal-reference inputs. Query/source label-bearing paths and
  GT masks are never placed in the VLM prompt. `VLM_HEATMAP=1` is a separate
  hint ablation and requires a new work directory.
- Confidence is an uncalibrated eligibility filter, NOT a calibrated defect
  probability. Accepted votes modify ROI log-odds by at most `CALIBRATION_ALPHA`
  with tapered edges. Uncertain, low-confidence or invalid reviews retain Base.
- `results/metric_vlm.txt`, `metrics.csv`, and `metrics.json` compare `base`,
  `vlm_image` (only the image score changes), `vlm_region` (ROI map and derived
  image score change), and `control_shrink` (non-VLM ROI suppression).
  Image scores are map maxima, matching `test_mara.py`; map normalization is
  `none`. Best-F1 is a test-set reporting statistic, not a deployable threshold.
- Results also report candidate pixel recall, decisive ROI accuracy/coverage,
  mean query latency, invalid responses and FP/FN counts at a fixed diagnostic
  threshold of 0.5. This is inference-time VLM usage even though results are cached;
  do not report it as a VLM-free deployed detector.
- Rerun the **same command** to resume atomically completed samples. A lock
  prevents simultaneous use of one work directory; changed settings/weights
  are rejected. `RUN_EXPORT=0` skips an already sealed export, `RUN_REVIEW=0`
  skips an already complete review. No missing reviews are silently ignored;
  more than 5% invalid responses fail evaluation by default.
- Runtime settings are frozen in `config.json` before evaluation, with a Base
  SHA256 and local VLM weight size/mtime signature. Do not edit cache files or
  move/change source data during a run. Ensure disk space for full-resolution
  probability maps, query PNGs and evaluation masks.

GPU availability/CC/Triton checks run before export. Failed worker stages stop
the pipeline; no later training stage starts. On interruption, verify the old
workers have exited with `nvidia-smi` before restarting. Real dual-4090 FP8
capacity/throughput must be checked on the server; CPU/mock tests do not establish it.

### 6. Retained Ablation: DINO Single Tower + Qwen3-VL FP8 Teacher

In this explicitly selected ablation, the deployed detector is a language-free DINO single tower. During
training only, two independent `Qwen3-VL-8B-Instruct-FP8` workers inspect the
query, a same-category normal reference, the DINO heatmap, and proposed ROIs.
Their JSON decisions are cached and distilled into a small semantic decision
head. The 8B VLM is then unloaded before DDP distillation and MARA training, so
the final detector does not require vLLM or the VLM weights.

```bash
# One-time CUDA 12.8 VLM environment. Keep it separate from the training env.
conda create -n sra_vlm python=3.10 pip -y
conda activate sra_vlm
python -m pip install -U uv
uv pip install --python "$(which python)" -r requirements-vlm.txt --torch-backend=cu128
python -c "import torch,vllm; print(torch.__version__, torch.version.cuda, vllm.__version__, torch.cuda.is_available())"
conda activate qfg_addino

# Base -> two FP8 cache workers -> semantic distillation -> MARA -> tests.
nohup env GPU_IDS=0,1 NPROC_PER_NODE=2 \
  VLM_PYTHON=/root/miniconda3/envs/sra_vlm/bin/python \
  bash run_exp_dino_single.sh > nohup_dino_qwen3vl_mara.out 2>&1 &
```

The default protocol trains with labeled VisA source images and evaluates on
MVTec AD, BTAD, and MPDD. Do not report VisA as an unseen target in this setup.
Base, semantic-head, and MARA training use the original environment and
two-GPU DDP. VLM caching uses the isolated `sra_vlm` environment and is not
tensor parallel: GPU 0 and GPU 1 each run a complete FP8 model on a disjoint,
resumable data shard. Cross-dataset evaluation assigns datasets across GPUs.

Useful stage controls:

```bash
# Reuse an existing base and VLM cache, then distill/train/test.
nohup env RUN_BASE=0 RUN_VLM_CACHE=0 \
  BASE_CKPT=./checkpoint/dino_single_visa_xxx/ckpt/single_epoch_14.pth \
  VLM_CACHE_PATH=./checkpoint/vlm_teacher_xxx/qwen3_vl_fp8_decisions.jsonl \
  GPU_IDS=0,1 NPROC_PER_NODE=2 \
  bash run_exp_dino_single.sh > nohup_resume_vlm_mara.out 2>&1 &

# Skip the VLM route entirely and retain the original DINO-only baseline.
RUN_VLM_CACHE=0 RUN_VLM_DISTILL=0 GPU_IDS=0,1 NPROC_PER_NODE=2 bash run_exp_dino_single.sh
```

Alternatively, `BASE_ARCH=dino_single bash run_exp.sh` selects this ablation.
`run_exp_dino_single.sh` defaults to 70% GPU allocation per VLM worker. The image-only
teacher disables video profiling and CUDA graphs, permits one request at a time,
and sets `max_num_batched_tokens` to `VLM_MAX_MODEL_LEN` (4096 by default).
`VLM_IMAGE_SIZE` (512 by default) controls input thumbnails and the pixel-area
cap (`VLM_IMAGE_SIZE ** 2`) in both Qwen preprocessing and vLLM profiling.
Eager execution reduces startup overhead but may reduce peak throughput.

If startup reports **negative available KV cache memory**, lowering
`VLM_GPU_MEMORY` makes that budget smaller, not larger. First check the log
shows `video: 0`, `max_num_seqs: 1`, and `enforce_eager: True`. If still needed,
try `VLM_GPU_MEMORY=0.80` only when sufficient memory remains for DINO and no
unrelated jobs occupy the cards. Conversely, an error saying **free memory is
less than desired utilization** requires freeing competing allocations or
lowering the budget. Neither setting guarantees that all workloads fit.

Triton also requires a system C compiler even with eager execution. On
Ubuntu/Debian install `build-essential` (as root or with sudo), and optionally
pass `CC=/usr/bin/gcc CXX=/usr/bin/g++` in the `nohup env` command. This is a
system dependency, not a package in `requirements-vlm.txt`.

A failed cache shard is append-only and resumable by rerunning with the same
`BASE_CKPT`, teacher settings and `VLM_WORK_DIR`. Use a new work directory if
changing teacher inputs after valid decisions have already been cached. The
merged cache must cover at least 95% of source samples before distillation starts.

To run the code, please download the pretrained weights and place them in the specified directories:

| ✅ **Pretrained Model** | 🌐 **Source Link** | 📁 **Destination Path** |
|:-----------------------:|:------------------|:------------------------|
| **OpenCLIP ViT-L-14-336px** | [🔗 OpenCLIP Checkpoints](https://github.com/mlfoundations/open_clip) | `./CLIP/ckpt/` |
| **Meta AI DINOv3 (vitl16_pretrain_lvd)** | [🔗 DINOv3 Official Weights](https://github.com/facebookresearch/dinov3) | `./` *(project root)* |


## Controlled MARA diagnostics and reward retraining

`run_exp_mara_gate_sweep.sh` runs the frozen gate sweep with shared Base caches
and a unified GT audit. See [experiment G](docs/mara_gate_sweep.md).

`run_exp_mara_reward.sh` runs the paired R0/R1/R2 classification-reward ablation
on two independent GPU workers. All arms use fresh matched initialization,
source-only training, the same frozen Base, and a fixed final epoch. It reuses
G caches and produces a small `reward_report.zip`, excluding checkpoints and
large evidence tensors. See [experiment R and the nohup command](docs/mara_reward_experiment.md).

`run_exp_mara_ppo.sh` runs the new **on-policy PPO + V** controller and a matched
zero-value-baseline MC control on two independent GPUs. Both share the same
trained, frozen Base/Refiner, use full HR returns, and bypass only the legacy
gain-acceptance veto (spatial fusion stays). Actual behavior states are stored
for PPO; the Refiner is never updated/replayed during optimization. It produces
`ppo_report.zip`, including independent Monte Carlo value checks. The legacy
GRPO/G/R paths are preserved. See [the design and complete nohup command](docs/mara_ppo_experiment.md).

PPO now records every optimizer update and rollout batch, refreshes PNG/HTML
loss/reward/value/policy dashboards each epoch, and saves fixed source-holdout
PRO/FP curves plus step-by-step image/GT/probability/delta/gate/ROI grids.
The final ZIP includes these visuals. Existing runs can be plotted without
retraining: `mara_ppo_experiment.py --stage visualize --work_dir <run> --curves_only`.
See [monitoring and historical backfill](docs/mara_ppo_experiment.md#训练过程可视化与历史结果补画).

`run_exp_mara_locsafe.sh` runs source-only candidate diagnosis **O**, followed by
matched **P0/P1/P2/P3** PPO+V ablations: original reward, no classification reward,
region-balanced hard-background ranking, then a terminal normal-risk constraint.
It keeps Base/Refiner frozen, selects checkpoints on a nested source DEV split,
and evaluates targets only after every training job finishes. Curves, per-step
maps, independent V checks, risk tails and population-separated metrics are in
`locsafe_report.zip`. See [the protocol and dual-4090 nohup command](docs/mara_locsafe_experiment.md).

## Upstream local-semantic localization experiment

**P0+P1 repair:** `run_exp_upstream_repair.sh` reuses the sealed v1 cache read-only,
diagnoses probability-floor damage, and trains constrained heads with source-only
selection and an explicit Base fallback. No VLM regeneration is needed. See
[the P0+P1 protocol and two-GPU command](docs/upstream_P0_P1.md).

`run_exp_upstream_localization.sh` trains **new dense localization heads** on
frozen CLIP+DINO features, with and without full-coverage local VLM descriptions.
It preserves the old Base and fixed downstream-review experiments and does not
run MARA. The default is supervised VisA-source training and held-out MVTec
evaluation, not unsupervised VisA training. See
[the protocol, two-GPU nohup command and result guide](docs/upstream_localization.md).

## Stage-one high-resolution and normal-reference experiment

`run_exp_reference_highres.sh` runs a matched **2x2** experiment on frozen CLIP+DINO:
global / global+native-image tiles / normal-reference residuals / both. Four same-budget
heads learn a supervised evidence-to-text interface; frozen global and high-resolution
readouts remain explicit controls. Source-only validation selects epochs, residual
strength and operating thresholds. Reference-assisted arms use known-normal TRAIN
support and are reported separately from single-image zero-shot inference.
The one-command pipeline exports once, trains independent heads across GPUs,
evaluates held-out targets, and writes paired gains and factorial interactions.
See [experiment design, two-GPU command, resume and result guide](docs/reference_highres_experiment.md).

## Citation
If you use this work, please cite:
```
@article{yuan2025ad,
  title={AD-DINOv3: Enhancing DINOv3 for Zero-Shot Anomaly Detection with Anomaly-Aware Calibration},
  author={Yuan, Jingyi and Ye, Jianxiong and Chen, Wenkang and Gao, Chenqiang},
  journal={arXiv preprint arXiv:2509.14084},
  year={2025}
}
```

⭐ Star this repo if you find it useful!

## Frozen-visual text comparison

The pinned current frozen configuration is **T3, 24 paired descriptions, lambda=2**
for every dataset, defined in [`configs/fixed_t3_lambda2_v1.json`](configs/fixed_t3_lambda2_v1.json).
`bash run_fixed_t3_lambda2.sh` publishes its full-cohort metrics and a portable
10% stratified HTML gallery from the completed lambda run, without retraining.
`fixed_text_configuration.py` also exposes frozen-model loading and residual-batch
inference with this exact fusion. This is a development configuration chosen
using the three established target results; new held-out evaluation is needed.
Existing source-selected runs and old training defaults are preserved.
See the fixed configuration results and command in [对比实验.md](对比实验.md).

`run_exp_text_lambda.sh` reuses the completed T1/T2/T3 heads and residual caches
to compare lambda=0/0.1/0.25/0.5/1/2/4, with a source-gated extension to 8.
It selects lambda on source validation only, keeps all target masks, writes
Markdown/CSV comparisons and a fully offline HTML gallery/curves/resource ZIP.
See the lambda protocol and complete command in [对比实验.md](对比实验.md).

For the second, **fixed-visual text comparison**, run `run_exp_text_comparison_v3.sh`
against the completed factorial experiment. It shares one frozen D/Flow and residual
cache across single-delta, ordinary normal/abnormal, and 24-pair mean-delta text heads.
It includes a common visual control, explicit dataset image labels, audited nonzero
masks, and paired text gains. See [design, one-command run and results](对比实验.md).
The previous factorial implementation and sealed artifacts remain unchanged.
If BTAD empty anomaly masks stop evaluation, `run_repair_text_evaluation.sh`
audits and reevaluates locked predictions without retraining. The 11 zero masks
match the author's original ZIP byte for byte. All images and as-provided masks
are included; image labels stay independent of pixel foreground. See the v3
recovery command and official-file hash evidence in [对比实验.md](对比实验.md).

# Three-stage alignment ablations

The new `run_exp_alignment_stages.sh` reads an existing sealed v1 experiment without modifying it,
then runs H1/H2/H3, source-gated teacher/late-fusion T ablations, and frontend-locked R reference ablations.
It records source PRO/AP and diagnostic BCE selectors separately, supports per-epoch resume and fixed-data
multi-seed runs, and keeps target labels evaluation-only. See
[running instructions](docs/alignment_stages_running.md) and the
[experiment protocol](docs/stage1_alignment_three_stage_plan.md). New modes are not parameters of the v1 script.
For the interrupted `2f826ad` residual-parity error, the runner now supports an explicitly audited
`REPAIR_EXPORT=1 START_PHASE=2` recovery that preserves H checkpoints; see the running instructions.
