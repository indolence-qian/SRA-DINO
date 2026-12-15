# 双分支消融实验 · 单张 RTX 4090 加速版

适用于两张 24 GB 显卡的独立 Linux 服务器。入口通过 `nvidia-smi` 取得 0 号卡的 UUID，将它作为唯一可见的 CUDA 设备。未安装 `nvidia-smi` 时按 PCI 顺序选择 0 号卡。1 号卡不参与计算，显存不合并。请避免与占用 0 号卡的旧实验同时启动。

## 一体化运行

```bash
(
  set -e
  cd /mnt/qfg/Tate_qfg/SRA-DINO
  git pull --ff-only origin main
  conda activate qfg_addino
  mkdir -p logs
  LOG=logs/coreset32_branch_4090.log
  nohup env RUN_LOG_PATH=- PIPELINE_MODE=run \
    FINAL_DIR=/mnt/qfg/coreset32_residual_fresh_t3_v1 \
    WORK_DIR=/mnt/qfg/coreset32_branch_4090_v2 \
    GPU_TARGET_GIB=15 GPU_RESERVE_GIB=3 MAX_BATCH=48 \
    DECODE_WORKERS=6 CPU_THREADS=6 QUERY_CHUNK=8192 \
    SAMPLE_FRACTION=0.1 MAX_SIDE=384 \
    bash run_coreset32_branch_4090.sh >> "$LOG" 2>&1 </dev/null &
  PID=$!
  echo "PID=$PID"
  tail --pid="$PID" -n 40 -F "$LOG"
)
```

首次运行的压缩包为 `/mnt/qfg/coreset32_branch_4090_v2/reports/sample10_w384/coreset32_branch_ablation.zip`，完整解压后打开 `index.html`。再次生成会追加版本后缀，请以日志末尾为准。每次运行均向项目根目录的 `logs/coreset32_branch_4090.log` 追加记录。

## 如何检查显存与速度

另开终端查看 0 号卡。

```bash
nvidia-smi -i 0 --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.free --format=csv -l 1
```

| 日志字段 | 含义 |
| --- | --- |
| `batch`、`views` | 当前批次的原图数及视图数，每张原图对应整图与四张局部图 |
| `active_peak` | 当前批次中 PyTorch 已分配给计算张量的显存峰值 |
| `reserved_peak` | PyTorch 分配器预留峰值，包含可以复用的缓存 |
| `inference` | 本批推理吞吐量，单位为原图每秒，不包含报告写盘 |
| `Selected` | 探测结束后采用的批量大小及候选实测速率 |

- 显存目标为 15 GiB。启动时根据当前空闲显存减去 3 GiB 设置进程分配器上限，其他进程仍可能改变可用空间。先使用最多四张真实待测图探测每图显存开销，随后比较两档有效批量，优先在实测计算峰值至少 10 GiB 的候选中选择吞吐量较高的一档。`MAX_BATCH=48` 表示最多 48 张原图、240 个视图。显存不足时自动缩小批次并从同一张图重试。
- 小类别、尾批、缓存复用及 CPU 校准和打包阶段可能低于 10 GiB。仅重建报告时不加载模型。显存峰值、整卡显存和 GPU 计算利用率是不同指标，脚本不分配无用张量维持显存占用。
- 多线程提前读取和解码图片。保留原视图几何、冻结模型、图像哈希及单视图卷积与 MLP 输出投影计算形状。其余骨干网络运算合批，按类别使用同一个正常参照库，跳过不参与本次评分的四图对照检索。批量与硬件变化仍可能造成浮点差异，原始距离、原始融合和贡献占比沿用锁定预测，报告列出补算误差。
- 新增方案的目标域像素排序在 GPU 上一次完成，复用同一次排序计算 AP、AUROC、F1 和 AUPRO。保留完整评价网格和全部不同阈值，显存不足时该项回退到原 CPU 评价。源域验证、阈值、图像标签和报告判定口径见[原消融实验说明](coreset32_branch_ablation.md)。
- 不重新训练。新目录首次运行补算缺失的分支响应，后续自动复用本目录的逐图缓存与分项指标。`PIPELINE_MODE=report` 仅重建报告。旧版 `run_coreset32_branch_ablation.sh` 和 v1 工作目录独立保留，请勿将两个入口指向同一缓存目录。图库默认按数据集、类别及正常或异常标签分层等距抽取 10%，所有指标仍按全量评价。
