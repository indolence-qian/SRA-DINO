# 冻结 T3 的 Softmax 与最近邻残差对照

两组共享 `coreset_t3_hr_v1` 的原始测试清单、VisA 正常 CAL、DINO 和 T3 权重、投影前归一化与投影后 RMS、同层同尺度的 Coreset bank 文件、正响应和五视图高分辨率融合。Softmax 组直接读取已锁定的分数和评价。最近邻组对归一化 patch 计算余弦相似度，取最高相似度的库 patch 构造带符号残差，并将向量送进同一份冻结 T3。相似度并列时采用库内首个 patch。

最近邻组复用源端正常 CAL 的图像，按原先的 `higher` 分位数规则分别确定图像、像素阈值。两组的最终图像得分均为融合异常图的最大值，判断使用严格大于阈值。全量目标预测锁定后读取 GT；空 mask 保留异常图像标签，LD 的 GT 来自框标注。

数据集表同时提供目标误报预算下的事后召回。预算为 `floor(源目标图像FPR × 目标正常图数)`，每个方法以自身分数实现相同的误报上限，并列分数可能使实际 FP 更低。这个诊断使用了目标正常图标签，部署工作点使用独立的源校准阈值。

## 服务器运行

```bash
cd /mnt/qfg/Tate_qfg/SRA-DINO
git pull --ff-only origin main
conda activate qfg_addino
mkdir -p logs
nohup env GPU_IDS=0,1 \
  SOFT_WORK_DIR=./checkpoint/coreset_t3_hr_v1 \
  WORK_DIR=./checkpoint/coreset_t3_matching_ablation_v1 \
  bash run_coreset_t3_matching_ablation.sh \
  > logs/coreset_t3_matching_ablation_v1.log 2>&1 &
```

单卡设 `GPU_IDS=0`。`SOFT_WORK_DIR` 指向原实验目录，需保留其中的 `banks`、`cal`、`eval`、`thresholds.json` 和配置，以及配置所引用的原图、DINO 权重和固定 T3 文件。旧软组的评价若缺失，可从锁定预测补算。恢复执行时保持相同的 GPU 数和工作目录。

下载 `checkpoint/coreset_t3_matching_ablation_v1/coreset_t3_matching_report.zip` 并完整解压后打开 `index.html`。数据集表与逐图 CSV 均为全量。图库默认按数据集、类别和正常／异常标签等距抽样约 10%，提供原图、GT、两组热图、叠加和像素误差。所有资源均在包内。

已有两组锁定结果和评价后，用 `PIPELINE_MODE=report` 重新生成报告。

```bash
PIPELINE_MODE=report SAMPLE_FRACTION=0.1 WORK_DIR=./checkpoint/coreset_t3_matching_ablation_v1 \
  bash run_coreset_t3_matching_ablation.sh
```
