# 32 张正常图离线库与固定 T3 高分辨率基线

本实验沿用 v1 的 MVTec、BTAD、MPDD 和 LD 测试清单。每类从训练目录按固定种子选择最多 32 张去重正常图，并排除与原查询清单图像内容一致的文件。正常图不足 32 张的类别使用实际可用数量，报告记录各类入库图数和保留 patch 数。

冻结的 DINOv3 分别编码整图和从原图裁出的四个局部视图。同一类的各 DINO 层分别建立整图库与局部库，每层两库合计默认保留 4096 个 coreset patch。对于查询 patch，使用同层同尺度库的全部余弦相似度计算 Softmax 权重，温度默认 0.07。归一化的查询向量减去加权正常原型，得到保留方向的视觉残差。固定 T3 投影头将残差与 24 对、每对 3 个模板构成的文本方向对齐，沿用 T3 的输入 RMS、分数归一化和正向响应。四个局部图映射回原坐标后平均重叠区域，最后以 `0.75 × 整图 + 0.25 × 局部` 生成异常图。

实验复用 `text_comparison_v1` 的 seed42、through15 快照所选第 9 轮 T3 权重。原始 T3 父实验需要保留 `config.json`、`manifest.json` 和 `normal_stats.json`。父实验迁移过时可用 `TEXT_PARENT_DIR` 指定新位置。测试清单仍使用其中记录的绝对路径，正常训练目录默认为项目数据集配置，可用 `DATA_ROOTS_JSON` 覆盖，例如 `{"ld":"/path/to/LD"}`。

固定 T3 的视图输出重新在原 VisA 正常校准集上设定图像与像素阈值，默认分位分别为 95% 和 99%，对应严格大于阈值的判定口径。目标数据集的实际误报率由各自的测试集统计。预测全部锁定后才读取测试标注。LD 使用框派生标注，空像素标注保留原图像标签，单类别 AUROC 显示为缺失值。

## 服务器运行

```bash
cd /mnt/qfg/Tate_qfg/SRA-DINO
git pull --ff-only origin main
conda activate qfg_addino
mkdir -p logs
nohup env GPU_IDS=0,1 \
  COHORT_DIR=./checkpoint/residual_hr_text_four_datasets_v1 \
  TEXT_WORK_DIR=./checkpoint/text_comparison_v1 \
  WORK_DIR=./checkpoint/coreset_t3_hr_v1 \
  bash run_coreset_t3_hr.sh > logs/coreset_t3_hr_v1.log 2>&1 &
```

单卡使用 `GPU_IDS=0`。保持相同设置和 `WORK_DIR` 重跑会复用已完成的银行、校准和预测。改动温度、采样预算或分片时使用新的 `WORK_DIR`。

报告入口为 `checkpoint/coreset_t3_hr_v1/reports/HTML_ANALYSIS.html`。下载同目录下的 `coreset_t3_hr_report.zip`，完整解压后打开 `index.html`。报告按数据集展示全量指标和按数据集、类别、正常或异常标签等距抽样的图库，默认每层约 10%，至少一张。`per_image.csv` 包含全量逐图结果。`gallery.html` 提供独立图库入口。

已有锁定预测及评价时，可以单独重新生成报告。

```bash
PIPELINE_MODE=report SAMPLE_FRACTION=0.1 WORK_DIR=./checkpoint/coreset_t3_hr_v1 \
  bash run_coreset_t3_hr.sh
```
