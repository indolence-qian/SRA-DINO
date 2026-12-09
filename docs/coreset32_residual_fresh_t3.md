# 32 张正常图 Coreset 双残差基线

本实验的 `dual_hr` 已固定为[论文最终基线](paper_final_baseline.md)。若需要这份冻结结果的 LD 全部 251 张可视化，使用 [LD 全量离线导出](coreset32_ld_full_report.md)，不重训也不覆盖四库报告。

用独立新目录 `checkpoint/coreset32_residual_fresh_t3_v1`，不复用全量库实验或旧 Softmax 实验的权重、归一化统计、银行、源残差或预测。默认只读原四库 v1 的 `config.json`、`manifest.json`、`references.json` 以复用测试清单、VisA 划分与原四张参考。若旧清单不可读或不存在，令 `COHORT_DIR=''` 从数据目录新建划分；原四张对照随之变成新选的四张，不能把两个清单的结果当成逐图严格配对。

VisA 和目标 MVTec、BTAD、MPDD、LD 按类别分别从正常 TRAIN 选最多 32 张，排除查询重复内容。数据不足 32 张使用实际数量，至少四张。各 DINO 层独立建立全局/局部库，默认各层两者共保留 4096 个 patch（约 1:4）；每个池确定性预采样最多 8192 个候选，在 64 维随机投影上做贪心 Coreset，保存被选中的原始 1024 维 FP16 patch。四张对照用独立的同预算 Coreset，不是用某个大库里的前四个 patch；`banks/<dataset>__<category>/index.json` 记录实际原图和候选/保留 patch 数。查询时把这两个精简库一次性送入该类别的处理设备，FP32 余弦精确 Top-1，**不使用 Softmax**。

保持图里的残差流程：视觉分取原空间 `q−b*` 的 L2 长度；带符号向量走固定 256 维投影、重新拟合的 VisA 正常 RMS、从随机初始化训练的 T3，与冻结 CLIP 的 24 对文本方向对齐。固定投影不含待训练参数。语义正增量与视觉距离按视图融合，四块局部 Hann 回贴，整图/局部 0.75/0.25。只有预训练 DINO、CLIP 冻结，Flow、MARA 和 VLM 不运行。T3 用 VisA 的缺陷掩码监督；权重、融合系数和阈值不在目标测试集上选择。

| 报告行 | 含义 |
|---|---|
| `four_hr` | 4 张正常图、同预算 Coreset、纯距离、五视图 |
| `full_hr` | 最多 32 张正常图、Coreset、纯距离、五视图；`full` 是报告方法 ID，不表示全量图或全量 patch |
| `dual_hr` | 同一 32 张 Coreset、距离＋fresh T3、五视图 |
| `dual_global` | 同一权重和整图库、距离＋fresh T3、仅整图读出；不是独立整图训练 |

```bash
cd /mnt/qfg/Tate_qfg/SRA-DINO
conda activate qfg_addino
mkdir -p logs

nohup env PIPELINE_MODE=train RUN_LOG_PATH=- GPU_IDS=0,1 \
  COHORT_DIR=./checkpoint/residual_hr_text_four_datasets_v1 \
  WORK_DIR=./checkpoint/coreset32_residual_fresh_t3_v1 \
  NORMAL_COUNT=32 BANK_BUDGET=4096 CANDIDATE_LIMIT=8192 \
  EPOCHS=15 BATCH_SIZE=4 bash run_coreset32_residual.sh \
  >> logs/coreset32_residual_fresh_t3_v1.log 2>&1 &

tail -F logs/coreset32_residual_fresh_t3_v1.log
```

两卡分担建库、源特征和目标推理；T3 训练只用第一张卡。每类主库约 32 MiB，四张对照库另约 32 MiB，源残差和预测文件仍需要额外磁盘空间。新实验会估算所需空间。JuiceFS 若仍报 `Input/output error`，优先将新 `WORK_DIR` 放到容量足够的节点本地 SSD（保留项目 `logs/`）；原图或权重不可读仍需恢复挂载。相同参数在**本次新目录**中重启可续跑，本次 T3 已封存后自动跳过源残差数组扫描。

报告出现在 `reports/sample10/`，下载 `coreset32_residual_report.zip` 后完整解压打开 `index.html`。全量指标不抽样，图库按类别和图像标签分层约 10%。支持可视化原图、GT、两方法热图、误报/漏报和定位；LD 使用框派生标签，空 mask 保留图像标签。配置或采样预算改变时使用新目录。`PIPELINE_MODE=report` 只重建本次已封存预测的 HTML/ZIP。
