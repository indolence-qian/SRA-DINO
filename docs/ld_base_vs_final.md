# LD 五方案对照与 DINO 逐层定位诊断

历史基线采用项目归档的 `checkpoint/base_visa_hfa3_20260908_225850/ckpt/14.pth`，即 CLIP+DINO 双塔的第一阶段 Base。默认对照左侧为历史基线，右侧为冻结的 Coreset32 最终基线。报告同时保留 4 张正常参考、最多 32 张正常参考和无高分辨率局部图像三组对照。

以冻结最终基线的 manifest 为准，使用同一批 251 张 LD 测试图像及 VisA 正常标定图像。历史 Base 缓存必须与图像 ID、内容哈希、图像尺寸、标签及阈值标定口径匹配。各方案分别在同一批 VisA 正常图像上标定阈值，源域图像级和像素级误报目标分别为 5% 和 1%。最终基线保留原封存阈值、预测与指标。历史基线的正常参考、视图及异常评分结构均与最终基线存在差异，结果用于比较完整系统。

## 服务器运行

在服务器项目目录拉取代码，使用已有 `qfg_addino` 环境。

```bash
cd /mnt/qfg/Tate_qfg/SRA-DINO
git pull --ff-only origin main
conda activate qfg_addino
mkdir -p logs

nohup env RUN_LOG_PATH=- GPU_ID=0 SAMPLE_FRACTION=1 DINO_LAYERS=all EXPORT_DINO_TOKENS=1 \
  FINAL_DIR=/mnt/qfg/coreset32_residual_fresh_t3_v1 \
  OUTPUT_DIR=/mnt/qfg/ld_base_vs_final_dino_layers_v1 \
  bash run_ld_base_vs_final.sh >> logs/ld_base_vs_final.log 2>&1 &

tail -F logs/ld_base_vs_final.log
```

- 默认尝试复用 `checkpoint/ld_base_distance_residual_v1` 中兼容的已封存 Base 预测；其实际路径可通过 `BASE_CACHE_DIR` 指定。已明确指定的缓存不匹配时会报错。
- 无兼容缓存时，使用归档的原 Base 权重补推理。权重位置可用 `BASE_CKPT` 指定，默认工作目录为 `checkpoint/ld_base_on_coreset32_v1`。已有匹配的逐图缓存可以续用。设置 `PIPELINE_MODE=report` 可限定为仅复用已封存 Base 预测及已有 DINO 逐层缓存。
- `SAMPLE_FRACTION` 默认为 0.1。命令显式设置为 1，以延续 LD 全量汇报版的图库范围。采用抽样时，图库按数据集、类别及图像标签分层等距抽取，所有指标和配对计数仍覆盖全部 251 张图像。

## DINO 逐层定位

1. 冻结最终基线使用的 DINOv3 ViT-L/16，复用原输入预处理、整图和四块局部、正常参考图和余弦最近邻检索。逐层分数为查询特征与最近正常特征的 L2 距离。局部热图回贴后按原权重与整图热图融合。
2. 第 6、12、18、24 层对应代码索引 5、11、17、23，复用原封存 Coreset。其余层用相同的正常参考图和容量设置建立各层 Coreset。逐层诊断不训练权重，也不参与模型选择或阈值调整。
3. `DINO_LAYERS=all` 导出全部 24 层，`DINO_LAYERS=official` 只复现原方法使用的四层。页面采用共用距离色标，另记录原四层聚合后与封存纯视觉距离图的最大绝对差值。正式五方案指标使用各自的原预测和评估口径。
4. `layer_patch_scores.npz` 包含 `layers`（从 0 开始）、`patch_distances`（视图 × 层 × 块网格高 × 块网格宽）和 `boxes`（归一化视图坐标，整图在前）。`EXPORT_DINO_TOKENS=1` 额外输出 `layer_patch_tokens.npz`，包含 `global_patch_tokens`（层 × patch × 通道，归一化 FP16 特征），即整图逐层中间特征。全量 251 张的特征压缩前约 12 GiB，运行目录、解压目录和 ZIP 会分别保存数据，请预留数十 GiB；只需要热图及逐层分数时可设为 0。

输出文件为 `/mnt/qfg/ld_base_vs_final_dino_layers_v1/ld_base_vs_final_dino_layers.zip`。完整解压后打开 `index.html`。ZIP 包含五方案评估、独立图库、逐层诊断页、逐图对照、分数和资源校验清单。逐层诊断页也可从任一对照样本的详情直接打开。
