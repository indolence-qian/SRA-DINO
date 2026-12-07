# 全量正常库、双残差与高分辨率检测

每类从正常 TRAIN 图构建离线库，按 RGB 内容去重并排除与任何查询重复的图像。所有合格图像的所有 patch 入库。全局与局部以及四个 DINO 层分开保存 FP16 向量。检索以 FP32 重新单位化，分块遍历所有向量，选择余弦相似度最高的一个。并列时取库中最先出现的向量。

视觉残差为查询减去最近的正常向量。视觉分数在原特征空间计算残差 L2 长度并对四层取均值。带符号的残差经过与旧实验一致的固定线性投影后，交给新训练的 T3 MLP。冻结 CLIP 生成 24 对正常／异常描述的差分方向。DINO 与 CLIP 均使用原始预训练权重。此入口不加载或运行 Flow，也不需要旧 T3、旧 RMS 或任何已训练任务头。

VisA 源域的训练、按类别留出的验证和独立正常 CAL 沿用旧四库清单。源 CAL 拟合新残差 RMS、T3 分数校准和各组的最终图像／像素阈值。T3 从随机初始化训练，固定用 λ=0.05 的融合得分在源 VAL 选择轮次，再比较 λ=0／0.01／0.025／0.05／0.10／0.25。质量指标为像素 AP 与 AUPRO 的均值。报告总是输出源端最佳正 λ 的文本对照，同时记录包括 λ=0 在内的源端推荐。文本正响应只在逐视图校准后叠加，λ=0 对应原始距离分。目标数据不参与模型训练、权重选择或阈值确定。

固定报告四组。

| 方法 | 正常参照 | 评分 | 读出 |
|---|---|---|---|
| `four_hr` | 原 4 张正常图 | 最近邻距离 | 整图＋四块原图裁剪 |
| `full_hr` | 全部合格正常图 | 最近邻距离 | 整图＋四块原图裁剪 |
| `dual_hr` | 同一全量库 | 距离＋重训 T3 的正向增量 | 整图＋四块原图裁剪 |
| `dual_global` | 同一全量库的整图库 | 同一权重的距离＋T3 | 仅整图异常图 |

五视图融合为 75% 整图＋25% 回贴至原图坐标的局部图，重叠部分 Hann 加权。`dual_global` 共享五视图训练的模型，是对最终局部读出的消融，不可拿五视图流水线总耗时当成整图推理耗时。

## 服务器命令

```bash
cd /mnt/qfg/Tate_qfg/SRA-DINO
git pull --ff-only https://github.com/indolence-qian/SRA-DINO.git main
conda activate qfg_addino
mkdir -p logs

nohup env GPU_IDS=0,1 \
  COHORT_DIR=./checkpoint/residual_hr_text_four_datasets_v1 \
  WORK_DIR=./checkpoint/full_memory_residual_v1 \
  EPOCHS=15 BATCH_SIZE=4 \
  bash run_full_memory_residual.sh \
  > logs/full_memory_residual_v1.log 2>&1 &

tail -f logs/full_memory_residual_v1.log
```

`COHORT_DIR` 只读取旧的 `config.json`、`manifest.json`、`references.json`。必须保留清单中原图和标注所在路径，正常 TRAIN 根目录另外可通过 `DATA_ROOTS_JSON` 按数据集覆盖。默认权重为项目根目录的 DINOv3-L/16 和 `CLIP/ckpt/ViT-L-14-336px.pt`。旧实验的 DINO 编码和高分辨率设置要与本轮一致，可用 `PRECISION` 等环境变量匹配。

没有旧清单时，显式设置 `COHORT_DIR=''` 会从已安装数据集建立新清单、VisA 源端划分和 4 张确定性参考。此时 4 张参考是新选的一组。单卡运行可设 `GPU_IDS=0`。双卡按数据集和类别分担建库、残差导出与推理，小型 T3 在第一张卡上训练，评价按类别在 CPU 顺序执行以限制内存峰值。

全量库的磁盘和检索成本随正常图数增长。默认 512 输入、4 层、5 视图时，每张正常图入库特征约 40 MiB。脚本启动会按实际图数估算库、源缓存和目标预测所需空间。`WORK_DIR` 可放到容量更大的磁盘。GPU 显存不足时，通过 `QUERY_CHUNK` 和 `BANK_CHUNK` 减小分块，搜索范围仍是全库。更改配置应使用新目录。相同配置重跑会复用已提交的类别库、逐图缓存、训练轮次与锁定预测。

## 24 GB GPU 加速续跑

原 `nohup env ...` 命令可添加 `GPU_TARGET_GIB=10 GPU_BANK_RESERVE_GIB=4`。每张卡根据模型和 CUDA 已用显存，给当前类别已归一化的 FP32 特征块分配缓存，目标是整卡约 10 GiB，并按实际可用显存保留余量。也可以不设目标，只用 `GPU_BANK_CACHE_GIB=14` 指定缓存上限。未缓存的块仍逐块精确搜索。日志中 `resident` 是缓存驻留量，`card used` 是整卡总用量。小库、纯建库、T3 训练、CPU 指标评估不强行填满显存。已完成 T3 的续跑只需加速双卡预测，不要重新训练。

这些开关不记录在实验配置，与旧 `WORK_DIR` 兼容：原代码校验、数据划分、FP32 检索分块、旧权重及预测都保留。请先确认旧进程已退出，再用原配置开启缓存续跑，不要同时改 `QUERY_CHUNK`、`BANK_CHUNK` 或别的实验参数。目标、缓存和本地暂存均不设置时，仍使用原来的流式检索。

如果 `WORK_DIR` 在 JuiceFS 等远程盘上，可以设置 `RUN_LOG_PATH=-`，同时把 `nohup` 的标准输出和标准错误重定向到本机磁盘，避免继续写旧 `WORK_DIR/run.log`。可选加 `BANK_LOCAL_SCRATCH=/现有的节点本地SSD目录`：超过 GPU 缓存容量的类别库先暂存并核对 SHA-256，查询只访问本地副本，同一文件系统或空间不足时跳过。数据、权重、最终预测和报告仍保存在原 `WORK_DIR`；如果这些文件本身仍报 `Input/output error`，需要先恢复挂载。加速收益以服务器日志为准。

## 输出与复查

- `references.json` 和 `banks/` 记录所有正常参照及其分层分尺度特征。
- `training_history.json`、`decision.json` 记录源域损失、选中轮次、各 λ 的验证指标和源正常阈值。
- `predictions_lock.json` 固定所有目标热图。目标掩码内容在预测封存后才读取。图像标签按清单保留，异常空 mask 不当作正常图。LD 的定位指标使用框派生标注。
- `reports/sample10/index.html` 提供数据集／类别全集指标和分层逐图对照。默认按数据集、类别与图像标签等距抽取约 10%，每层至少一张。热图包含原图、GT、异常图、叠加图和像素误差。
- `reports/sample10/full_memory_residual_report.zip` 包含完整相对路径资源，解压后打开 `index.html`。只复查时运行 `PIPELINE_MODE=report WORK_DIR=./checkpoint/full_memory_residual_v1 bash run_full_memory_residual.sh`。

MVTec 像素 AUROC 96% 作为验收指标，同时检查 P-AP、AUPRO 和小缺陷命中。小缺陷定义为不超过评价图 0.1% 的连通区域，命中需覆盖至少 10% 区域像素。各组使用同一批源端正常 CAL 分别定图像和像素阈值，报告的目标误报率是实测值。
