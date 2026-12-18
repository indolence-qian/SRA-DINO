# LD 小样本验证 · DINOv3 层权重

这项独立验证研究两个问题。第 1 个 Transformer block 的特征能否定位结构异常？在论文已有的四个 block 中，增加浅层的距离权重能否改善结构异常定位，同时保留色泽变化的检出能力？两个问题分开看。第 1 层和原方案中最浅的第 6 层是不同的特征。

## 在服务器上一次运行

下面从 GitHub 读取独立分支并解出代码到新的目录。原服务器项目保留当前分支、已有修改和权重。默认物理 GPU 1，进程只看到一张卡，内部使用 cuda:0。已有当前分支代码时，也可在项目根目录激活环境后直接执行 `bash run_ld_layer_weights.sh`。

```bash
(
  set -e
  cd /mnt/qfg/Tate_qfg/SRA-DINO
  conda activate qfg_addino
  set -o pipefail
  git fetch https://github.com/indolence-qian/SRA-DINO.git codex/ld-layer-weights
  mkdir -p logs checkpoint
  CODE_DIR=$(mktemp -d "$PWD/checkpoint/ld_layer_code.XXXXXXXX")
  git archive FETCH_HEAD | tar -xf - -C "$CODE_DIR"
  LOG=logs/ld_layer_weights_seed42.log
  touch "$LOG"
  FIRST_LINE=$(( $(wc -l < "$LOG") + 1 ))
  nohup env PROJECT_ROOT="$PWD" GPU_ID=1 SEED=42 RUN_LOG_PATH=- \
    bash "$CODE_DIR/run_ld_layer_weights.sh" >> "$LOG" 2>&1 </dev/null &
  PID=$!
  echo "PID=$PID  CODE_DIR=$CODE_DIR"
  tail --pid="$PID" -n "+$FIRST_LINE" -F "$LOG"
  wait "$PID"
)
```

第一份离线结果位于 `/mnt/qfg/ld_layer_weights_seed42_v1/reports/pilot_v1/ld_layer_weights.zip`。完整解压，打开 `index.html`。重复运行自动复用已锁定的结果，另存 `pilot_v2` 等目录。最终路径见日志末尾。仅重建报告时在 nohup 的 env 中增加 `PIPELINE_MODE=report`，只用 CPU，没有本实验预测锁时会报错。修改随机种子时使用不同的 `SEED`，默认工作目录也随之变化。修改分组、代码或其他推理设置时另设新的 `WORK_DIR`。外层重定向日志时保持 `RUN_LOG_PATH=-`。

### 读取的原始数据

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| FINAL_DIR | /mnt/qfg/coreset32_residual_fresh_t3_v1 | [论文冻结基线](paper_final_baseline.md)的完整运行目录，含原始清单、参考、决策、T3、文本库、锁、LD 预测、正常库 |
| LD_DATA_ROOT | /mnt/qfg/Tate_qfg/data/LD_AD_20261116 | [LD 转换包](ld_dataset.md)含 manifest.json、annotations、原图和框掩码 |
| LAYER_REPORT_DIR | /mnt/qfg/ld_base_vs_final_dino_layers_v1 | 可选的 [24 层解压报告](ld_base_vs_final.md)，按原预测锁和资源哈希核验；显式置空可禁用 |
| DINO_REPO_DIR、DINO_WEIGHTS | 项目 dinov3 目录及 dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth | 用同一份预训练权重补算缺失层 |
| WORK_DIR | /mnt/qfg/ld_layer_weights_seed42_v1 | 独立缓存、校准、预测和报告 |

还需要能读取原清单中 VisA 正常 CAL 的原图和相应正常参考图。优先读取已封存的 VisA 四层源特征，没有时用原权重和原库补算。第 1 层未包含在论文四层里，需要从原正常参考独立建库并提取 CAL 分数。LD 若有旧 24 层分数则直接读取，未导出的图用冻结权重补推理。已有文件哈希不匹配会停止。论文基线锁和两条等权对照的原始预测必须保留。无网络训练步骤，不更改原模型、原库或原报告。

## 清单核对与故障定位

每次运行先核对 LD 测试清单和原始文件，成功会打印 `LD preflight passed`。此前若在 `select_panel` 中因 `LD manifest differs from the paper cohort` 退出，尚未写入实验清单或启动推理。重新获取分支代码后可直接用原命令和工作目录重跑，无需删除文件。只想核对清单、打印候选数和抽中名单时，在 nohup 的 env 中加入 `PIPELINE_MODE=check`，此模式不加载权重、不创建实验目录。

- 每张测试图的磁盘文件 SHA-256 必须同时与 LD 转换清单和冻结论文清单一致，且整批一一对应。继续核对类别、尺寸、图像标签、掩码路径是否存在以及 YOLO 标签和框。文件名仅用于提示。
- 同一个 JPEG 在不同环境解码后的 RGB 哈希可能不同。若原文件字节和其他校验均一致，保留封存图像 ID，记录差异并继续。日志中的 `RGB metadata differences` 给出数量，`sampling.json` 的 `panel.rgb_differences` 保存明细。仅凭旧报错无法认定服务器发生了这种情况。
- 若实际文件发生变化、漏图、重复，或标签不匹配，预检会停止。根据日志中的文件名、字段和值核对 `LD_DATA_ROOT` 是否指向与原实验一致的数据包。不要改写封存清单或按文件名替换图片。

## 取样和解释范围

只在与论文 LD TEST 图像哈希、类别、尺寸和标签一致的记录中抽取。先用原始 YOLO 框类别确定候选，按种子与图像 ID 的 SHA-256 排序，各组优先不同采集组。名单写入 `experiment.json` 后开始计算，不读取模型效果挑图。抽样使用标签，本实验属于既有测试集的事后诊断。

| 分组 | 默认数 | 原始类别 |
|---|---:|---|
| 结构 | 4 | 2 kepeng 磕碰、6 queliao 缺料 |
| 色泽或外观代理 | 4 | 0 heipi 黑皮、3 shengxiu 生锈、4 youwu 油污 |
| 正常对照 | 2 | 无标注框，观察增强浅层后是否新增误报 |

剔除含 5 的干扰图、未归组的 1、结构与外观混合图。同一组内允许多种框。某一组不足时只从其他合格缺陷候选补足，并在页面记录计划和实际张数。任一组为空会停止。分组可用 `STRUCTURE_IDS` 和 `APPEARANCE_IDS` 调整。

色泽组是业务代理。锈蚀、黑皮、油污可能同时改变纹理、亮度和颜色，结果无法单独证明颜色敏感性或逻辑推理能力。机位、目标尺寸和视角可能与缺陷分组相关。观察配对变化并查看框和机位，避免将少数图的结果外推到整个 LD。

## 控制变量与 13 项读出

冻结 DINOv3-L/16、原正常参考、Coreset 预算、余弦 Top-1、整图和 4 块局部的 512 输入、Hann 回贴及 75% / 25% 融合。在每个视图内对同层同尺度的归一化查询与正常近邻的 L2 距离加权。这里修改检测时的**逐层距离聚合权重**，骨干参数保持冻结。各层原距离的分布可能不同，系数不能直接解释为贡献占比。

| 四层方案 | B6 | B12 | B18 | B24 |
|---|---:|---:|---:|---:|
| equal 等权 | 25% | 25% | 25% | 25% |
| early 浅层递减 | 40% | 30% | 20% | 10% |
| front 强化 B6 | 70% | 10% | 10% | 10% |
| late 深层递增 | 10% | 20% | 30% | 40% |

- 四种权重各测纯视觉、固定 T3 加分，共 8 个结果。另测 B1、B6、B12、B18、B24 五个单层纯视觉结果。B1 使用同一批参考新建独立 Coreset。B1 实验仍运行骨干完整前向，不能推断提前退出的延迟。
- 纯视觉等权直接使用原 `full_hr`，固定 T3 等权使用原 `dual_hr`。重新拼出的四层等权图与原图逐像素核对，最大绝对偏差超过 0.005 即停止。目标图 T3 加分复用 `dual_hr − full_hr`。原方案先逐视图取正，拼接本身是线性的，因此可在新视觉图上叠加这一固定量。语义头、T3 内部层权重和融合系数均不调整。
- 其他各方案只用同一批 VisA 正常 CAL 标定阈值。沿用图像最大值、像素固定步长、higher 分位点、图像 5% 和像素 1% 误报预算，严格大于阈值。LD 不参与阈值标定或方案自动选择。两条原等权直接保留封存阈值。各方案在 LD 的实际误报数可以不同。
- 所有新预测锁定后才读取评价掩码。图像标签独立于缩放掩码。空异常掩码保留异常图标签。单标签组 I-AUROC 显示 N/A。像素指标仅衡量框派生代理 GT。

## 阅读顺序

1. 预先关注结构组 early 相对 equal 的逐图 P-AP 平均变化，同时查看改善和变差的张数。B1 与 B6 单层对照回答真正第 1 层是否已有定位信号。front 和 late 用于方向核对。
2. 同样比较外观代理组和固定 T3 组，并查看 2 张正常对照的 FP 与背景告警比例。图像 TP 可能来自框外高峰，需单独看定位。热图以每个方案的源像素阈值及源尺度着色，颜色不是概率。
3. `index.html` 默认展示本次 10 张面板的全部复核图。独立 `gallery.html` 默认按机位和正常/异常标签、文件名等距抽取约 10%，每层向上取整至少一张，两页都能切换范围。指标始终使用全部面板。组内 P-AP、P-AUROC、AUPRO@0.30 合并像素计算，逐图 AP 则对有前景的图片等权平均。与论文全量类别宏平均分开解释。
4. ZIP 含 `panel.csv`、`per_image.csv`、`per_category.csv`、`summary.csv`、`analysis.json`、`sampling.json`、图像资源和校验清单。模型和原始数组留在服务器。
