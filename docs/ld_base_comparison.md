# LD：历史 Base 分别对比距离与残差

新入口 `run_ld_base_comparison.sh` 不训练任何模型。报告固定三组：

| ID | 模型与预测来源 |
|---|---|
| base | 历史 `base_visa_hfa3_20260908_225850/ckpt/14.pth`；原 CLIP+DINO Base 整图前向，严格加载已有权重 |
| memN_coreset | `patchcore_hr_comparison_v1` 中已锁定的扩展正常库＋Coreset 距离 |
| v1_visual | 同一对照目录中已锁定的原残差＋Flow；原残差目录可用时逐图验证一致 |

默认查找的是项目此前文档记录的 Base 文件，不按 LD 指标挑 checkpoint。若服务器实际位置不同，显式设置 `BASE_CKPT`。传目录时沿用旧入口的最大数字 epoch 规则，并打印解析后的完整路径和 SHA256；混入 MARA、单塔、Flow/T3 权重会停止。Base 复用 `evaluate_ld.ExistingNetwork` 的原构建和前向，不加 HR、不重训或绕过已训练模块。

从原距离实验的 manifest 读取**完全相同的 VisA 正常 CAL 图**和 LD 查询。Base 仅补推理这些图；历史两组不重训、不重推理、不从 PNG 反算分数。Base 图像和像素阈值分别在源 CAL 用原目标分位数和 `higher` 规则确定；历史两组的阈值、预测、评价原样保留。三个方法都严格使用 `>`。目标 GT 只在 Base 预测锁定后进入评价。LD 图像标签独立于缩放 mask，空异常标注保留，单标签类别 AUROC 为 N/A，像素标注明确为框派生代理。

这是完整系统对比：Base 没有目标正常支持和局部裁剪，另外两组有正常参考及 HR；不能将分数差全部解释为某个模块的单独贡献。源 CAL 的名义误报率不保证迁移到 LD；同误报预算召回使用 LD 正常标签，仅作事后诊断。

## 一体化运行

在原环境 `qfg_addino` 中运行。代码可放独立 checkout，`PROJECT_ROOT` 指向原有数据、权重和日志的项目目录，不用更新旧实验封存目录里的代码。

```bash
SRA_ROOT=/mnt/qfg/Tate_qfg/SRA-DINO
mkdir -p "$SRA_ROOT/logs"
nohup env PROJECT_ROOT="$SRA_ROOT" RUN_LOG_PATH=- GPU_ID=0 \
  DISTANCE_WORK_DIR="$SRA_ROOT/checkpoint/patchcore_hr_comparison_v1" \
  RESIDUAL_WORK_DIR="$SRA_ROOT/checkpoint/residual_hr_text_four_datasets_v1" \
  WORK_DIR="$SRA_ROOT/checkpoint/ld_base_distance_residual_v1" \
  SAMPLE_FRACTION=0.1 \
  bash /path/to/new/checkout/run_ld_base_comparison.sh \
  >> "$SRA_ROOT/logs/ld_base_comparison_v1.log" 2>&1 &
tail -F "$SRA_ROOT/logs/ld_base_comparison_v1.log"
```

默认只占一张 GPU，batch=4；可设置 `BATCH_SIZE=1`。日志默认追加在 `PROJECT_ROOT/logs/`，外层重定向时设置 `RUN_LOG_PATH=-`，避免重复写。`PIPELINE_MODE=check` 只检查输入并初始化本次配置；`PIPELINE_MODE=report` 从新 Base 锁定预测重新出报告，无 GPU 推理。相同配置和目录重启会复用逐图 Base 缓存，不重新训练。已完成的报告先验证资源再复用；更改报告参数时用新的 `REPORT_DIR`，不覆盖旧报告。

## 输出

`WORK_DIR/reports/sample10/`：

- `index.html`：三组全量数据集、类别指标，以及两个配对对比的切换。
- `base_vs_distance.html` / `base_vs_residual.html`：直接进入对应配对页。
- `gallery.html`：普通图库；两种页面均有数据集切换，一次只展示一个数据集。
- `summary.csv` / `per_category.csv` / `per_image.csv` / `paired.csv`：全量评价、全量逐图诊断和误报漏报变化。
- `ld_base_distance_residual.zip`：全部页面、原图、GT、三组热图/叠加/像素误差及资源 SHA256，完整解压到任意目录即可离线打开。

默认图库按数据集、类别、图像正常/异常标签分层，文件名排序后等距抽取约 10%，各层向上取整至少一张；不按效果挑图。筛选好坏、误报、漏报和定位差只筛图库，CSV 和汇总始终覆盖全部 251 张。若需要与之前全量图库逐图浏览一致，设置 `SAMPLE_FRACTION=1`，输出目录相应为 `reports/sample100/`。

`WORK_DIR/config.json`、`runtime.json`、`predictions_lock.json`、`thresholds.json` 记录权重、代码、原始数据身份、实际恢复的网络配置和源校准；历史两组仍只读使用。若原封存预测、评价、原图或源 CAL 不可读，入口明确停止，不偷偷替换输入。服务器模型指标需实际运行后得到；本地测试不代表已完成真实权重的 LD 测试。
