# LD 全量离线对照：正常距离与残差＋Flow

历史 `patchcore_hr_comparison_html.zip` 的同一张汇总表记录了以下两组。百分数是该项目中 MVTec 的**像素 AUROC**，不是 LD 指标。

| 方法 | 原始实验目录 | MVTec 像素 AUROC |
|---|---|---|
| `memN_coreset`：扩展正常库＋Coreset＋精确最近邻距离 | `checkpoint/patchcore_hr_comparison_v1` | 98.52% |
| `v1_visual`：原 4 正常图的残差＋Flow，不加文本 | `checkpoint/residual_hr_text_four_datasets_v1` 的 `D_visual`，seed42/through15 | 97.62% |

距离实验把残差组的原始 `D_visual` 原样复制成 `v1_visual` 后统一锁定。报告验证对照预测、类别评价、GT 与阈值的来源；原残差预测可用时逐图核对精确相等，否则明确标注使用对照实验中已锁定的 `v1_visual` 复制。缺失距离组预测或封存指标会停止，不重新训练、重新推理、用抽样热图补全或偷偷换用其他模型。此对照的两组正常参照数量与评分不同，不是用来估计其中某个变量单独效果的消融。

```bash
cd /mnt/qfg/Tate_qfg/SRA-DINO
git pull --ff-only https://github.com/indolence-qian/SRA-DINO.git main
conda activate qfg_addino
LD_REPORT_LOG="$(mktemp /tmp/sra-ld-compare.XXXXXX)"
nohup env DISTANCE_WORK_DIR=./checkpoint/patchcore_hr_comparison_v1 \
  RESIDUAL_WORK_DIR=./checkpoint/residual_hr_text_four_datasets_v1 \
  OUTPUT_DIR=./checkpoint/ld_distance_vs_residual_full_v1 \
  bash run_ld_distance_vs_residual.sh > "$LD_REPORT_LOG" 2>&1 &
tail -f "$LD_REPORT_LOG"
```

只处理 LD 的 251 张测试图（LD 原验证划分），四个类别、69 张正常图和 182 张异常图全部纳入，正常训练参考不当作测试图。图库不抽样，默认图像最长边 512 像素，可调 `MAX_SIDE`；它不改变指标。无需 GPU。结果写入新的 `OUTPUT_DIR`，已有产物不覆盖。用节点本地代码副本时传两个输入目录的绝对路径，输出也可放节点本地盘。

下载 `ld_distance_vs_residual_full.zip` 并完整解压后打开 `index.html`。ZIP 包含汇总/逐类别/逐图/配对变化 CSV、两组全量热图、叠加图、像素误差、原图和 GT，以及相对路径资源清单。保留历史 VisA 正常校准的独立图像和像素阈值；同预算召回只作 LD 事后诊断。LD 的 GT 为框派生，单标签类别的 I-AUROC 记 N/A，异常空 mask 不改图像标签。热图颜色不是概率，不应用来单独断言缺陷成因。
