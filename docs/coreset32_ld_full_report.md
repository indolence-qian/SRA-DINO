# 最终基线：LD 全量离线可视化

入口 `run_coreset32_ld_report.sh` 只读[论文冻结基线](paper_final_baseline.md)的预测和评价，用 CPU 校验、整理并制图，**不需要 GPU、不加载权重、不训练、不补推理**。只匹配该基线的预测锁 SHA-256，避免误拿旧 Flow、全量库或后来的重训结果。原版四库 `sample10` 报告保持不变。

在服务器执行：

```bash
cd /mnt/qfg/Tate_qfg/SRA-DINO
git pull --ff-only https://github.com/indolence-qian/SRA-DINO.git main
conda activate qfg_addino
mkdir -p logs

nohup env RUN_LOG_PATH=- \
  BASELINE_DIR=/mnt/qfg/coreset32_residual_fresh_t3_v1 \
  OUTPUT_DIR=/mnt/qfg/coreset32_ld_full_report_v1 \
  bash run_coreset32_ld_report.sh \
  >> logs/coreset32_ld_full_report.log 2>&1 &

tail -F logs/coreset32_ld_full_report.log
```

`BASELINE_DIR` 指向整次实验目录，而不是旧报告 ZIP 或 `reports/sample10/`。需要目录内的 config、manifest、决策、预测锁、LD 逐图 `.npz` 和 LD 各类别原评价，同时 manifest 里记录的原图／mask 路径应可读。如果实验仍在 `/var/tmp/sra-dino/coreset32_residual_fresh_t3_v1`，替换 `BASELINE_DIR` 即可。若缺失已封存的预测，脚本停止并提示恢复原文件，不会改用新模型补齐。`OUTPUT_DIR` 必须是独立的新目录；制图和打包全部成功后才发布目录。

生成 `/mnt/qfg/coreset32_ld_full_report_v1/coreset32_ld_full_report.zip`。完整解压后打开 `index.html`；`gallery.html` 是独立热图库。包含 LD **251/251** 张测试图和四个方法的并排切换，原图、框派生 GT、异常热图、叠加图和像素误差图（显示图默认最长边 512，指标读取原封存评价）。每张图可以按类别、误报、漏报、定位优劣和漏报修复筛选。随包提供数据集／类别／逐图 CSV、六组两两误报漏报变化、抽样记录（本专项 100%）和资源校验清单，离线不访问网络。图像和像素阈值沿用 VisA 正常 CAL，LD 单标签类别的图像 AUROC 显示 N/A。
