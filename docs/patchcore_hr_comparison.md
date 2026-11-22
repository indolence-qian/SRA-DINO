# 高分辨率正常记忆库对比实验

统一入口为 `run_patchcore_hr_comparison.sh`，实现[设计稿](patchcore_normal_memory_design.md)的方案B。
本轮不训练新Flow或文本头，不改变现有网络。它复用四数据集v1的已选权重、正常参考和锁定预测，
另外构建DINO正常特征记忆库，运行预测、全量评价、约1/10抽样HTML和完整资源ZIP。

## 对比组和控制变量

| ID | 方法 | 每类别正常原图 | 正常特征库 |
|---|---|---|---|
| v1_visual | 原残差＋Flow | 原4张 | 原锁定预测，完全保留 |
| v1_full | 原残差＋Flow＋文本 | 原4张 | 原锁定预测，完全保留 |
| mem4_dense | 原4张的DINO正常距离 | **与v1完全相同的4张及顺序** | 原4张所有patch |
| mem4_coreset | 原4张的DINO正常距离 | 同上 | 固定容量的coreset |
| memN_random | 扩展正常图的DINO正常距离 | 默认最多32张，前4张仍是v1参考 | 固定容量，随机采样 |
| memN_coreset | 扩展正常图的DINO正常距离 | 与random组使用完全相同的正常图 | 与random组同容量、同候选集合，coreset采样 |

`mem4_dense` 与v1比较评分方式；`mem4_coreset` 与 `memN_coreset` 比较固定向量预算下扩大正常覆盖；
`memN_random` 与 `memN_coreset` 比较同数量、同预算、同候选池下的采样方法。
正常图不足32张时使用可用的去重图片，实际数量写入日志、库元数据和HTML，不复制图片凑数。
4张与32张的信息预算不同，不能把所有收益都归因于某个网络模块。

**所有组都保留高分辨率：**

- 读取v1保存的DINO骨干、层、输入分辨率和原生局部裁剪设置。
- 每张查询和正常图都是1个整图＋4个局部视图；不能设置成只看整图。
- 全局token只检索全局库，局部token只检索局部库，四层分别处理。
- 对每个视图的各层最近邻距离求均值，再按原裁剪坐标拼回；重叠区域按覆盖次数平均。
- 沿用v1的全局/局部权重，默认0.75/0.25。没有给新方法单独调整分辨率或HR权重。

这是**同DINO骨干、保留HR的PatchCore式正常记忆对照**，不是原版PatchCore复现：
不切换WideResNet、不新增3×3特征平滑、不启用图像邻域重加权，也不把距离分数混入原残差网络。
方法依据见[PatchCore论文](https://ar5iv.labs.arxiv.org/html/2106.08265)和[作者实现](https://github.com/amazon-science/patchcore-inspection)。

## 在服务器运行

```bash
cd /mnt/qfg/Tate_qfg/SRA-DINO
git pull --ff-only origin main
conda activate qfg_addino
mkdir -p logs

nohup env GPU_IDS=0,1 \
  BASE_WORK_DIR=./checkpoint/residual_hr_text_four_datasets_v1 \
  WORK_DIR=./checkpoint/patchcore_hr_comparison_v1 \
  TRAIN_UNTIL_EPOCH=15 \
  NORMAL_COUNT=32 SAMPLE_FRACTION=0.1 \
  bash run_patchcore_hr_comparison.sh \
  > logs/patchcore_hr_comparison_v1.log 2>&1 &
```

```bash
tail -f logs/patchcore_hr_comparison_v1.log
```

只有一张卡时设 `GPU_IDS=0`。两张卡按目标数据集/类别分片；每个进程只看到自己的一张GPU，
内部设备仍使用 `cuda:0`。源端校准先在第一张卡完成。需要原有训练环境、DINO权重及原图，
无需安装FAISS或下载新模型。CPU可用 `DEVICE=cpu GPU_IDS=0`，完整数据不建议在CPU上编码和检索。

基准目录必须是已完成预测锁定的v1四数据集K=4实验。原Flow/Text选中快照、源特征、
`sealed_source.json`、`config.json`、`references.json` 和目标预测仍需存在。
脚本不自动训练或补齐缺失的基准；缺少必需文件时直接报错。新 `WORK_DIR` 必须在旧实验目录外。

数据根目录默认与原四数据集入口相同。如果正常TRAIN根目录有变化，可传：

```bash
DATA_ROOTS_JSON='{"visa":"/path/VisA","mvtec":"/path/mvtec","btad":"/path/BTAD","mpdd":"/path/MPDD","ld":"/path/LD_AD_20261116"}'
```

原v1清单内的原图、参考和源特征路径仍按原实验读取；`DATA_ROOTS_JSON` 不负责迁移旧清单。

## 正常库构建与成本

正常图只从对应数据集/类别的正常TRAIN中取，扩展部分按固定种子排序。
排除查询/CAL的RGB重复、正常图内部重复以及跨类别共享内容，原4张严格保留在前。
源CAL图像不进入任何记忆库；目标异常、目标mask和目标测试表现不参与建库或参数选择。

实际流程是离线把更多正常原图编码为特征库，测试时输入1张查询图并读取库，不是每次重新编码32张正常图。
查询只编码一次，四个距离对照共享其特征。原v1目标分数从锁定NPZ原样复制，未重新推理或训练。
原v1残差缓存无法还原原始DINO外观，所以新距离对照仍需要GPU重新编码查询和正常原图。

为控制首次实验成本，默认每层全局＋局部合计最多4096向量（约1:4），候选上限8192/层/尺度，
使用64维固定随机投影做贪心最远点选择。最终保存原1024维token，而不是把64维投影当作检测特征。
random与coreset使用相同预采样候选，只有最终选择规则不同；不能把候选预采样省略不报。
选中库用FP16保存，检索时FP32重归一化；该量化与原v1的特征处理可能有微小数值差异，记录在配置中。

每个库记录原图ID、所选patch的原池索引、各层/尺度数量和每张正常图入选数。
coreset不会自动判断正常标签是否污染，也不是去噪器。没有从测试图在线更新正常库。

4096向量/层、四层1024维FP16的单个压缩库约32 MiB/类别；原4张密集库约160 MiB/类别。
四种库合计约256 MiB/类别，另需预测、元数据和临时工作区。32张候选正常特征约1.25 GiB/类别，
构建时堆叠、投影和编码器会增加峰值内存。两张GPU并行类别也会增加主机内存占用。
六组512×512的FP32预测约6 MiB/测试图，例如5000张约29.3 GiB，另计正常库和抽样图片。
库容量可在新的实验目录中调整，首次不默认使用设计稿的16,384向量预算。

## 校准与评价口径

源CAL上用**原选中头部和原源特征**补算v1 visual/full分数，另外计算四个正常距离组的分数。
不重训v1，不修改其选模、RMS、阈值或原评价。各组以相同的源正常CAL图分别确定：

- 图像阈值：最终HR热图最大值的高分位数，默认 `IMAGE_FPR=0.05`。
- 像素阈值：源正常图中按确定步长抽取的像素分数的高分位数，默认 `PIXEL_FPR=0.01`。

两者均使用 `higher` 分位数和严格 `>` 比较。图像FPR目标是校准设置，**不保证目标数据集实际FPR**。
源CAL数量有限，HTML显示实际图像数，目标图像FPR附Wilson 95%区间。
原v1 visual/full目标热图保持相同，但图像判定改用独立校准的图像阈值；因此图像FP可能与旧HTML不同。
报告另外保留“像素阈值触发图像”的FP诊断列：v1严格使用原选模文件保存的像素阈值和旧HTML的 `>=` 规则；
距离组以各自源像素阈值作相同的 `>=` 诊断。新的公平图像判定与像素定位仍用上述 `>` 规则，
区分口径变化、相等分数处理及正常库带来的变化。

全部四数据集、六方法的预测及正常库哈希锁定后，才读取目标mask。
全量评价包括类别宏平均图像AUROC/AP、像素AUROC/AP、AUPRO、最佳像素F1，
独立图像阈值下的TP/TN/FP/FN、`FP/(FP+TN)` 与异常召回，以及像素Dice/IoU/背景FPR。
正常图为0时图像FPR为N/A，单标签图像AUROC为N/A；异常空mask保留图像标签，定位Dice记N/A；
LD矩形框代理GT会明确标记。最佳F1仅为测试描述统计，不用于改阈值。

v1推理缓存读取耗时与新方法重新编码、检索耗时不属于同一种计时，不能据此声称新方法加速。
本轮不按四个目标测试集选择“最好”的正常数量、采样法或工作阈值，所有预设对比组均报告。

## HTML与压缩包

```text
checkpoint/patchcore_hr_comparison_v1/
  config.json / manifest.json / normal_references.json
  banks/<dataset>__<category>/     四种正常库、patch来源索引与冻结元数据
  calibration/                   源CAL预测、阈值来源与锁
  thresholds.json                 六组各自的图像/像素阈值
  predictions/                    四数据集六组预测及全局锁
  metrics/                        全类别评价和全量逐图诊断
  reports/HTML_ANALYSIS.html       固定HTML入口
  reports/summary.json
  html/sample10/index.html         交互式对照报告
  html/sample10/gallery.html       分数据集六联图
  html/sample10/summary.csv        全量数据集表
  html/sample10/per_category.csv   全量类别表
  html/sample10/per_image.csv      全量逐图表，含是否进入图库
  patchcore_hr_comparison_html.zip 完整离线资源包，下载这个文件
```

报告可分别选择数据集、类别、左右方法，筛选误报、漏检、修复FP、新增FN、定位差及空标注。
点击图片查看原图、GT、两种热图/叠加图、像素误差和六种方法的逐图指标。
图库默认按数据集/类别/正常异常分层均匀抽取约1/10，向上取整；**全量指标不抽样**。
热图使用各组固定源像素阈值及源CAL IQR显示，颜色不是概率，不能比较不同方法的绝对分数大小。

完整下载ZIP并解压，打开包内 `index.html` 或 `HTML_ANALYSIS.html`，无需原服务器或网络。
包内文件采用相对资源路径，并附SHA256资源清单；模型和预测NPZ不打包。
若要公网访问，将整个解压目录上传到静态网站托管服务。

只重新生成HTML/ZIP：

```bash
PIPELINE_MODE=report WORK_DIR=./checkpoint/patchcore_hr_comparison_v1 \
  SAMPLE_FRACTION=0.1 bash run_patchcore_hr_comparison.sh
```

## 参数与断点

| 环境变量 | 默认 | 含义 |
|---|---|---|
| BASE_WORK_DIR | 四数据集v1 | 只读的K=4基准实验 |
| WORK_DIR | `./checkpoint/patchcore_hr_comparison_v1` | 独立新目录 |
| GPU_IDS | `0,1` | 按类别分片的GPU，单卡设0 |
| TRAIN_SEED / TRAIN_UNTIL_EPOCH | 42 / 自动最新锁 | 选择原v1种子和已完成horizon，不启动训练 |
| NORMAL_COUNT / MEMORY_SEED | 32 / 42 | 扩展正常图请求上限与选择种子 |
| BANK_BUDGET | 4096 | 每层全局/局部合计向量预算，原4张dense不压缩 |
| CANDIDATE_LIMIT | 8192 | 每层/尺度候选上限，要求不小于BANK_BUDGET |
| CORESET_PROJECTION_DIM | 64 | 仅用于coreset选点的投影维数 |
| MATCH_CHUNK / BANK_CHUNK | 128 / 4096 | 精确检索分块，控制距离矩阵显存 |
| IMAGE_FPR / PIXEL_FPR | 0.05 / 0.01 | 分别校准图像/像素阈值的源端目标 |
| SAMPLE_FRACTION / MAX_SIDE | 0.1 / 512 | HTML图片采样比例和缩略图最长边 |
| PIPELINE_MODE | auto | auto为全流程，report只重建报告 |

相同配置同目录重跑会验证并复用库、源校准、目标预测和评价；已完成库/预测不重新编码。
进程锁防止同时写入同一工作目录。任何阶段失败会阻止后续评价和打包，不输出虚假的完成结果。
改变建库预算、种子、正常数量、阈值配置、分片数或实现代码需新 `WORK_DIR`；
不在旧实验中替换库或用异常测试标签调参。

本地验证用小型真实Flow/Text头、测试专用DINO编码器和四数据集形状的图像检查整个链路。
它覆盖目标GT锁定前隔离、原4张一致性、全局/局部区分、断点、篡改检测、空mask及单标签评价。
真实服务器的四数据集效果需运行本脚本后得到，不预填性能提升。
