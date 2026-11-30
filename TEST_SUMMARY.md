# 测试摘要

记录本次对 WAAM-ViD 的本地测试：做了什么、实际怎么运行、得到什么数字、哪些结论不能说。

## 1. 环境

| 项 | 值 |
| --- | --- |
| 操作系统 | Windows（本机课堂机） |
| Python | 3.13.5（Anaconda 发行版） |
| 深度学习框架 | PyTorch 2.15.0+cpu、torchvision 0.29.2+cpu（均为 CPU 版） |
| 其他依赖 | albumentations 2.0.8、numpy 2.1.3、opencv 5.1.0、scipy 1.15.3、pandas 2.2.3、matplotlib 3.10.0 |
| 设备 | **仅 CPU**，无 GPU；推理时 `model.eval()` + `torch.no_grad()`，未做任何训练 |

本仓库的 `requirements.txt` 只列出 `analyze_masks.py` 自身需要的依赖（numpy、opencv、matplotlib）。复现"推理"那一步还需要上游代码及其依赖（PyTorch 等），那部分依赖不进本仓库。

## 2. 实际运行的工作流

所有路径用占位符表示，实际执行时换成自己的本地目录。

```bash
# A. 数据与权重：从数据集 DOI 下载官方归档并解压到本地（不进仓库）
# B. 上游代码：浅克隆到本地只读目录
git clone --depth 1 --single-branch https://github.com/IFRA-Cranfield/WAAM-ViD.git <上游目录>

# C. 测试副本：把上游 4 个模块复制到本地测试目录，只在副本上做 CPU/路径适配
#    (dataloader.py, metrics.py, utils.py, evaluation.py)

# D. 用原作者分割权重对官方 Test 集的 10 张图像推理，保存预测掩膜/人工掩膜
python evaluation_local.py \
  --images-dir <数据集>/Test --json-dir <子集目录> --json-name subset_10.json \
  --ckpt <数据集>/model_checkpoint/semantic_segmentation.pth --out <本地结果目录>

# E. 用本仓库程序计算几何与指标（含合成矩形自检）
python analyze_masks.py --self-test
python analyze_masks.py \
  --pred-dir <本地结果目录>/pred_masks --gt-dir <本地结果目录>/gt_masks \
  --out-dir <本地结果目录>/testC --res 1280x1024
```

推理侧的适配只改了四处：输入输出路径改为命令行参数、设备固定 CPU、DataLoader `num_workers=0`（Windows 下多进程会重复执行主模块）、构造模型时关闭预训练权重下载以免遮盖作者权重。预处理（256×256 缩放、ImageNet 归一化、gamma 增强）、模型结构、`sigmoid > 0.5` 阈值与连通域后处理均沿用上游实现。

## 3. 结果

### 3.1 分割（10 张官方 Test 图，作者 DeepLabv3 权重）

| 指标 | 值 |
| --- | --- |
| Dice（均值） | 0.9474 |
| Precision（均值） | 0.9482 |
| Recall（均值） | 0.9479 |
| IoU（均值，256×256） | 0.9013 |
| IoU（均值，最近邻还原 1280×1024） | 0.9045 |
| 空掩膜样本 | 0 |

权重加载检查：checkpoint 共 370 个键，过滤掉辅助分类头 `aux_classifier`（1 通道主分割头不需要）后 **missing 0 / unexpected 0**，主分割参数没有被随机初始化顶替。

### 3.2 几何（同一批掩膜，原始分辨率）

| 量 | 预测 | 人工标注 |
| --- | --- | --- |
| 面积均值 | 74,355 px² | 74,681 px² |
| 包围盒宽均值 | 530 px | 536 px |
| 包围盒高均值 | 230 px | 228 px |
| 宽高比均值 | 2.447 | 2.480 |
| 连通域个数 | 全部为 1 | 全部为 1 |

### 3.3 合成矩形单元测试

宽 20 px、高 10 px 的矩形：`area_px2=200`、`width_px=20`、`height_px=10`、`aspect_ratio=2.0`、`n_components=1`，与自身比较 `Dice=IoU=1.0`；空掩膜按约定记 `both_empty`、宽高比留空；双连通域计为 2 个分量 → **PASS**（原始输出见 `results/synthetic_rect_test.txt`）。

## 4. 能得出与不能得出的结论

**能说**：上游发布的分割权重在本机 CPU 上可用真实数据复现出与人工标注高度重合的熔池掩膜；本仓库的几何/指标程序在合成数据上行为正确，在真实数据上与人工标注的几何量一致（面积、宽高比的偏差都在几个百分点内）。

**不能说**：

- 这些数字**不代表**模型泛化能力——只有 10 张、且来自同一批实验条件；
- 像素尺寸**不是**毫米尺寸：没有相机标定与观测平面确认，不能换算成熔池宽度/长度/熔深；
- 没有复现论文中报告的精度，也不应把论文数字当作本次实测结果；
- 256×256 与 1280×1024 两种口径的 IoU 相差约 0.003，属于分辨率带来的边界差异，不是两个不同模型。

## 5. 只留本地、不进仓库的内容

- 原始视频、图像、COCO 标注 JSON、元数据/标定 CSV、模型权重（许可为 CC BY-NC-ND 4.0，且体积大）；
- 上游代码及其本地适配副本（上游未声明许可）；
- 含原始画面的叠加图、对比图、逐样本掩膜与逐样本指标表（可能是原数据的演绎，未获明确再分发授权）；
- 运行日志（含本机路径）。

课堂核验请在本地机器上直接查看这些结果，而不是从仓库下载。

## 6. 已知问题

1. 上游 `evaluation.py` 的 entropy 图是对**二值化后的**概率图求熵，值恒为 0，属上游实现的缺陷，本次未修改、也未把该图作为结论依据。
2. 上游 `train.py` 会强制加载一个空的 `previous_checkpoint`，因此在没有历史权重时无法从零训练——本次只做推理，未涉及。
3. 上游元数据 CSV 的实际列序与 `Code/Dimension_Analysis/dataloader.py` 期望的列序不一致（实际第 2 列是 `Labelled`、第 9 列是 `Travel_speed`），宽度回归部分因此未运行。
4. 标注帧号与视频帧号不一定相等：本批数据里 `Test` 的标注帧按 10 fps 抽取、视频是 30 fps，需要逐段核对后才能把标注与视频帧对齐；未核对的数据不做强行匹配。
