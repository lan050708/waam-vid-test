# waam-vid-test

对公开数据集 **WAAM-ViD**（Wire Arc Additive Manufacturing Video Dataset）的**个人学习性测试复现**记录。

> 本仓库是第三方（课程练习）的独立测试工程，**不是** WAAM-ViD 的原作者项目，也**不是**官方仓库；
> 原作者为 Cranfield University 的 IFRA 团队（见 [DATA_SOURCE.md](DATA_SOURCE.md)）。
> 仓库内所有代码为本仓库作者独立编写，未复制原项目源码或原项目 README。

## 这个仓库包含什么

| 文件 | 说明 |
| --- | --- |
| `analyze_masks.py` | 独立编写的熔池二值掩膜几何/指标程序：面积、包围盒宽高、宽高比、连通域个数，以及 Dice / IoU / Precision / Recall；内置合成矩形单元测试 |
| `results/synthetic_rect_test.txt` | 合成矩形（20 px × 10 px）单元测试的实际运行输出 |
| `results/aggregate_stats.csv` | 汇总统计（仅均值，不含任何逐样本数据） |
| `TEST_SUMMARY.md` | 测试摘要：环境、实际运行命令、指标、结论与局限 |
| `DATA_SOURCE.md` | 原仓库与数据集的版本、DOI、许可、文件校验值与再分发边界 |
| `requirements.txt` | 运行 `analyze_masks.py` 所需的第三方依赖 |

仓库**不包含**：原始视频、图像、COCO 标注、标定数据、模型权重、原作者代码，以及任何含原图内容的叠加图或逐样本衍生结果。原因见 [DATA_SOURCE.md](DATA_SOURCE.md#3-为什么仓库里没有数据和权重)。

## 用法

```bash
python -m pip install -r requirements.txt

# 1) 合成矩形自检（不需要任何真实数据）
python analyze_masks.py --self-test

# 2) 对本地已有的掩膜目录做几何与指标分析
python analyze_masks.py \
  --pred-dir  <预测掩膜目录> \
  --gt-dir    <人工掩膜目录> \
  --out-dir   <输出目录> \
  --source    "WAAM-ViD Test split" \
  --res       1280x1024
```

- 预测/人工掩膜为同名 PNG，仅 `_pred` / `_gt` 后缀不同；非零像素视为前景。
- 输出 `geometry.csv`（每个掩膜的 `area_px2`、`width_px`、`height_px`、`aspect_ratio`、`n_components`、`empty`）、`metrics.csv`（Dice / IoU / Precision / Recall 及零分母说明）、`geometry_plot.png`。
- 所有输入输出路径都由命令行参数给出，脚本内没有写死任何本机路径。

## 结果摘要

在本地对 **10 张** WAAM-ViD 官方 Test 划分的真实熔池图像做了推理（使用原作者发布的 DeepLabv3 分割权重，CPU），再用本仓库的 `analyze_masks.py` 计算指标：

| 指标 | 值 |
| --- | --- |
| 样本数 | 10 |
| Dice（均值） | 0.9474 |
| Precision（均值） | 0.9482 |
| Recall（均值） | 0.9479 |
| IoU（均值，256² 推理分辨率） | 0.9013 |
| IoU（均值，最近邻还原到 1280×1024） | 0.9045 |
| 平均面积（预测 / 人工） | 74,355 / 74,681 px² |
| 平均宽高比（预测 / 人工） | 2.447 / 2.480 |

合成矩形单元测试：`area_px2=200`、`width_px=20`、`height_px=10`、`aspect_ratio=2.0`、与自身比较 `Dice=IoU=1` → **PASS**。

以上都是**图像坐标**（像素）量，没有相机标定，**不能**当作毫米单位的熔池宽度/长度/熔深；样本量只有 10 张，仅代表有限样本测试，不代表模型泛化能力。详见 [TEST_SUMMARY.md](TEST_SUMMARY.md)。

## 许可与致谢

- 数据集：**CC BY-NC-ND 4.0**（署名—非商业性使用—禁止演绎）。本仓库不转载任何数据、标注、权重或其衍生图像，仅给出出处与链接，以符合该许可。
- 原作者代码：上游仓库未提供 LICENSE 文件，因此本仓库**不复制**其源码；复现时需要自行克隆上游仓库。
- 引用数据集/代码时请引用原作者论文（见 [DATA_SOURCE.md](DATA_SOURCE.md)）。
- 本仓库作者独立编写的部分（`analyze_masks.py` 及文档）可自由用于学习与教学。
