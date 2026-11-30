# 来源、版本与再分发边界

本文件记录本次测试所用的上游仓库与数据集的**确切版本**，以及"哪些内容可以进仓库、哪些必须只留本地"。

## 1. 上游代码仓库

| 项 | 值 |
| --- | --- |
| 仓库 | <https://github.com/IFRA-Cranfield/WAAM-ViD> |
| 分支 | `main` |
| 提交 SHA | `a2ba54d19c7bad0d0bf8291917e88b8838b834f4`（2025-10-29，提交说明 "Update README.md"） |
| 获取方式 | 浅克隆：`git clone --depth 1 --single-branch https://github.com/IFRA-Cranfield/WAAM-ViD.git`（仓库只有 1 个提交，克隆后 `.git/shallow` 存在） |
| 许可 | 仓库内**没有** LICENSE / COPYING 文件，未声明开源许可 |

> 由于上游未声明许可，本仓库不复制其源码，也不改写后再分发。复现时请自行克隆，并在本地副本中做最小适配。

## 2. 数据集

| 项 | 值 |
| --- | --- |
| DOI | <https://doi.org/10.57996/cran.ceres-2763> |
| 平台 | Cranfield Online Research Data (CORD)，handle `1826/23916` |
| 发布方 | Cranfield University |
| 发布日期 | 2025-10-10 |
| 许可 | **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International**（CC BY-NC-ND 4.0）<br><https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode> |
| 规模（发布页描述） | 110 段视频、5 个视角；被动相机 Xiris XVC-1000（80 段）、主动激光 CAVITAR C400-H（30 段）；平均约 26.5 s、25–30 fps |

官方归档共 3 个文件（发布页显示的体积）：

| 文件 | 发布页体积 | 本地实际字节数 | SHA-256（前 16 位） |
| --- | --- | --- | --- |
| `WAAMViD.zip` | 3.64 GB | 未保留原始压缩包（解压后未留存） | — |
| `READ_ME.pdf` | 149.67 KB | 153,262 B | `121d726a…197e7b61` |
| `WAMVID_metadata.csv` | 472.27 KB | 483,605 B | `994ed587…7220be09` |

本次实际使用到的解压内容：

| 内容 | 字节数 | SHA-256（前 16 位） | 用途 |
| --- | --- | --- | --- |
| `Test/`（1650 张 JPG + `_annotations.coco.json`） | 113.5 MB | — | 测试样本与人工掩膜来源 |
| `Test/_annotations.coco.json` | 2,300.9 KB | — | COCO 格式多边形标注 |
| `model_checkpoint/semantic_segmentation.pth` | 168,352,185 B | `8366ef37…0c7749b7` | 原作者训练的 DeepLabv3 熔池分割权重 |
| `250312-111515-video_5.mp4` | 36,046,891 B | `ff8aeb4e…` | 视频读取测试（1280×1024、30 fps、851 帧、28.37 s） |

未使用但已下载的内容：`model_checkpoint/WAAM_ViDNet.pth`（328.9 MB，宽度回归权重）、`Cycle_1/`（主动学习第 1 轮标注，1098 个唯一帧 ×3 份增强副本）。

## 3. 为什么仓库里没有数据和权重

1. **许可**：CC BY-NC-ND 4.0 允许非商业性使用与再分发（需署名），但**不允许演绎（NoDerivatives）**。由原始视频/图像生成的掩膜、叠加图、逐帧裁剪、逐样本几何量是否构成"演绎作品"存在解释空间，没有明确授权时**不应**放入任何远程仓库（包括私有仓库）。
2. **体积**：数据与权重合计 GB 级，不适合放进 Git。
3. **可追溯**：直接引用 DOI 与 SHA 比复制一份副本更可靠，也避免版本漂移。

因此本仓库只保留：独立编写的代码、来源链接、自行撰写的测试摘要、合成矩形测试结果、以及**不含任何单样本信息的汇总统计**。
真实图像、掩膜、叠加图与逐样本指标仅保存在本地，供课堂现场核验。

## 4. 引用

使用该数据集或上游代码时，请引用原作者论文：

- K. W. Kim, A. Kamerkar, T.-E. Chiu, I. Abdi, J. Qin, W. Suder, S. Asif,
  "WAAM-ViD: Towards Universal Vision-based Monitoring for Wire Arc Additive Manufacturing",
  *Frontiers in Manufacturing Technology*, vol. 5, 2025. DOI: <https://doi.org/10.3389/fmtec.2025.1676365>

数据集本身请引用 DOI <https://doi.org/10.57996/cran.ceres-2763>。
