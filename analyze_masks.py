# -*- coding: utf-8 -*-
"""熔池掩膜几何参数提取与分割指标计算（独立实现，不引用原仓库代码）。

用途
----
读取一批**二值掩膜**（预测结果与人工标注），逐张统计图像坐标下的几何参数，
并在预测掩膜与人工掩膜之间计算重合度指标，最后把结果写成 CSV 与曲线图。
本脚本只做"掩膜 → 数值"的后处理，不含任何模型、训练或图像读取逻辑，
因此对任何来源的二值掩膜都适用。

输入
----
--pred-dir : 预测二值掩膜目录（PNG，非零像素视为前景）
--gt-dir   : 人工二值掩膜目录（PNG，文件名与预测掩膜对应，仅后缀不同）
--out-dir  : 输出目录（geometry.csv / metrics.csv / geometry_plot.png）
--source   : 数据来源说明，写入 CSV 的 source 列
--res      : 掩膜对应原图分辨率，形如 1280x1024（仅作为标识写入 CSV，不参与计算）
--self-test: 只做合成矩形单元测试，不读真实数据

输出
----
geometry.csv : 每个掩膜（预测 + 人工）的图像坐标几何参数
               area_px2 / width_px / height_px / aspect_ratio / n_components / empty
metrics.csv  : 预测掩膜与人工掩膜的 Dice、IoU、Precision、Recall，
               以及零分母处理约定
geometry_plot.png : 各样本面积与宽高比变化（横轴为样本序号）

坐标与单位约定
--------------
- 图像坐标：x 向右为列号（column），y 向下为行号（row），原点在左上角。
- 数组索引是 [行, 列] = [y, x]，与 OpenCV 一致；本文件里据此区分 width（列方向）与 height（行方向）。
- area_px2 为前景像素计数（像素²，即投影面积）；width_px / height_px 为包围盒边长（像素）；
  aspect_ratio = width_px / height_px（无量纲）。
- 以上均为**图像坐标尺寸**，未经相机标定与观测平面确认，不能换算为毫米单位的
  熔池宽度 / 长度 / 熔深，也不代表物理形貌。

处理流程
--------
1. 用文件名归一化把 `xxx_pred.png` 与 `xxx_gt.png` 配成一对（见 norm_key）；
2. 逐对读取为灰度图，非零即前景（支持 0/1 与 0/255 两种写法）；
3. 分别算预测、人工的几何量，按 mask_type 写入 geometry.csv；
4. 计算两者重合度指标，写入 metrics.csv，并把零分母情况写进 note 列；
5. 可选地画面积与宽高比随样本序号变化的曲线。

运行环境
--------
Python 3.8+，依赖 numpy、opencv-python、matplotlib（仅在绘图时导入）。
"""

import argparse
import csv
import glob
import os
import re
import sys

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# 基础几何
# --------------------------------------------------------------------------- #
def mask_geometry(mask):
    """统计单张二值掩膜的几何参数。

    只做计数与索引运算，不做插值、不改变掩膜内容；空掩膜直接返回"缺失值 + empty=True"。

    参数
    ----
    mask : np.ndarray，任意形状二维数组；非零即前景
           （兼容 0/1 的 uint8、0/255 的 PNG、以及 bool 数组）

    返回
    ----
    dict，字段：
      area_px2      前景像素数量（int）——即前景像素个数，等价于投影面积（px²）
      width_px      水平包围盒宽度 = max_col - min_col + 1（像素；无前景时为 None）
      height_px     竖直包围盒高度 = max_row - min_row + 1（像素；无前景时为 None）
      aspect_ratio  width_px / height_px（无量纲；高度为 0 时为 None）
      bbox_px       (x_min, y_min, x_max, y_max) 像素坐标，含端点
      n_components  4 连通域个数（不清除任何区域，只计数）
      empty         是否为空掩膜

    注意
    ----
    - 宽高用"最大索引 - 最小索引 + 1"，是因为端点像素本身各占 1 个像素；
      这也与表格里"宽 20 像素、高 10 像素的矩形"字面含义一致（差值 19/9）。
    - 宽高描述的是**轴对齐包围盒**，不是熔池的真实长度/宽度：
      斜放的椭圆熔池会让包围盒明显大于实际投影尺寸。
    """
    # 统一转成布尔前景图，后续只关心"是否属于前景"，不再关心灰度值大小
    fg = mask > 0
    # 先按"空掩膜"初始化：所有尺寸类字段为 None，避免用 0 冒充有效测量值
    out = {
        "area_px2": int(fg.sum()),
        "width_px": None,
        "height_px": None,
        "aspect_ratio": None,
        "bbox_px": None,
        "n_components": 0,
        "empty": True,
    }
    if out["area_px2"] == 0:
        return out

    # 逐行/逐列判断"是否存在前景"，取第一个与最后一个 True 的位置即为包围盒边界。
    # rows 记录含前景的行号（y 方向），cols 记录含前景的列号（x 方向）。
    rows = np.flatnonzero(fg.any(axis=1))
    cols = np.flatnonzero(fg.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1])
    x0, x1 = int(cols[0]), int(cols[-1])
    out["width_px"] = x1 - x0 + 1      # 列方向跨度 = 宽度
    out["height_px"] = y1 - y0 + 1     # 行方向跨度 = 高度
    if out["height_px"] > 0:
        out["aspect_ratio"] = out["width_px"] / out["height_px"]
    out["bbox_px"] = (x0, y0, x1, y1)

    # 4 连通（只认上下左右相邻），用于发现熔池掩膜被拆成多块的情况；
    # 这里只计数、不合并也不删除任何区域。OpenCV 返回值含背景标签，故减 1。
    n, _ = cv2.connectedComponents(fg.astype(np.uint8), connectivity=4)
    out["n_components"] = int(n - 1)  # 去掉背景标签
    out["empty"] = False
    return out


# --------------------------------------------------------------------------- #
# 分割指标
# --------------------------------------------------------------------------- #
def seg_metrics(pred, gt):
    """计算 Dice / IoU / Precision / Recall（像素集合口径）。

    把掩膜视为像素集合再用集合运算，而不是对灰度做回归，因此不需要任何阈值参数
    （调用方传入的掩膜应当已经是二值结果；本函数内部再用 `> 0` 兜底一次）。

    定义（P 为预测前景像素集合，G 为人工标注前景像素集合，|·| 表示像素个数）：
      Dice      = 2|P∩G| / (|P|+|G|)          值域 [0,1]，1 表示完全重合
      IoU       = |P∩G| / |P∪G|               值域 [0,1]，恒有 IoU ≤ Dice
      Precision = |P∩G| / |P|                 预测里有多少是真正的熔池
      Recall    = |P∩G| / |G|                 人工标注里有多少被预测到
      其中 |P∪G| = |P| + |G| - |P∩G|（容斥原理，避免真的做逐像素并集运算）

    零分母约定（显式记录，不静默跳过）：
      |P|+|G| = 0  → Dice / IoU 记 1.0，note="both_empty"（两者皆空视为完全一致）
      |P| = 0，|G| > 0 → Precision 记 0.0，note 追加 "pred_empty"
      |G| = 0，|P| > 0 → Recall 记 0.0，note 追加 "gt_empty"
    无法定义的值写 None（CSV 中留空），不用 0 冒充。

    参数
    ----
    pred, gt : np.ndarray，形状必须相同的二值/灰度掩膜

    返回
    ----
    dict：intersection / pred / gt / union 的像素计数，四个指标，以及 note 字符串
    """
    p = pred > 0
    g = gt > 0
    # 三个基础计数：交集、预测总量、人工总量；并集由容斥原理推出
    inter = int(np.logical_and(p, g).sum())
    p_sum = int(p.sum())
    g_sum = int(g.sum())
    union = p_sum + g_sum - inter

    notes = []  # 记录本次触发了哪些零分母约定，便于事后筛样本
    if p_sum + g_sum == 0:
        # 两者皆空：这是"完全一致"的退化情形，按约定记满分为 1.0，并标注 both_empty
        dice = 1.0
        iou = 1.0
        notes.append("both_empty")
    else:
        dice = 2.0 * inter / (p_sum + g_sum)
        iou = inter / union if union > 0 else None

    # Precision：分母是预测像素数；预测为空时按"是否也真的没有熔池"给 1.0 或 0.0
    if p_sum == 0:
        precision = 0.0 if g_sum > 0 else 1.0
        if g_sum > 0:
            notes.append("pred_empty")
    else:
        precision = inter / p_sum

    # Recall：分母是人工标注像素数；标注为空时同理
    if g_sum == 0:
        recall = 0.0 if p_sum > 0 else 1.0
        if p_sum > 0:
            notes.append("gt_empty")
    else:
        recall = inter / g_sum

    return dict(inter_px=inter, pred_px=p_sum, gt_px=g_sum, union_px=union,
                dice=dice, iou=iou, precision=precision, recall=recall,
                note=";".join(notes))


# --------------------------------------------------------------------------- #
# 文件配对
# --------------------------------------------------------------------------- #
def norm_key(name):
    """把 <idx>_<stem>_pred.png / _gt.png 归一化为同一配对键。

    例：`00_video_5_0112_pred.png` 与 `00_video_5_0112_gt.png` 都归一化为
    `00_video_5_0112`，从而能一对一匹配，而不依赖两个目录内的文件顺序。

    注意：只去掉末尾一个后缀；若同一目录里存在归一化后同名的文件（例如
    `a.png` 与 `a_gt.png` 同时出现在预测目录），字典会把后来的覆盖掉，
    因此同一掩膜类型只应放一种命名。
    """
    base = os.path.splitext(os.path.basename(name))[0]   # 去掉 .png 扩展名
    base = re.sub(r"_(pred|gt|mask|label)$", "", base)   # 去掉表示掩膜类型的后缀
    return base


def pair_files(pred_dir, gt_dir):
    """在两个目录中按归一化键配对，并返回三个集合：

    keys         两者都有、可参与评价的样本（按字母序，保证输出顺序稳定）
    missing_pred 只有人工掩膜、缺预测结果的样本
    missing_gt   只有预测结果、缺人工掩膜的样本

    缺一侧的样本不会被静默忽略——调用方会把它们打印出来，由人来判断
    是漏跑、命名不一致还是数据本身缺失。
    """
    preds = {norm_key(p): p for p in glob.glob(os.path.join(pred_dir, "*.png"))}
    gts = {norm_key(p): p for p in glob.glob(os.path.join(gt_dir, "*.png"))}
    keys = sorted(set(preds) & set(gts))
    missing_pred = sorted(set(gts) - set(preds))
    missing_gt = sorted(set(preds) - set(gts))
    return keys, preds, gts, missing_pred, missing_gt


# --------------------------------------------------------------------------- #
# 合成单元测试
# --------------------------------------------------------------------------- #
def self_test():
    """合成矩形单元测试：用已知答案的数据验证几何与指标公式本身。

    只验证"程序算得对"，不涉及任何真实熔池数据，因此可以在没有数据集的
    机器上独立运行（`python analyze_masks.py --self-test`）。

    三个用例：
      1. 20×10 的实心矩形 → 面积 200、宽 20、高 10、宽高比 2.0、单连通域；
         再与自身比较，Dice = IoU = Precision = Recall = 1。
      2. 全空掩膜 → empty=True、尺寸类字段为 None（不写 0）、与自身比较按约定 both_empty 记 1.0。
      3. 两个互不相连的方块 → 连通域计数为 2（验证不会把多块区域悄悄合并或丢弃）。

    返回 0 表示全部通过，1 表示有失败项（可直接作为进程退出码）。
    """
    # ---- 用例 1：实心矩形。切片 [10:20, 5:25] 是 10 行 × 20 列 ----
    m = np.zeros((64, 64), np.uint8)
    m[10:20, 5:25] = 1  # 高 10 行、宽 20 列
    geo = mask_geometry(m)
    met = seg_metrics(m, m)

    print("== 合成矩形单元测试 ==")
    print(f"  期望 area=200 width=20 height=10 aspect=2.0 dice=1 iou=1")
    print(f"  实际 area={geo['area_px2']} width={geo['width_px']} height={geo['height_px']} "
          f"aspect={geo['aspect_ratio']}")
    print(f"  实际 dice={met['dice']} iou={met['iou']} precision={met['precision']} "
          f"recall={met['recall']} components={geo['n_components']}")

    ok = (geo["area_px2"] == 200 and geo["width_px"] == 20 and geo["height_px"] == 10
          and abs(geo["aspect_ratio"] - 2.0) < 1e-9 and geo["n_components"] == 1
          and met["dice"] == 1.0 and met["iou"] == 1.0)

    # ---- 用例 2：空掩膜。重点看"缺失值是否为 None 而不是 0"以及零分母约定 ----
    # 空掩膜行为
    empty = np.zeros((16, 16), np.uint8)
    ge = mask_geometry(empty)
    me = seg_metrics(empty, empty)
    print(f"  空掩膜: empty={ge['empty']} area={ge['area_px2']} width={ge['width_px']} "
          f"dice={me['dice']} iou={me['iou']} note={me['note']}")
    ok = ok and ge["empty"] and ge["width_px"] is None and me["dice"] == 1.0

    # ---- 用例 3：两个分离的方块，验证连通域只计数、不合并 ----
    # 多连通域计数
    two = np.zeros((64, 64), np.uint8)
    two[5:15, 5:15] = 1
    two[40:50, 40:50] = 1
    g2 = mask_geometry(two)
    print(f"  两连通域: components={g2['n_components']} area={g2['area_px2']}")
    ok = ok and g2["n_components"] == 2

    print("  结果:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# 真实数据分析
# --------------------------------------------------------------------------- #
def analyze(pred_dir, gt_dir, out_dir, source, res, plot=True):
    """对真实掩膜目录执行完整分析：配对 → 几何 → 指标 → 写出 CSV → 画图。

    参数
    ----
    pred_dir : 预测掩膜目录（PNG）
    gt_dir   : 人工掩膜目录（PNG）
    out_dir  : 输出目录，不存在会自动创建
    source   : 数据来源字符串，原样写入两张 CSV 的 source 列
    res      : 图像分辨率标签（如 "1280x1024"），原样写入 CSV，仅作标识
    plot     : 是否绘制 geometry_plot.png

    返回
    ----
    (geo_rows, met_rows) ：写入 CSV 的原始行列表，便于调用方进一步统计

    失败处理：某对文件读不出来或两图尺寸不一致时，打印原因并跳过该样本，
    不会中断整批分析，也不会用 0 填充一个虚假结果。
    """
    os.makedirs(out_dir, exist_ok=True)
    # 先配对：得到"两边都有"的样本键，以及只缺一侧的样本（打印出来供人工核对）
    keys, preds, gts, miss_pred, miss_gt = pair_files(pred_dir, gt_dir)
    print(f"配对样本数: {len(keys)}；缺预测: {len(miss_pred)}；缺人工: {len(miss_gt)}")
    for k in miss_pred:
        print(f"  [缺预测] {k}")
    for k in miss_gt:
        print(f"  [缺人工] {k}")

    geo_rows, met_rows = [], []   # 两张 CSV 的行缓冲，最后一次性写出
    for i, k in enumerate(keys):
        # 只按灰度读取、不做任何阈值/裁剪：掩膜文件的约定是"非零即前景"
        pred = cv2.imread(preds[k], cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(gts[k], cv2.IMREAD_GRAYSCALE)
        if pred is None or gt is None:
            # 文件损坏或不是有效图像：记录并跳过，不写入伪造的 0 值
            print(f"  [读取失败] {k}")
            continue
        if pred.shape != gt.shape:
            # 尺寸不同的两张掩膜无法做像素级集合运算，宁可跳过也不能自动缩放
            print(f"  [尺寸不一致] {k}: pred{pred.shape} gt{gt.shape} → 跳过")
            continue

        # 同一对样本写两行几何记录，用 mask_type 区分，便于在 CSV 中分别透视/筛选
        gp = mask_geometry(pred)
        gg = mask_geometry(gt)
        for tag, g in (("prediction", gp), ("ground_truth", gg)):
            geo_rows.append(dict(
                sample=k, sample_index=i, mask_type=tag,
                area_px2=g["area_px2"],
                width_px="" if g["width_px"] is None else g["width_px"],
                height_px="" if g["height_px"] is None else g["height_px"],
                aspect_ratio="" if g["aspect_ratio"] is None else round(g["aspect_ratio"], 4),
                n_components=g["n_components"],
                empty=int(g["empty"]),
                resolution=res, source=source,
            ))

        m = seg_metrics(pred, gt)
        met_rows.append(dict(
            sample=k, mask_type="prediction_vs_ground_truth",
            resolution=res, source=source,
            dice=round(m["dice"], 4),
            iou="" if m["iou"] is None else round(m["iou"], 4),
            precision=round(m["precision"], 4),
            recall=round(m["recall"], 4),
            inter_px=m["inter_px"], pred_px=m["pred_px"], gt_px=m["gt_px"], union_px=m["union_px"],
            zero_denominator_note=m["note"],
        ))

    # 两张 CSV 都用 utf-8-sig（带 BOM）：Windows 下 Excel 直接双击打开不会乱码，
    # 而 pandas / Python 读取时也能正常识别。列顺序取自首行的键，保证与 dict 一致。
    geo_path = os.path.join(out_dir, "geometry.csv")
    with open(geo_path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(geo_rows[0].keys()))
        wr.writeheader()
        wr.writerows(geo_rows)

    met_path = os.path.join(out_dir, "metrics.csv")
    with open(met_path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(met_rows[0].keys()))
        wr.writeheader()
        wr.writerows(met_rows)

    print(f"已写出 {geo_path} ({len(geo_rows)} 行)")
    print(f"已写出 {met_path} ({len(met_rows)} 行)")

    # 控制台汇总
    # 控制台只打印预测一侧的几何量，便于和人工掩膜的两行 CSV 对照查看
    print("\n样本几何（预测掩膜）:")
    print(f"{'#':>2} {'area_px2':>9} {'W_px':>5} {'H_px':>5} {'W/H':>6} {'comp':>4} {'empty':>5}")
    for r in geo_rows:
        if r["mask_type"] != "prediction":
            continue
        print(f"{r['sample_index']:>2} {r['area_px2']:>9} {str(r['width_px']):>5} {str(r['height_px']):>5} "
              f"{str(r['aspect_ratio']):>6} {r['n_components']:>4} {r['empty']:>5}")

    # 平均 Dice / IoU 只对"有定义"的值求平均：IoU 为空字符串（无法定义）的样本不参与，
    # 这样既不把缺失当 0，也不会因为某个样本退化而拉低整体均值。
    d = [r["dice"] for r in met_rows]
    ious = [r["iou"] for r in met_rows if r["iou"] != ""]
    print(f"\n平均 Dice={np.mean(d):.4f}  平均 IoU={np.mean(ious):.4f}  n={len(met_rows)}")
    print("零分母/异常样本:", [r["sample"] for r in met_rows if r["zero_denominator_note"]])

    if plot:
        # 绘图依赖较重，只在需要时才导入；Agg 后端保证无显示环境（服务器/脚本）也能出图
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # 预测与人工各取自己的行；横轴统一用样本序号（无时间戳对应关系时按序号排列）
        pred_geo = [r for r in geo_rows if r["mask_type"] == "prediction"]
        gt_geo = [r for r in geo_rows if r["mask_type"] == "ground_truth"]
        xs = [r["sample_index"] for r in pred_geo]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        axes[0].plot(xs, [r["area_px2"] for r in pred_geo], "o-", label="prediction")
        axes[0].plot([r["sample_index"] for r in gt_geo], [r["area_px2"] for r in gt_geo], "s--", label="ground truth")
        axes[0].set_xlabel("sample index")
        axes[0].set_ylabel("area_px2 (px$^2$)")
        axes[0].set_title("Mask area per sample")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[1].plot(xs, [float(r["aspect_ratio"]) for r in pred_geo], "o-", label="prediction")
        axes[1].plot([r["sample_index"] for r in gt_geo], [float(r["aspect_ratio"]) for r in gt_geo], "s--", label="ground truth")
        axes[1].set_xlabel("sample index")
        axes[1].set_ylabel("aspect ratio W/H")
        axes[1].set_title("Bounding-box aspect ratio per sample")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        p = os.path.join(out_dir, "geometry_plot.png")
        fig.savefig(p, dpi=130)
        print("已写出", p)
    return geo_rows, met_rows


def main():
    """命令行入口：解析参数，按分支执行单元测试或真实数据分析。

    参数全部通过命令行传入（不写死任何本机路径），因此换机器/换数据目录时
    只需改命令，不用改代码。
    """
    ap = argparse.ArgumentParser(description="熔池掩膜几何与分割指标提取")
    ap.add_argument("--pred-dir", help="预测掩膜目录（PNG）")
    ap.add_argument("--gt-dir", help="人工掩膜目录（PNG）")
    ap.add_argument("--out-dir", default="output", help="输出目录")
    ap.add_argument("--source", default="WAAM-ViD Test (CC BY-NC-ND 4.0)", help="数据来源说明")
    ap.add_argument("--res", default="1280x1024", help="掩膜对应图像分辨率 WxH")
    ap.add_argument("--self-test", action="store_true", help="只运行合成矩形单元测试")
    ap.add_argument("--no-plot", action="store_true", help="不绘图")
    args = ap.parse_args()

    # 单元测试分支：直接以测试结果作为进程退出码（0 = 通过），便于 CI 或批处理判断
    if args.self_test:
        sys.exit(self_test())
    # 缺少必要参数时用 argparse 的标准错误提示退出（退出码 2），而不是抛裸异常
    if not (args.pred_dir and args.gt_dir):
        ap.error("需要 --pred-dir 与 --gt-dir（或使用 --self-test）")
    analyze(args.pred_dir, args.gt_dir, args.out_dir, args.source, args.res, plot=not args.no_plot)


if __name__ == "__main__":
    main()
