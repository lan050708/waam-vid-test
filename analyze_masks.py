# -*- coding: utf-8 -*-
"""熔池掩膜几何参数提取与分割指标计算（独立实现，不引用原仓库代码）。

输入
----
--pred-dir : 预测二值掩膜目录（PNG，非零像素视为前景）
--gt-dir   : 人工二值掩膜目录（PNG，文件名与预测掩膜对应，仅后缀不同）
--out-dir  : 输出目录（geometry.csv / metrics.csv / geometry_plot.png）
--source   : 数据来源说明，写入 CSV 的 source 列
--res      : 掩膜对应原图分辨率，形如 1280x1024
--self-test: 只做合成矩形单元测试，不读真实数据

输出
----
geometry.csv : 每个掩膜（预测 + 人工）的图像坐标几何参数
               area_px2 / width_px / height_px / aspect_ratio / n_components / empty
metrics.csv  : 预测掩膜与人工掩膜的 Dice、IoU、Precision、Recall，
               以及零分母处理约定
geometry_plot.png : 各样本面积与宽高比变化（横轴为样本序号）

单位说明
--------
area_px2 为前景像素计数（像素²，投影面积）；width_px / height_px 为包围盒边长（像素）；
aspect_ratio = width_px / height_px（无量纲）。以上均为图像坐标尺寸，
未经相机标定，不能换算为毫米单位的熔池宽度/长度/熔深。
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

    参数
    ----
    mask : np.ndarray，任意形状二维数组；非零即前景

    返回
    ----
    dict，字段：
      area_px2      前景像素数量（int）
      width_px      水平包围盒宽度 = max_col - min_col + 1（像素；无前景时为 None）
      height_px     竖直包围盒高度 = max_row - min_row + 1（像素；无前景时为 None）
      aspect_ratio  width_px / height_px（无量纲；高度为 0 时为 None）
      bbox_px       (x_min, y_min, x_max, y_max) 像素坐标，含端点
      n_components  4 连通域个数（不清除任何区域，只计数）
      empty         是否为空掩膜
    """
    fg = mask > 0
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

    rows = np.flatnonzero(fg.any(axis=1))
    cols = np.flatnonzero(fg.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1])
    x0, x1 = int(cols[0]), int(cols[-1])
    out["width_px"] = x1 - x0 + 1
    out["height_px"] = y1 - y0 + 1
    if out["height_px"] > 0:
        out["aspect_ratio"] = out["width_px"] / out["height_px"]
    out["bbox_px"] = (x0, y0, x1, y1)

    n, _ = cv2.connectedComponents(fg.astype(np.uint8), connectivity=4)
    out["n_components"] = int(n - 1)  # 去掉背景标签
    out["empty"] = False
    return out


# --------------------------------------------------------------------------- #
# 分割指标
# --------------------------------------------------------------------------- #
def seg_metrics(pred, gt):
    """计算 Dice / IoU / Precision / Recall（像素集合口径）。

    定义（P 为预测前景像素集合，G 为人工标注前景像素集合）：
      Dice      = 2|P∩G| / (|P|+|G|)
      IoU       = |P∩G| / |P∪G|
      Precision = |P∩G| / |P|
      Recall    = |P∩G| / |G|

    零分母约定（显式记录，不静默跳过）：
      |P|+|G| = 0  → Dice / IoU 记 1.0，note="both_empty"（两者皆空视为完全一致）
      |P| = 0，|G| > 0 → Precision 记 0.0，note 追加 "pred_empty"
      |G| = 0，|P| > 0 → Recall 记 0.0，note 追加 "gt_empty"
    无法定义的值写 None（CSV 中留空），不用 0 冒充。
    """
    p = pred > 0
    g = gt > 0
    inter = int(np.logical_and(p, g).sum())
    p_sum = int(p.sum())
    g_sum = int(g.sum())
    union = p_sum + g_sum - inter

    notes = []
    if p_sum + g_sum == 0:
        dice = 1.0
        iou = 1.0
        notes.append("both_empty")
    else:
        dice = 2.0 * inter / (p_sum + g_sum)
        iou = inter / union if union > 0 else None

    if p_sum == 0:
        precision = 0.0 if g_sum > 0 else 1.0
        if g_sum > 0:
            notes.append("pred_empty")
    else:
        precision = inter / p_sum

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
    """把 <idx>_<stem>_pred.png / _gt.png 归一化为同一配对键。"""
    base = os.path.splitext(os.path.basename(name))[0]
    base = re.sub(r"_(pred|gt|mask|label)$", "", base)
    return base


def pair_files(pred_dir, gt_dir):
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
    """合成矩形：宽 20 px、高 10 px，面积 200 px²，宽高比 2；与自身比较 Dice=IoU=1。"""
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

    # 空掩膜行为
    empty = np.zeros((16, 16), np.uint8)
    ge = mask_geometry(empty)
    me = seg_metrics(empty, empty)
    print(f"  空掩膜: empty={ge['empty']} area={ge['area_px2']} width={ge['width_px']} "
          f"dice={me['dice']} iou={me['iou']} note={me['note']}")
    ok = ok and ge["empty"] and ge["width_px"] is None and me["dice"] == 1.0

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
    os.makedirs(out_dir, exist_ok=True)
    keys, preds, gts, miss_pred, miss_gt = pair_files(pred_dir, gt_dir)
    print(f"配对样本数: {len(keys)}；缺预测: {len(miss_pred)}；缺人工: {len(miss_gt)}")
    for k in miss_pred:
        print(f"  [缺预测] {k}")
    for k in miss_gt:
        print(f"  [缺人工] {k}")

    geo_rows, met_rows = [], []
    for i, k in enumerate(keys):
        pred = cv2.imread(preds[k], cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(gts[k], cv2.IMREAD_GRAYSCALE)
        if pred is None or gt is None:
            print(f"  [读取失败] {k}")
            continue
        if pred.shape != gt.shape:
            print(f"  [尺寸不一致] {k}: pred{pred.shape} gt{gt.shape} → 跳过")
            continue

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
    print("\n样本几何（预测掩膜）:")
    print(f"{'#':>2} {'area_px2':>9} {'W_px':>5} {'H_px':>5} {'W/H':>6} {'comp':>4} {'empty':>5}")
    for r in geo_rows:
        if r["mask_type"] != "prediction":
            continue
        print(f"{r['sample_index']:>2} {r['area_px2']:>9} {str(r['width_px']):>5} {str(r['height_px']):>5} "
              f"{str(r['aspect_ratio']):>6} {r['n_components']:>4} {r['empty']:>5}")

    d = [r["dice"] for r in met_rows]
    ious = [r["iou"] for r in met_rows if r["iou"] != ""]
    print(f"\n平均 Dice={np.mean(d):.4f}  平均 IoU={np.mean(ious):.4f}  n={len(met_rows)}")
    print("零分母/异常样本:", [r["sample"] for r in met_rows if r["zero_denominator_note"]])

    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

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
    ap = argparse.ArgumentParser(description="熔池掩膜几何与分割指标提取")
    ap.add_argument("--pred-dir", help="预测掩膜目录（PNG）")
    ap.add_argument("--gt-dir", help="人工掩膜目录（PNG）")
    ap.add_argument("--out-dir", default="output", help="输出目录")
    ap.add_argument("--source", default="WAAM-ViD Test (CC BY-NC-ND 4.0)", help="数据来源说明")
    ap.add_argument("--res", default="1280x1024", help="掩膜对应图像分辨率 WxH")
    ap.add_argument("--self-test", action="store_true", help="只运行合成矩形单元测试")
    ap.add_argument("--no-plot", action="store_true", help="不绘图")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(self_test())
    if not (args.pred_dir and args.gt_dir):
        ap.error("需要 --pred-dir 与 --gt-dir（或使用 --self-test）")
    analyze(args.pred_dir, args.gt_dir, args.out_dir, args.source, args.res, plot=not args.no_plot)


if __name__ == "__main__":
    main()
