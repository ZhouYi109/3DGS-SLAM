"""Publish TUM rearrangement comparisons with one panel per evaluation protocol."""

import argparse
import csv
from html import escape
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
from PIL import Image


COLORS = ("#23666a", "#889aa8", "#d28d40", "#736aa5", "#3a829e")


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def output_figure(figure, output, name):
    for suffix in ("png", "svg"):
        figure.savefig(output / f"{name}.{suffix}", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def bars(axis, names, values, colors, title, unit, labels, limits=None):
    positions = np.arange(len(names))
    axis.barh(positions, values, color=colors, height=.62)
    axis.set_yticks(positions, names)
    axis.invert_yaxis()
    axis.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=11)
    axis.set_xlabel(unit, loc="right")
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e2e8ea")
    for spine in axis.spines.values():
        spine.set_visible(False)
    if limits:
        axis.set_xlim(*limits)
    else:
        axis.set_xlim(0, max(values)*1.24)
    for y, value, label in zip(positions, values, labels, strict=True):
        axis.annotate(label, (value, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)


def asset_figure(projects, out):
    cob_dir = projects / "COB-GS/runs/E261-a"
    cob = load(cob_dir / "summary.json")["results"]
    records = [
        ("SAM 2.1＋FlashSplat", "E261", cob["sam2_flashsplat"]["metrics"], cob_dir / "sam2_flashsplat"),
        ("COB-GS", "E261", cob["cob_gs"]["metrics"], cob_dir / "cob_gs"),
    ]
    for name, exp in (("Clean-GS", "E264"), ("LightGaussian", "E265"), ("Trace3D", "E266")):
        choices = sorted((projects / name / "runs").glob(f"{exp}*/summary.json"))
        if choices:
            latest = choices[-1]
            records.append((name, latest.parent.name, load(latest)["metrics"], latest.parent))
    labels = [record[0] for record in records]
    rows = [record[2]["revisit"] for record in records]
    figure, axes = plt.subplots(2, 2, figsize=(13.8, 7.5), layout="constrained")
    figure.suptitle("TUM 糖盒重排 · 固定物体位姿，各方法共用 8 张重访留出帧", fontsize=17, fontweight="bold")
    for axis, key, title, unit, denom, limit in (
        (axes[0, 0], "boundary_f1_1px", "切分边界 ↑", "1 像素容差 F1（%）", None, (0, 100)),
        (axes[0, 1], "depth_hit_15mm", "新位置前景深度 ↑", "15 mm 内命中率（%）", None, (0, 106)),
        (axes[1, 0], "old_residual_rays", "原位置残留 ↓", "旧位置暴露射线中的残留（%）", "old_exposed_rays", (0, 100)),
        (axes[1, 1], "background_hit_15mm", "背景深度 ↑", "15 mm 内命中率（%）", "background_rays", (0, 100)),
    ):
        ratios = [100 * row[key] / (row[denom] if denom else 1) for row in rows]
        values = [f"{row[key]:,}/{row[denom]:,}" if denom else f"{v:.1f}%"
                  for row, v in zip(rows, ratios, strict=True)]
        bars(axis, labels, ratios, COLORS[:len(records)], title, unit, values, limit)
    output_figure(figure, out, "01-rearrangement-metrics")

    frame = "0087.png"
    figure, axes = plt.subplots(len(records), 3, figsize=(12.2, 2.25*len(records)), squeeze=False, layout="constrained")
    figure.suptitle("同一张重访留出帧 0087 · TUM 糖盒", fontsize=16, fontweight="bold")
    for index, (label, _, _, directory) in enumerate(records):
        with Image.open(directory / "revisit" / frame) as image:
            pixels = np.asarray(image)
        for col, axis in enumerate(axes[index]):
            axis.imshow(np.array_split(pixels, 3, axis=1)[col])
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[index, 0].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=13)
    for axis, label in zip(axes[0], ("实拍与标注", "预测归属叠加", "重排后渲染"), strict=True):
        axis.set_title(label, fontsize=11)
    output_figure(figure, out, "02-heldout-0087")

    figure, axes = plt.subplots(1, 2, figsize=(11.8, 3.6), layout="constrained")
    figure.suptitle("同一批背景射线 · 相对 SAM 2.1＋FlashSplat 的逐射线变化", fontsize=15, fontweight="bold")
    names = [record[0] for record in records[1:]]
    pair = load(cob_dir / "summary.json")["pairs"]
    gain = [pair["cob_only_hit"]]
    loss = [pair["flash_only_hit"]]
    for _, _, _, directory in records[2:]:
        details = load(directory / "summary.json")
        gain.append(details["method_only_hit"])
        loss.append(details["flash_only_hit"])
    for axis, values, title, color in ((axes[0], gain, "参考漏判、该方法命中 ↑", "#23666a"),
                                       (axes[1], loss, "参考命中、该方法退化 ↓", "#d28d40")):
        bars(axis, names, values, [color]*len(values), title, "背景射线数", [f"{v:,}" for v in values],
             (0, 1.2*max(gain+loss)))
    output_figure(figure, out, "04-background-paired-rays")

    with (out / "rearrangement.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["method", "experiment", "split", "boundary_f1_1px", "depth_hit_15mm", "depth_mae_mm",
                  "foreground_rays", "old_exposed_rays", "old_residual_rays", "background_rays",
                  "background_hit_15mm", "background_new_bad_rays", "primitives", "psnr", "ssim", "lpips"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for method, exp, metrics, _ in records:
            for split, row in metrics.items():
                writer.writerow(dict(method=method, experiment=exp, split=split, **row))
    return records


def diagnostics(projects, out, records):
    cd = load(projects / "3DGS-CD/runs/E263-b/summary.json")
    sgs = load(projects / "SGS-SLAM/runs/E262-b/summary.json")
    sem_runs = sorted((projects / "SemGauss-SLAM/runs").glob("E269*/summary.json"))
    ulf_runs = sorted((projects / "ULF-Loc/runs").glob("E268*/summary.json"))
    game_runs = sorted((projects / "GaME/runs").glob("E267*/summary.json"))
    fixed = cd["fixed_mask_diagnostic"]["candidates"][0]
    figure, axes = plt.subplots(2, 3, figsize=(15.4, 7.0), layout="constrained")
    figure.suptitle("其他基线验证 · 各指标按任务独立阅读", fontsize=17, fontweight="bold")
    keep = [row[2]["revisit"]["primitives"]/1000 for row in records]
    bars(axes[0, 0], [row[0] for row in records], keep, COLORS[:len(records)], "全图高斯数", "千个",
         [f"{1000*v:,.0f}" for v in keep])
    bars(axes[0, 1], ["自动候选", "固定掩码诊断"], [cd["candidates"][0]["inliers"], fixed["inliers"]],
         COLORS[:2], "3DGS-CD 物体估姿诊断", "PnP 内点数", [f'{m["inliers"]}/{m["matches"]}'
         for m in (cd["candidates"][0], fixed)])
    axes[0, 1].text(0, -.29, "自动候选未通过糖盒身份核验", transform=axes[0, 1].transAxes, fontsize=9)
    if ulf_runs:
        ulf = load(ulf_runs[-1])
        rows = [ulf["phases"][visit][stage] for visit in ("source", "revisit") for stage in ("coarse", "dense")]
        bars(axes[0, 2], ["旧访粗", "旧访精", "重访粗", "重访精"], [r["success_50mm_5deg"] for r in rows],
             (COLORS[0], COLORS[2])*2, "ULF-Loc 相机定位", "≤50 mm、≤5° 的帧数",
             [f'{r["success_50mm_5deg"]}/{r["total"]}' for r in rows], (0, 10))
    else:
        pending(axes[0, 2], "ULF-Loc 相机定位")
    slam_names, slam_results = ["SGS-SLAM"], [sgs]
    if sem_runs:
        slam_names.append("SemGauss-SLAM")
        slam_results.append(load(sem_runs[-1]))
    for ax, metric, title, unit, factor in ((axes[1, 0], "psnr", "语义 SLAM 同序列回放 ↑", "PSNR（dB）", 1),
                                          (axes[1, 1], "l1", "语义 SLAM 深度误差 ↓", "深度 L1（mm）", 1000)):
        values = [factor*row[metric] for row in slam_results]
        bars(ax, slam_names, values, COLORS[:len(slam_names)], title, unit, [f"{v:.2f}" for v in values])
    if game_runs:
        game = load(game_runs[-1])
        rows = [game["before"], game["metrics"]]
        bars(axes[1, 2], ["更新前", "更新后"], [100*r["background_hit_15mm"]/r["background_rays"] for r in rows],
             COLORS[:2], "GaME 跨访问地图更新 ↑", "背景深度命中率（%）",
             [f'{r["background_hit_15mm"]:,}/{r["background_rays"]:,}' for r in rows], (0, 105))
        game_views(game_runs[-1].parent, out)
    else:
        pending(axes[1, 2], "GaME 跨访问地图更新")
    output_figure(figure, out, "03-baseline-diagnostics")


def game_views(run, out):
    figure, axes = plt.subplots(2, 3, figsize=(11.6, 5.15), layout="constrained")
    figure.suptitle("GaME 跨访问地图更新 · 留出帧 0087", fontsize=16, fontweight="bold")
    for i, (phase, folder) in enumerate((("更新前", run / "initial"), ("更新后", run))):
        with Image.open(folder / "0087.png") as image:
            panels = np.array_split(np.asarray(image), 3, axis=1)
        for j, (axis, panel) in enumerate(zip(axes[i], panels, strict=True)):
            axis.imshow(panel)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if i == 0:
                axis.set_title(("重访实拍", "地图渲染", "深度绝对误差（0–100 mm）")[j])
        axes[i, 0].set_ylabel(phase)
    output_figure(figure, out, "06-game-before-after")


def pending(axis, title):
    axis.set_axis_off()
    axis.set_title(title, loc="left", fontweight="bold", fontsize=13)
    axis.text(.05, .55, "暂无可评分结果", transform=axis.transAxes, color="#5b6874", fontsize=12)


def earlier_semantic_assets(projects, out):
    base = projects / "ObjectUpdate/runs/E260/synced"
    methods = (("Gaussian Grouping", "grouping"), ("SAGA", "saga"), ("SAM 2.1＋FlashSplat", "sam2-v2"))
    rows = [(label, load(base / method / "summary.json")) for label, method in methods]
    rows = [(name, row) for name, row in rows if row]
    if not rows:
        return
    figure, axes = plt.subplots(1, 3, figsize=(15.4, 3.65), layout="constrained")
    figure.suptitle("E260 多实例语义资产 · 共同底图及 RGB-D 估计迁移位姿", fontsize=16, fontweight="bold")
    for axis, arm, metric, title, factor, limits in (
        (axes[0], "source", "miou", "原位实例分割 mIoU ↑", 100, (0, 103)),
        (axes[1], "rgbd", "miou", "迁移后实例分割 mIoU ↑", 100, (0, 103)),
        (axes[2], "rgbd", "depth_hit_15mm", "迁移后前景深度命中率 ↑", 100, (0, 103)),
    ):
        values = [factor*row["arms"][arm][metric] for _, row in rows]
        bars(axis, [name for name, _ in rows], values, COLORS[:len(rows)], title, "%", [f"{x:.1f}%" for x in values], limits)
    output_figure(figure, out, "05-earlier-semantic-assets")


def gallery(out):
    figures = (("01-rearrangement-metrics", "固定糖盒位姿的重排评分"),
               ("02-heldout-0087", "同一留出帧的渲染与物体归属"),
               ("04-background-paired-rays", "逐条背景射线的改善和退化"),
               ("03-baseline-diagnostics", "压缩、地图更新及位姿基线"),
               ("06-game-before-after", "GaME 跨访问更新前后"),
               ("05-earlier-semantic-assets", "早期多实例语义资产对照"))
    content = []
    for stem, caption in figures:
        if (out / f"{stem}.png").is_file():
            content.append(f'<figure><img src="{stem}.png" alt="{escape(caption)}" loading="lazy">'
                           f'<figcaption>{escape(caption)} · <a href="{stem}.svg">SVG</a></figcaption></figure>')
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>TUM 重排基线对比</title><style>body{max-width:1400px;margin:2rem auto;padding:0 1rem;'
            'font-family:system-ui,sans-serif;color:#153040}figure{margin:2rem 0}img{width:100%;height:auto}'
            'figcaption{padding:.5rem 0}a{color:#23666a}</style><main><h1>TUM 重排基线对比</h1>'
            '<p>糖盒重排、跨访问地图更新、相机定位及同序列语义 SLAM 使用各自的评价协议。</p>'
            '<p><a href="rearrangement.csv">糖盒重排逐组数据 CSV</a></p>'
            + "\n".join(content) + '</main></html>')
    (out / "index.html").write_text(page, encoding="utf-8")


def main(projects, output, font):
    if font:
        fontManager.addfont(font)
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    plt.rcParams.update({"text.color": "#153040", "axes.labelcolor": "#153040", "svg.fonttype": "path"})
    output.mkdir(parents=True, exist_ok=True)
    records = asset_figure(projects, output)
    diagnostics(projects, output, records)
    earlier_semantic_assets(projects, output)
    gallery(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path)
    main(**vars(parser.parse_args()))
