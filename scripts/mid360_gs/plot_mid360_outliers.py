"""Create paired line charts from count_mid360_outliers.py CSV files."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np


def plot(path, aligned):
    d = np.genfromtxt(path, names=True, delimiter=",", dtype=None, encoding="utf8")
    x, valid, isolated = d["frame"], d["valid"], d["isolated"]
    assert (np.diff(x) == 1).all() and np.array_equal(valid + d["zero"] + d["nonfinite"], d["records"])
    assert (d["isolated_2x"] >= isolated).all() and (isolated >= d["isolated_4x"]).all()
    ink, muted = "#142e45", "#475f73"
    fig = plt.figure(figsize=(12, 7.25), dpi=160, facecolor="white")
    fig.text(.081, .938, "MID360    /    " + ("FAST-LIVO2 去畸变点云" if aligned else "原始雷达包")
             + f"    •    {len(x):,} 帧", fontsize=11, color="#076d76", weight="bold")
    fig.text(.08, .877, "每帧有效点数与疑似离群点数", fontsize=22, weight="bold", color=ink)
    fig.text(.955, .89, "浅线为逐帧计数    深线为 21 帧滑动平均", ha="right", fontsize=10, color=muted)
    for j, (y, label, color, tint) in enumerate([
            (valid, "有效三维点", "#076b78", "#88cbd2"),
            (isolated, "疑似离群点", "#b64117", "#f4ae87")]):
        bottom = .565 - .394*j
        ax = fig.add_axes([.083, bottom, .87, .218])
        fig.text(.083, bottom+.24, label + "  (个 / 帧)", color=color, fontsize=12, weight="bold")
        extra = f"     占有效点 {100*y.sum()/valid.sum():.3f}%" if j else ""
        fig.text(.953, bottom+.24, f"平均 {y.mean():,.1f}     范围 {y.min():,}–{y.max():,}"+extra,
                 color=ink, ha="right", fontsize=11)
        ax.plot(x, y, lw=.65, color=tint)
        n = np.ones(21)
        avg = np.convolve(y, n, "same") / np.convolve(np.ones(len(y)), n, "same")
        ax.plot(x, avg, lw=1.75, color=color)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim((5000 if aligned else 7000, 13300) if not j else (0, 87))
        ax.set_yticks(([6000, 8000, 10000, 12000] if aligned else [7500, 9000, 10500, 12000])
                      if not j else [0, 20, 40, 60, 80])
        ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax.set_xticks([x[0], 200, 400, 600, 800, 1000, 1200, x[-1]])
        ax.tick_params(length=0, labelsize=9, pad=7, labelbottom=bool(j), colors=muted)
        ax.grid(color="#e0e9ee", linewidth=.75)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if j:
            peak = y.argmax()
            ax.scatter(x[peak], y[peak], color=color, s=23, zorder=4, edgecolor="white")
            ax.annotate(f"第 {x[peak]} 帧 · {y[peak]} 个", (x[peak],y[peak]), xytext=(-10,-1),
                        textcoords="offset points", ha="right", va="center", color=color, fontsize=10,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))
            ax.set_xlabel("相机帧号" if aligned else "雷达帧号（从 0 开始）", fontsize=10, color=muted, labelpad=6)
    fig.text(.082,.038,"判据    点到最近 8 个邻点的平均距离，超过这些邻点各自平均邻距中位数的 3 倍。"
             + ("统计整帧点云。" if aligned else "零坐标记录已排除。"),fontsize=9.4,color=muted)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--font", default="Microsoft YaHei")
    args = parser.parse_args()
    font_manager.findfont(args.font, fallback_to_default=False)
    mpl.rcParams["font.family"] = args.font
    for kind in ("raw", "aligned"):
        plot(args.directory / f"{kind}.csv", kind == "aligned")
