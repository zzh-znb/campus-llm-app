"""根据 reports/*.json 绘制超参数-指标曲线。

用法(代码包根目录, 先跑过 `py ml/train.py --supervised --cluster`):
    py ml/plot_curves.py
输出:
    reports/fig_logreg.png  逻辑回归 Macro-F1 随 lr/l2 变化(clean / raw 两个协议)
    reports/fig_kmeans.png  K-Means silhouette 随 k 变化
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

REPORT_DIR = "reports"


def _plot_lr_panel(ax, rows, title):
    lrs = sorted(set(r["lr"] for r in rows))
    l2s = sorted(set(r["l2"] for r in rows))
    for l2 in l2s:
        ys = [next((r["macro_f1"] for r in rows if r["lr"] == lr and r["l2"] == l2), None)
              for lr in lrs]
        ax.plot(lrs, ys, marker="o", linewidth=1.6, label=f"l2={l2}")
    ax.set_xscale("log")
    ax.set_xlabel("学习率 lr (log)")
    ax.set_ylabel("Macro-F1 (225 条测试集)")
    ax.set_title(title)
    ax.legend(title="l2", fontsize=8, title_fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(lrs)
    ax.set_xticklabels([str(v) for v in lrs])


def plot_logreg():
    path = f"{REPORT_DIR}/supervised.json"
    if not os.path.exists(path):
        print("supervised.json 不存在, 先跑 py ml/train.py --supervised")
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    protocols = data["protocols"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, key, title in [(axes[0], "clean", "clean: 消歧标签(主协议)"),
                           (axes[1], "raw", "raw: 原始标签(含噪对照)")]:
        rows = [r for r in protocols[key]["results"] if r["model"] == "logreg"]
        _plot_lr_panel(ax, rows, title)
    fig.suptitle("逻辑回归网格搜索: Macro-F1 随 lr / l2 的变化(分组划分, seed=7)")
    fig.tight_layout()
    out = f"{REPORT_DIR}/fig_logreg.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"已生成: {out}")


def plot_kmeans():
    path = f"{REPORT_DIR}/cluster.json"
    if not os.path.exists(path):
        print("cluster.json 不存在, 先跑 py ml/train.py --cluster")
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    ks = [g["k"] for g in data["grid"]]
    sils = [g["silhouette"] for g in data["grid"]]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ks, sils, marker="s", linewidth=2, color="#1f77b4")
    best_k, best_sil = data["best_k"], data["best_silhouette"]
    ax.scatter([best_k], [best_sil], color="red", s=90, zorder=5,
               label=f"最优 k={best_k}\nsilhouette={best_sil}")
    ax.set_xlabel("簇数 k")
    ax.set_ylabel("轮廓系数 silhouette")
    ax.set_title("K-Means: silhouette 随 k 的变化(R 行 L2 归一化, seed=42)")
    ax.set_xticks(ks)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = f"{REPORT_DIR}/fig_kmeans.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"已生成: {out}")


if __name__ == "__main__":
    plot_logreg()
    plot_kmeans()
