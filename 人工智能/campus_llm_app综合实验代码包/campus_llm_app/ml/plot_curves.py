
import json
import os
import matplotlib.pyplot as plt
import matplotlib

# 中文字体
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)


def plot_logreg():
    """从 supervised.json 读 logreg 结果，画 l2 为系列、lr 为 x 轴的折线图。"""
    with open(f"{REPORT_DIR}/supervised.json", encoding="utf-8") as f:
        data = json.load(f)

    logreg_rows = [r for r in data["results"] if r["model"] == "logreg"]
    if not logreg_rows:
        print("supervised.json 里没有 logreg 结果，先跑 py ml/train.py --supervised")
        return

    # 按 l2 分组
    l2_values = sorted(set(r["l2"] for r in logreg_rows))
    lr_values = sorted(set(r["lr"] for r in logreg_rows))

    plt.figure(figsize=(8, 5))
    for l2 in l2_values:
        # 对每个 l2，按 lr 排序
        ys = []
        for lr in lr_values:
            match = [r for r in logreg_rows if r["l2"] == l2 and r["lr"] == lr]
            ys.append(match[0]["macro_f1"] if match else None)
        plt.plot(lr_values, ys, marker="o", linewidth=2, label=f"l2={l2}")

    plt.xlabel("学习率 lr")
    plt.ylabel("Macro-F1")
    plt.title("逻辑回归：Macro-F1 随 lr / l2 的变化")
    plt.legend(title="正则强度 l2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out = f"{REPORT_DIR}/fig_logreg.png"
    plt.savefig(out, dpi=150)
    print(f"已生成: {out}")
    plt.close()


def plot_kmeans():
    """从 cluster.json 读 k 搜索结果，画 silhouette vs k 的折线图。"""
    path = f"{REPORT_DIR}/cluster.json"
    if not os.path.exists(path):
        print("cluster.json 不存在，先跑 py ml/train.py --cluster")
        return

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    ks = [g["k"] for g in data["grid"]]
    sils = [g["silhouette"] for g in data["grid"]]

    plt.figure(figsize=(8, 5))
    plt.plot(ks, sils, marker="s", linewidth=2, color="#1f77b4")
    # 标出最优 k
    best_k = data["best_k"]
    best_sil = data["best_silhouette"]
    plt.scatter([best_k], [best_sil], color="red", s=100, zorder=5,
                label=f"最优 k={best_k}\nsilhouette={best_sil}")

    plt.xlabel("簇数 k")
    plt.ylabel("轮廓系数 silhouette")
    plt.title("K-Means：silhouette 随 k 的变化")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(ks)
    plt.tight_layout()
    out = f"{REPORT_DIR}/fig_kmeans.png"
    plt.savefig(out, dpi=150)
    print(f"已生成: {out}")
    plt.close()


if __name__ == "__main__":
    plot_logreg()
    plot_kmeans()
