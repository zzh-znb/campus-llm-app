# -*- coding: utf-8 -*-
"""选做: 推荐多样性与新颖性指标评测。"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(ROOT, "ml")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import data as D  # noqa: E402
import recommend as RC  # noqa: E402
from scripts import eval_recommend as ER  # noqa: E402

SEEDS = [42, 101, 202, 303, 404]
ALGOS = ["popularity", "itemknn", "mf", "socialmf"]
K = 10


def topk_lists(S, R_train, k=K):
    lists = []
    for i in range(S.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0]
        lists.append(cand[:k])
    return lists


def item_sim(R_train):
    num = R_train.T @ R_train
    norm = np.sqrt((R_train ** 2).sum(axis=0))
    return num / (norm[:, None] * norm[None, :] + 1e-9)


def diversity_metrics(lists, R_train, cats, n_cats):
    sim = item_sim(R_train)
    ilds, ents = [], []
    seen = set()
    for lst in lists:
        seen.update(lst)
        if len(lst) >= 2:
            vals = [1.0 - sim[a, b] for x, a in enumerate(lst) for b in lst[x + 1:]]
            ilds.append(float(np.mean(vals)))
        if lst:
            cnt = np.array([sum(1 for j in lst if cats[j] == c) for c in range(n_cats)], dtype=float)
            p = cnt / cnt.sum()
            p = p[p > 0]
            ents.append(float(-(p * np.log(p)).sum() / np.log(n_cats)))
    coverage = len(seen) / float(len(cats))
    return {
        "ild": round(float(np.mean(ilds)), 4),
        "cat_entropy": round(float(np.mean(ents)), 4),
        "coverage": round(coverage, 4),
    }


def novelty_metric(lists, R_train):
    pop = R_train.sum(axis=0).astype(float)
    n_items = len(pop)
    # 平滑后的物品概率, 避免 log(0)
    prob = (pop + 1.0) / (pop.sum() + n_items)
    info = -np.log2(prob)
    vals = [info[j] for lst in lists for j in lst]
    return round(float(np.mean(vals)), 4)


def run(epochs=40, seeds=SEEDS, out_dir=None, verbose=True):
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    data = D.load_all(os.path.join(ROOT, "data"))
    R, W = ER.build_RW(data)
    cat_names = sorted({it["category"] for it in data["items"]})
    cats = [cat_names.index(it["category"]) for it in data["items"]]
    n_cats = len(cat_names)

    per_seed = {s: {} for s in seeds}
    for s in seeds:
        Rtr, Rte = ER.leave_out(R, 0.2, s)
        for name, (model, use_w) in ER.build_models(s, epochs).items():
            model.fit(Rtr, W) if use_w else model.fit(Rtr)
            S = model.score(Rtr)
            lists = topk_lists(S, Rtr)
            m = {"p@10": round(float(RC.precision_at_k(Rtr, Rte, S, K)), 4)}
            m.update(diversity_metrics(lists, Rtr, cats, n_cats))
            m["novelty"] = novelty_metric(lists, Rtr)
            per_seed[s][name] = m
        if verbose:
            print(f"[seed {s}] " + " ".join(
                f"{n}:p={per_seed[s][n]['p@10']},ild={per_seed[s][n]['ild']},"
                f"ent={per_seed[s][n]['cat_entropy']},nov={per_seed[s][n]['novelty']}"
                for n in ALGOS))

    summary = {}
    for name in ALGOS:
        summary[name] = {}
        for key in ("p@10", "ild", "cat_entropy", "coverage", "novelty"):
            vals = np.array([per_seed[s][name][key] for s in seeds], dtype=float)
            summary[name][key] = {
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std(ddof=1)), 4),
                "runs": [round(float(v), 4) for v in vals],
            }

    protocol = {
        "split": "leave_out(R, ratio=0.2, seed)", "seeds": seeds, "k": K,
        "epochs": int(epochs), "n_users": int(R.shape[0]), "n_items": int(R.shape[1]),
        "categories": cat_names,
        "metrics": {
            "ild": "列表内物品两两 1-余弦相似度 的均值, 相似度由 R_train 物品共现计算",
            "cat_entropy": "推荐列表类目分布熵 / log(类目数)",
            "coverage": "所有用户推荐列表覆盖的不同物品数 / 物品总数",
            "novelty": "推荐物品自信息 -log2((pop+1)/(sum(pop)+n_items)) 的均值",
        },
        "models": "同 reports/recommend.md 的 4 个模型与超参",
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "diversity.json"), "w", encoding="utf-8") as f:
        json.dump({"protocol": protocol, "summary": summary, "per_seed": per_seed},
                  f, ensure_ascii=False, indent=2)

    md = ["# 推荐多样性与新颖性指标（选做）", "",
          "- 复现：代码包根目录执行 `py 选做_推荐多样性与新颖性/eval_diversity.py`",
          "- 协议：与 `reports/recommend.md` 一致（按用户 8:2 留出、5 个 seed、K=10、同模型超参）",
          "- 指标定义：",
          "  - ILD：推荐列表内物品两两 `1 - 余弦相似度` 的均值（越大越多样）",
          "  - 类目熵：列表类目分布熵 / log(5)（0~1，越大类目越分散）",
          "  - 覆盖率：所有用户推荐列表覆盖的不同物品数 / 60",
          "  - 新颖性：`-log2((pop+1)/(sum(pop)+60))` 的均值（越大越偏冷门）",
          "", "## 1. 汇总（5 seed，mean ± std）", "",
          "| 算法 | P@10 | ILD | 类目熵 | 覆盖率 | 新颖性 |", "|---|---|---|---|---|---|"]
    for name in ALGOS:
        st = summary[name]
        md.append(f"| {name} | {st['p@10']['mean']:.4f} ± {st['p@10']['std']:.4f} | "
                  f"{st['ild']['mean']:.4f} ± {st['ild']['std']:.4f} | "
                  f"{st['cat_entropy']['mean']:.4f} ± {st['cat_entropy']['std']:.4f} | "
                  f"{st['coverage']['mean']:.4f} ± {st['coverage']['std']:.4f} | "
                  f"{st['novelty']['mean']:.4f} ± {st['novelty']['std']:.4f} |")
    md += ["", "## 2. 逐 seed 明细", "",
           "| seed | 算法 | P@10 | ILD | 类目熵 | 覆盖率 | 新颖性 |",
           "|---|---|---|---|---|---|---|"]
    for s in seeds:
        for name in ALGOS:
            m = per_seed[s][name]
            md.append(f"| {s} | {name} | {m['p@10']:.4f} | {m['ild']:.4f} | "
                      f"{m['cat_entropy']:.4f} | {m['coverage']:.4f} | {m['novelty']:.4f} |")
    with open(os.path.join(out_dir, "diversity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    return {"protocol": protocol, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    run(epochs=a.epochs, out_dir=a.out_dir)
    print("done -> diversity.json / diversity.md")


if __name__ == "__main__":
    main()
