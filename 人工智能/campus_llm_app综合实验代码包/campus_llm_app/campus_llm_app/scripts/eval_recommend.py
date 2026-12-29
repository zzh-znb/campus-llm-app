"""推荐算法对比与冷启动消融实验(第 9~11 天 · 必做 2)。

用法(代码包根目录):
    py -3.14 scripts/eval_recommend.py
    py -3.14 scripts/eval_recommend.py --epochs 40

产物:
    reports/recommend.json / recommend.md    4 种推荐算法 × 5 seed 的对比
    reports/cold_start.json / cold_start.md  冷启动改进的逐因素消融

固定协议:
    * 按用户 8:2 留出: 每个用户随机留出 20% 交互作为测试集 R_test, 其余为 R_train
    * 种子: seeds = [42, 101, 202, 303, 404], 同一个 seed 同时用于留出与模型初始化
    * 冷启动用户: R_train 交互数 < 3 的用户(与 recommend.cold_start_users 定义一致, 20 人/seed)
    * 超参固定: ItemKNN topk=30; MF/SocialMF/ColdStartSocialMF k=16, epochs=40,
      lr=0.01, lam=0.05; SocialMF alpha=0.6; ColdStartSocialMF min_inter=3, gamma=1.0
    * 每个 seed 先算指标并保留 4 位小数, 再对 5 个 seed 求均值±样本标准差(ddof=1)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(ROOT, "ml")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

import data as D  # noqa: E402
import recommend as RC  # noqa: E402

SEEDS = [42, 101, 202, 303, 404]
REPORT_DIR = os.path.join(ROOT, "reports")
ALGOS = ["popularity", "itemknn", "mf", "socialmf"]
VARIANTS = ["mf", "mf+warm", "mf+blend", "mf+warm+blend"]
CONTROLS = ["socialmf", "itemknn", "popularity"]


def leave_out(R, ratio=0.2, seed=42):
    """按用户留出交互做测试集, 返回 (R_train, R_test) 同形状 0/1 矩阵。"""
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def build_RW(d):
    """由 data.load_all() 的字典构建交互矩阵 R (n_users×n_items) 与社交权重矩阵 W。"""
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    W = np.zeros((len(d["users"]), len(d["users"])), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(d["users"])):
        W[a, b] = W[b, a] = w
    return R, W


def load_matrix(data_dir=None):
    data_dir = data_dir or os.path.join(ROOT, "data")
    return build_RW(D.load_all(data_dir))


def eval_one(S, Rtr, Rte, k=10):
    p = RC.precision_at_k(Rtr, Rte, S, k)
    r = RC.recall_at_k(Rtr, Rte, S, k)
    cp, nc = RC.cold_start_users(Rtr, Rte, S, k)
    return {"p@10": round(float(p), 4), "r@10": round(float(r), 4),
            "cold_p@10": round(float(cp), 4), "cold_users": int(nc)}


def _agg(vals):
    a = np.array(vals, dtype=float)
    return {"mean": round(float(a.mean()), 4),
            "std": round(float(a.std(ddof=1)), 4),
            "runs": [round(float(v), 4) for v in a]}


def build_models(seed, epochs=40):
    """对比实验的 4 个模型; 返回 {name: (model, need_W)}。"""
    return {
        "popularity": (RC.Popularity(), False),
        "itemknn": (RC.ItemKNN(topk=30), False),
        "mf": (RC.MF(k=16, epochs=epochs, lr=0.01, lam=0.05, seed=seed), False),
        "socialmf": (RC.SocialMF(k=16, epochs=epochs, lr=0.01, lam=0.05,
                                 alpha=0.6, seed=seed), True),
    }


def cold_variants(seed, epochs=40):
    """冷启动消融: 以 MF 为底, 逐因素打开 warm(社交邻居热启动) / blend(热度回退混合)。"""
    kw = dict(k=16, epochs=epochs, lr=0.01, lam=0.05, seed=seed, min_inter=3, gamma=1.0)
    return {
        "mf": (RC.ColdStartSocialMF(**kw, warm=False, blend=False), True),
        "mf+warm": (RC.ColdStartSocialMF(**kw, warm=True, blend=False), True),
        "mf+blend": (RC.ColdStartSocialMF(**kw, warm=False, blend=True), True),
        "mf+warm+blend": (RC.ColdStartSocialMF(**kw, warm=True, blend=True), True),
    }


def _fmt(stat):
    return f"{stat['mean']:.4f} ± {stat['std']:.4f}"


def run(epochs=40, seeds=SEEDS, data=None, out_dir=REPORT_DIR, verbose=True):
    """跑完整对比与消融, 写 reports/recommend.* 与 reports/cold_start.*, 返回摘要 dict。"""
    R, W = build_RW(data) if data is not None else load_matrix()
    n_users, n_items = R.shape
    seeds = list(seeds)

    per_seed = {s: {} for s in seeds}
    per_seed_cold = {s: {} for s in seeds}
    for s in seeds:
        Rtr, Rte = leave_out(R, 0.2, s)
        t_seed = time.time()
        for name, (model, use_w) in build_models(s, epochs).items():
            t0 = time.time()
            model.fit(Rtr, W) if use_w else model.fit(Rtr)
            m = eval_one(model.score(Rtr), Rtr, Rte)
            m["sec"] = round(time.time() - t0, 2)
            per_seed[s][name] = m
        for name, (model, use_w) in cold_variants(s, epochs).items():
            t0 = time.time()
            model.fit(Rtr, W) if use_w else model.fit(Rtr)
            m = eval_one(model.score(Rtr), Rtr, Rte)
            m["sec"] = round(time.time() - t0, 2)
            per_seed_cold[s][name] = m
        if verbose:
            print(f"[seed {s}] popularity={per_seed[s]['popularity']['p@10']} "
                  f"itemknn={per_seed[s]['itemknn']['p@10']} "
                  f"mf={per_seed[s]['mf']['p@10']} socialmf={per_seed[s]['socialmf']['p@10']} "
                  f"cold(mf/warm/blend/full)="
                  f"{per_seed_cold[s]['mf']['cold_p@10']}/"
                  f"{per_seed_cold[s]['mf+warm']['cold_p@10']}/"
                  f"{per_seed_cold[s]['mf+blend']['cold_p@10']}/"
                  f"{per_seed_cold[s]['mf+warm+blend']['cold_p@10']} "
                  f"({time.time() - t_seed:.1f}s)")

    cold_counts = sorted({per_seed[s]["popularity"]["cold_users"] for s in seeds})
    protocol = {
        "split": "leave_out(R, ratio=0.2, seed)", "seeds": seeds, "k": 10,
        "cold_definition": "n_inter(R_train) < 3", "cold_users_per_seed": cold_counts,
        "n_users": int(n_users), "n_items": int(n_items),
        "epochs": int(epochs),
        "models": "ItemKNN topk=30; MF/SocialMF/ColdStartSocialMF k=16 lr=0.01 lam=0.05; "
                  "SocialMF alpha=0.6; ColdStartSocialMF min_inter=3 gamma=1.0",
    }

    rec_summary = {}
    for name in ALGOS:
        rec_summary[name] = {
            key: _agg([per_seed[s][name][key] for s in seeds])
            for key in ("p@10", "r@10", "cold_p@10", "sec")
        }
    cold_summary = {}
    for name in VARIANTS:
        cold_summary[name] = {
            key: _agg([per_seed_cold[s][name][key] for s in seeds])
            for key in ("p@10", "r@10", "cold_p@10", "sec")
        }
    for name in CONTROLS:
        cold_summary[name] = {
            key: _agg([per_seed[s][name][key] for s in seeds])
            for key in ("p@10", "r@10", "cold_p@10", "sec")
        }

    os.makedirs(out_dir, exist_ok=True)
    rec_json = {"protocol": protocol, "summary": rec_summary, "per_seed": per_seed}
    cold_json = {"protocol": protocol, "summary": cold_summary,
                 "per_seed": per_seed_cold,
                 "controls_per_seed": {name: {s: per_seed[s][name] for s in seeds}
                                       for name in CONTROLS}}
    with open(os.path.join(out_dir, "recommend.json"), "w", encoding="utf-8") as f:
        json.dump(rec_json, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "cold_start.json"), "w", encoding="utf-8") as f:
        json.dump(cold_json, f, ensure_ascii=False, indent=2)

    cold_txt = str(cold_counts[0]) if len(cold_counts) == 1 else str(cold_counts)
    md = ["# 推荐算法对比（按用户 8:2 留出 · 5 个随机种子）", "",
          "- 复现：代码包根目录执行 `py -3.14 scripts/eval_recommend.py`"
          "（或 `py -3.14 ml/train.py --recommend`）；参数与随机种子见 `reports/recommend.json` 的 `protocol`",
          f"- 划分：`leave_out(R, 0.2, seed)` 每个用户随机留出 20% 交互做测试集；"
          f"R 为 {n_users} 用户 × {n_items} 内容",
          f"- 种子：`seeds = {seeds}`，同一 seed 同时用于留出与模型初始化",
          f"- 冷启动用户：训练集交互数 < 3（每个 seed {cold_txt} 人，"
          "评测函数 `recommend.cold_start_users`）",
          f"- 超参：{protocol['models']}；epochs={epochs}",
          "- 数值：每个 seed 先计算并保留 4 位小数，再对 5 个 seed 求均值 ± 样本标准差(ddof=1)",
          "", "## 1. 汇总（mean ± std）", "",
          "| 算法 | P@10 | R@10 | 冷启动 P@10 | 单次耗时(s) |", "|---|---|---|---|---|"]
    for name in ALGOS:
        st = rec_summary[name]
        md.append(f"| {name} | {_fmt(st['p@10'])} | {_fmt(st['r@10'])} | "
                  f"{_fmt(st['cold_p@10'])} | {st['sec']['mean']:.2f} |")
    md += ["", "## 2. 逐 seed 明细（P@10 / 冷启动 P@10）", "",
           "| seed | popularity | itemknn | mf | socialmf | 冷启动 popularity | 冷启动 itemknn | 冷启动 mf | 冷启动 socialmf |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        row = [f"{per_seed[s][n]['p@10']:.4f}" for n in ALGOS]
        crow = [f"{per_seed[s][n]['cold_p@10']:.4f}" for n in ALGOS]
        md.append(f"| {s} | " + " | ".join(row) + " | " + " | ".join(crow) + " |")
    with open(os.path.join(out_dir, "recommend.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    md = ["# 冷启动改进消融（MF → +社交邻居热启动 / +热度回退混合）", "",
          "- 复现：代码包根目录执行 `py -3.14 scripts/eval_recommend.py`；"
          "原始逐 seed 数字见 `reports/cold_start.json`",
          "- 改进模型：`ml/recommend.py: ColdStartSocialMF`（`min_inter=3`，`gamma=1.0`）",
          "  - `warm`：fit 后对冷启动用户（训练交互数 < 3）用社交邻居隐向量加权平均热启动 "
          "`P_i <- Σ_j W_ij P_j / Σ_j W_ij`",
          "  - `blend`：score 时按交互数混合 CF 分与训练集热度分 "
          "`beta_i = clip((3 - n_i)/3, 0, 1)`，`S_i = (1-beta_i)·minmax(CF_i) + beta_i·minmax(pop)`",
          "- 评测口径与 `reports/recommend.md` 完全一致（同一留出矩阵与 seed）",
          "", "## 1. 消融汇总（5 seed，mean ± std）", "",
          "| 变体 | 整体 P@10 | R@10 | 冷启动 P@10 | 冷启动相对 mf |", "|---|---|---|---|---|"]
    mf_mean = cold_summary["mf"]["cold_p@10"]["mean"]
    for name in VARIANTS:
        st = cold_summary[name]
        ratio = st["cold_p@10"]["mean"] / mf_mean if mf_mean else float("nan")
        md.append(f"| {name} | {_fmt(st['p@10'])} | {_fmt(st['r@10'])} | "
                  f"{_fmt(st['cold_p@10'])} | {ratio:.2f}× |")
    for name in CONTROLS:
        st = cold_summary[name]
        ratio = st["cold_p@10"]["mean"] / mf_mean if mf_mean else float("nan")
        md.append(f"| 对照：{name} | {_fmt(st['p@10'])} | {_fmt(st['r@10'])} | "
                  f"{_fmt(st['cold_p@10'])} | {ratio:.2f}× |")
    md += ["", "## 2. 逐 seed 冷启动 P@10 明细", "",
           "| seed | mf | mf+warm | mf+blend | mf+warm+blend | socialmf | itemknn | popularity |",
           "|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        row = [f"{per_seed_cold[s][n]['cold_p@10']:.4f}" for n in VARIANTS]
        row += [f"{per_seed[s][n]['cold_p@10']:.4f}" for n in CONTROLS]
        md.append(f"| {s} | " + " | ".join(row) + " |")
    with open(os.path.join(out_dir, "cold_start.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    return {"protocol": protocol, "recommend": rec_summary, "cold_start": cold_summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out-dir", default=REPORT_DIR)
    a = ap.parse_args()
    run(epochs=a.epochs, out_dir=a.out_dir)
    print("done ->", os.path.join(a.out_dir, "recommend.{json,md}"), "& cold_start.{json,md}")


if __name__ == "__main__":
    main()
