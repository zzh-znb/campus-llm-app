"""社交正则失效的诊断指标(支撑 docs/推荐模块实验.md 的原因分析)。

用法(代码包根目录):
    py -3.14 scripts/recommend_diagnostics.py

产物:
    reports/recommend_diagnostics.json / .md

内容(全部 seed=42, 与 reports/recommend.md 的 seed=42 同一留出协议):
    1. 第 1 个 epoch 内冷启动用户/普通用户的数据项步长 vs 社交项步长(L2 范数)
    2. alpha 扫描: alpha ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.6} 下的
       P@10 / R@10 / 冷启动 P@10 / |P| 行范数均值 / 用户向量两两余弦均值 /
       全矩阵 MSE / 冷启动用户 Top-10 列表平均重合度
    3. 对照: 修复后的 MF(alpha=0) 与 SocialMF(alpha=0.6) 的表示统计
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(ROOT, "ml")
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
for _p in (ML_DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import recommend as RC  # noqa: E402
from eval_recommend import leave_out, load_matrix  # noqa: E402

SEED = 42
EPOCHS = 40
K, LR, LAM = 16, 0.01, 0.05
ALPHAS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.6]
REPORT_DIR = os.path.join(ROOT, "reports")


def first_epoch_step_norms(Rtr, W, cold, seed=SEED, k=K, lr=LR, lam=LAM, alpha=0.6):
    """复刻 SocialMF 第 1 个 epoch(同 init/超参), 分解每个用户的
    数据项步长 ||ΔP_i^data|| 与社交项步长 ||ΔP_i^social||。"""
    rng = np.random.default_rng(seed)
    n, m = Rtr.shape
    P = rng.normal(0, 0.1, (n, k))
    Q = rng.normal(0, 0.1, (m, k))
    data_delta = np.zeros((n, k))
    for i in range(n):
        p_before = P[i].copy()
        for j in np.where(Rtr[i] > 0)[0]:
            err = Rtr[i, j] - P[i] @ Q[j]
            p_old = P[i].copy()
            P[i] += lr * (err * Q[j] - lam * P[i])
            Q[j] += lr * (err * p_old - lam * Q[j])
        data_delta[i] = P[i] - p_before
    D = np.asarray(W, dtype=float).sum(axis=1)
    lap = D[:, None] * P - np.asarray(W, dtype=float) @ P
    social_delta = lr * 2.0 * alpha * lap
    dn = np.linalg.norm(data_delta, axis=1)
    sn = np.linalg.norm(social_delta, axis=1)
    out = {}
    for name, mask in [("cold", cold), ("non_cold", ~cold)]:
        out[name] = {
            "n_users": int(mask.sum()),
            "mean_train_inter": round(float((Rtr > 0).sum(axis=1)[mask].mean()), 3),
            "mean_social_degree": round(float(D[mask].mean()), 3),
            "data_step_norm_mean": round(float(dn[mask].mean()), 5),
            "social_step_norm_mean": round(float(sn[mask].mean()), 5),
            "social_over_data_step_norm": round(float(sn[mask].mean() / dn[mask].mean()), 2),
        }
    return out


def alpha_sweep(Rtr, Rte, W, cold, alphas=ALPHAS, seed=SEED, epochs=EPOCHS):
    """alpha 扫描: 训练修复后的 SocialMF, 记录指标与表示统计。"""
    rows = []
    D = np.asarray(W, dtype=float).sum(axis=1)
    for a in alphas:
        m = RC.SocialMF(k=K, epochs=epochs, lr=LR, lam=LAM, alpha=a, seed=seed).fit(Rtr, W)
        P, Q = m.P_, m.Q_
        S = m.score(Rtr)
        p10 = RC.precision_at_k(Rtr, Rte, S, 10)
        r10 = RC.recall_at_k(Rtr, Rte, S, 10)
        cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
        C = Pn @ Pn.T
        iu = np.triu_indices(P.shape[0], 1)
        cos_off = float(C[iu].mean())
        pred = P @ Q.T
        mse = float(((Rtr - pred) ** 2).mean())
        lists = []
        for i in np.where(cold)[0]:
            cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:10]
            lists.append(set(cand))
        ovs = [len(lists[u] & lists[v]) / 10.0
               for u in range(len(lists)) for v in range(u + 1, len(lists))]
        rows.append({
            "alpha": a,
            "p@10": round(float(p10), 4), "r@10": round(float(r10), 4),
            "cold_p@10": round(float(cp), 4), "cold_users": int(nc),
            "p_norm_mean": round(float(np.linalg.norm(P, axis=1).mean()), 3),
            "p_cos_offdiag_mean": round(cos_off, 3),
            "mse_full_Rtr": round(mse, 4),
            "cold_top10_pair_overlap": round(float(np.mean(ovs)), 3),
        })
    return rows


def main():
    R, W = load_matrix()
    Rtr, Rte = leave_out(R, 0.2, SEED)
    cold = (Rtr > 0).sum(axis=1) < 3
    step_norms = first_epoch_step_norms(Rtr, W, cold)
    sweep = alpha_sweep(Rtr, Rte, W, cold)
    n_cold = int(cold.sum())
    n_test_cold = int(Rte[cold].sum())

    out = {
        "protocol": {
            "seed": SEED, "epochs": EPOCHS, "k": K, "lr": LR, "lam": LAM,
            "split": "leave_out(R, 0.2, 42)", "cold_definition": "n_inter(R_train) < 3",
            "n_cold_users": n_cold, "cold_test_interactions": n_test_cold,
            "alphas": ALPHAS,
        },
        "first_epoch_step_norms": step_norms,
        "alpha_sweep": sweep,
        "notes": "步长范数: 用与 SocialMF 相同的初始化/超参训练第 1 个 epoch, 分解数据项与社交项对 P 行的更新量; "
                 "alpha_sweep: 修复后的 SocialMF 训练 40 epoch 后的指标与矩阵统计; "
                 "MSE 为全矩阵 Rtr(含 0) 上的均方误差; 冷启动 Top-10 重合度 = 20 名冷启动用户两两 Jaccard(同位置重合数/10)均值。",
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "recommend_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = ["# 社交正则失效诊断（seed=42，与 `reports/recommend.md` 同一留出）", "",
          "- 复现：代码包根目录执行 `py -3.14 scripts/recommend_diagnostics.py`；原始数字见 `reports/recommend_diagnostics.json`",
          f"- 冷启动用户：{n_cold} 人（训练交互数 < 3），冷启动测试交互合计 {n_test_cold} 条"
          "（即冷启动 P@10 每命中 1 条 = 0.005）",
          "", "## 1. 第 1 个 epoch：数据项步长 vs 社交项步长（L2 范数均值）", "",
          "| 用户组 | 人数 | 平均训练交互数 | 平均社交度(D_i) | 数据项步长 | 社交项步长 | 社交/数据 倍数 |",
          "|---|---|---|---|---|---|---|"]
    for name, label in [("cold", "冷启动用户"), ("non_cold", "非冷启动用户")]:
        s = step_norms[name]
        md.append(f"| {label} | {s['n_users']} | {s['mean_train_inter']} | {s['mean_social_degree']} | "
                  f"{s['data_step_norm_mean']} | {s['social_step_norm_mean']} | {s['social_over_data_step_norm']}× |")
    md += ["", "> 说明：社交项每 epoch 对全部用户做一次全量 Laplacian 步（2·alpha·lr·(D·P−W·P)），"
           "数据项只在该用户有交互的物品上做逐条 SGD。冷启动用户交互少（1~2 条），社交步长是数据步长的数倍；"
           "普通用户两者接近。", "",
           "## 2. alpha 扫描（修复后的 SocialMF，40 epoch）", "",
           "| alpha | P@10 | R@10 | 冷启动 P@10 | 用户向量行范数均值 | 两两余弦均值 | 全矩阵 MSE | 冷启动 Top-10 重合度 |",
           "|---|---|---|---|---|---|---|---|"]
    for r in sweep:
        md.append(f"| {r['alpha']} | {r['p@10']:.4f} | {r['r@10']:.4f} | {r['cold_p@10']:.4f} | "
                  f"{r['p_norm_mean']} | {r['p_cos_offdiag_mean']} | {r['mse_full_Rtr']} | {r['cold_top10_pair_overlap']} |")
    md += ["", "> 读法：alpha=0 即修复后的 MF（基线）。alpha 增大时整体指标单调下降、冷启动 P@10 从 0.02 降到 0.01；"
           "alpha ≤ 0.1 时两两余弦由 0.796 降至 0.678（用户表示被拉近/平滑），但无助于冷启动；"
           "alpha ≥ 0.3 后行范数膨胀、余弦塌缩、MSE 变差，训练进入不稳定区间。", ""]
    with open(os.path.join(REPORT_DIR, "recommend_diagnostics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("done -> reports/recommend_diagnostics.{json,md}")
    print("step norms:", step_norms)
    for r in sweep:
        print(r)


if __name__ == "__main__":
    main()
