"""数据画像与标注一致性审计(第 3~5 天交付脚本, 可复现)。

用法:
  python scripts/data_audit.py            # 默认读取 data/, 写入 reports/
  python scripts/data_audit.py --data data --out reports

产物:
  reports/data_profile.json / data_profile.md           数据说明书对应的统计证据
  reports/annotation_consistency.json / .md             标注一致性分析

只做只读统计, 不改动 data/ 下任何文件。
需要 numpy(仅用于复现 train_test_split 的 seed=7 划分, 计算文本泄漏率)。
"""
import argparse
import collections
import csv
import datetime
import json
import os
import re
import statistics

import numpy as np

LABELS = ["normal", "ad", "abuse", "privacy"]

# 内容意图关键词规则(仅用于给合成语料构造"内容意图"参照,
# 规律来自 scripts/gen_data.py 的 4 类模板; 真实场景请改用双标注样本)
INTENT_RULES = [
    ("ad", re.compile(r"加微信|代写|刷单|返利|私聊|答案|包过|低价出售")),
    ("abuse", re.compile(r"脑子有问题|笑死|滚出去|配问|没上过学")),
    ("privacy", re.compile(r"手机号|身份证|住址|钥匙|宿舍\s*3")),
]


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def infer_intent(text):
    """按模板关键词推断文本的"内容意图"标签。"""
    for label, pat in INTENT_RULES:
        if pat.search(text):
            return label
    return "normal"


def quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    pos = (len(sorted_vals) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_vals) - 1)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo), 2)


def num_stats(vals):
    vals = sorted(vals)
    return {
        "min": vals[0], "max": vals[-1],
        "mean": round(statistics.mean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "p10": quantile(vals, 0.10), "p25": quantile(vals, 0.25),
        "p75": quantile(vals, 0.75), "p90": quantile(vals, 0.90),
    }


def dist(vals):
    c = collections.Counter(vals)
    return {str(k): int(c[k]) for k in sorted(c, key=lambda x: str(x))}


# ---------------------------------------------------------------- 数据画像
def profile_tables(d):
    U, I, S, R, T, C = (d[k] for k in ("users", "items", "social", "interactions", "texts", "context"))
    out = {}

    # ---- users
    ages = [int(u["age"]) for u in U]
    signup = [int(u["signup_day"]) for u in U]
    out["users"] = {
        "rows": len(U), "columns": list(U[0].keys()),
        "unique_user_id": len({u["user_id"] for u in U}),
        "age": num_stats(ages), "signup_day": num_stats(signup),
        "dept": dist(u["dept"] for u in U),
        "device": dist(u["device"] for u in U),
        "group_id": dist(u["group_id"] for u in U),
    }

    # ---- items
    owners = collections.Counter(it["owner_id"] for it in I)
    out["items"] = {
        "rows": len(I), "columns": list(I[0].keys()),
        "unique_item_id": len({it["item_id"] for it in I}),
        "category": dist(it["category"] for it in I),
        "owners_unique": len(owners), "max_items_per_owner": max(owners.values()),
        "created_ts": num_stats([int(it["created_ts"]) for it in I]),
        "title_examples": [it["title"] for it in I[:3]],
    }

    # ---- social
    g = {u["user_id"]: u["group_id"] for u in U}
    deg = collections.Counter()
    for e in S:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
    deg_all = [deg.get(u["user_id"], 0) for u in U]
    pairs = {tuple(sorted((e["src"], e["dst"]))) for e in S}
    within = sum(1 for e in S if g[e["src"]] == g[e["dst"]])
    out["social"] = {
        "rows": len(S), "columns": list(S[0].keys()),
        "unique_undirected_pairs": len(pairs), "self_loops": sum(1 for e in S if e["src"] == e["dst"]),
        "within_group_edges": within, "within_group_ratio": round(within / len(S), 4),
        "degree": {**num_stats(deg_all), "isolated_users": sum(1 for x in deg_all if x == 0)},
        "weight": num_stats([float(e["weight"]) for e in S]),
    }

    # ---- interactions
    nu = collections.Counter(r["user_id"] for r in R)
    ni = collections.Counter(r["item_id"] for r in R)
    per_user = [nu.get(u["user_id"], 0) for u in U]
    per_item = [ni.get(it["item_id"], 0) for it in I]
    noise = sum(int(r["is_noise"]) for r in R)
    cats = {it["item_id"]: it["category"] for it in I}
    pref = {0: {"课程资料", "讲座信息"}, 1: {"社团活动", "讲座信息"},
            2: {"二手交易", "失物招领"}, 3: {"失物招领", "二手交易"}}
    pref_hit = sum(1 for r in R if cats[r["item_id"]] in pref[int(
        next(u["group_id"] for u in U if u["user_id"] == r["user_id"]))])
    hours = collections.Counter(int(r["hour"]) for r in R)
    ts = [r["ts"] for r in R]
    t0 = datetime.datetime.strptime(min(ts), "%Y-%m-%d %H:%M:%S")
    t1 = datetime.datetime.strptime(max(ts), "%Y-%m-%d %H:%M:%S")
    out["interactions"] = {
        "rows": len(R), "columns": list(R[0].keys()),
        "users_covered": len(nu), "items_covered": len(ni),
        "pair_unique": len({(r["user_id"], r["item_id"]) for r in R}) == len(R),
        "per_user": {**num_stats(per_user), "users_lt3": sum(1 for x in per_user if x < 3),
                     "users_zero": sum(1 for x in per_user if x == 0),
                     "zero_users": sorted(u["user_id"] for u in U if nu.get(u["user_id"], 0) == 0)},
        "per_item": num_stats(per_item),
        "action": dist(r["action"] for r in R),
        "is_noise": {"count": noise, "rate": round(noise / len(R), 4)},
        "noise_by_action": {a: round(sum(int(r["is_noise"]) for r in R if r["action"] == a)
                                     / max(1, sum(1 for r in R if r["action"] == a)), 4)
                            for a in ("click", "collect")},
        "dwell_sec": num_stats([int(r["dwell_sec"]) for r in R]),
        "dwell_mean_noise": round(statistics.mean(int(r["dwell_sec"]) for r in R if r["is_noise"] == "1"), 2),
        "dwell_mean_clean": round(statistics.mean(int(r["dwell_sec"]) for r in R if r["is_noise"] == "0"), 2),
        "hour_min_count": min(hours.values()), "hour_max_count": max(hours.values()),
        "ts_min": min(ts), "ts_max": max(ts), "ts_span_days": round((t1 - t0).total_seconds() / 86400, 1),
        "ts_year_counts": dist(r["ts"][:4] for r in R),
        "device_match_users": sum(1 for r in R if r["device"] == next(
            u["device"] for u in U if u["user_id"] == r["user_id"])),
        "pref_category_share": round(pref_hit / len(R), 4),
    }

    # ---- context
    aligned = all((c["user_id"], c["item_id"], c["hour"], c["device"]) ==
                  (r["user_id"], r["item_id"], r["hour"], r["device"]) for c, r in zip(C, R)) and len(C) == len(R)
    flag_rows = sum(int(c["is_weekend"]) for c in C)
    actual_wk = sum(1 for r in R if datetime.datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S").weekday() >= 5)
    agree_wk = sum(1 for c, r in zip(C, R) if bool(int(c["is_weekend"])) ==
                   (datetime.datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S").weekday() >= 5))
    flag_eq_evening = all(bool(int(c["is_weekend"])) == (int(c["hour"]) >= 18) for c in C)
    out["context"] = {
        "rows": len(C), "columns": list(C[0].keys()),
        "aligned_with_interactions": aligned,
        "is_weekend_ones": flag_rows, "is_weekend_ratio": round(flag_rows / len(C), 4),
        "is_weekend_equals_hour_ge_18": flag_eq_evening,
        "actual_weekend_rows": actual_wk,
        "agreement_with_actual_weekend": agree_wk,
        "agreement_rate": round(agree_wk / len(C), 4),
    }

    # ---- texts
    by_text = collections.defaultdict(list)
    for t in T:
        by_text[t["text"]].append(t)
    conflict = {k: v for k, v in by_text.items() if len({r["label"] for r in v}) > 1}
    dup_rows = sum(len(v) for v in by_text.values() if len(v) > 1)
    src_cnt = collections.Counter(t["label_source"] for t in T)
    out["texts"] = {
        "rows": len(T), "columns": list(T[0].keys()),
        "unique_text_id": len({t["text_id"] for t in T}),
        "label": dist(t["label"] for t in T),
        "label_source": {"groupA": src_cnt.get("groupA", 0), "groupB": src_cnt.get("groupB", 0),
                         "groupB_ratio": round(src_cnt.get("groupB", 0) / len(T), 4)},
        "unique_texts": len(by_text),
        "duplicate_rows": dup_rows,
        "rows_per_text": num_stats([len(v) for v in by_text.values()]),
        "conflicting_texts": len(conflict),
        "rows_in_conflicting_texts": sum(len(v) for v in conflict.values()),
        "text_len": num_stats([len(t["text"]) for t in T]),
    }
    return out


# ---------------------------------------------------------------- 标注一致性
def analyze_consistency(d):
    T = d["texts"]
    n = len(T)
    intent = [infer_intent(t["text"]) for t in T]
    stored = [t["label"] for t in T]
    agree = sum(1 for a, b in zip(stored, intent) if a == b)
    po = agree / n
    pe = sum((stored.count(c) / n) * (intent.count(c) / n) for c in LABELS)
    kappa = (po - pe) / (1 - pe)

    by_source = {}
    for src in ("groupA", "groupB"):
        rows = [t for t in T if t["label_source"] == src]
        ok = sum(1 for t in rows if t["label"] == infer_intent(t["text"]))
        by_source[src] = {"n": len(rows), "agree_with_intent": ok,
                          "agreement_rate": round(ok / len(rows), 4) if rows else None}

    confusion = {a: {b: sum(1 for x, y in zip(stored, intent) if x == a and y == b) for b in LABELS}
                 for a in LABELS}
    groupB_confusion = {a: {b: 0 for b in LABELS} for a in LABELS}
    for t in T:
        if t["label_source"] == "groupB":
            groupB_confusion[t["label"]][infer_intent(t["text"])] += 1

    by_text = collections.defaultdict(list)
    for t in T:
        by_text[t["text"]].append(t)
    conflict = {k: v for k, v in by_text.items() if len({r["label"] for r in v}) > 1}
    rows_conflict = sum(len(v) for v in conflict.values())
    after_drop = collections.defaultdict(set)
    for t in T:
        if t["label_source"] == "groupA":
            after_drop[t["text"]].add(t["label"])
    conflict_after = sum(1 for v in after_drop.values() if len(v) > 1)
    gb = [t for t in T if t["label_source"] == "groupB"]
    gb_in_conflict = sum(1 for t in gb if t["text"] in conflict)

    # 多数投票消歧
    maj = {}
    for txt, rows in by_text.items():
        c = collections.Counter(r["label"] for r in rows)
        maj[txt] = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    changed = sum(1 for t in T if t["label"] != maj[t["text"]])
    row_acc = sum(1 for t in T if maj[t["text"]] == infer_intent(t["text"])) / n
    txt_acc = sum(1 for txt in by_text if maj[txt] == infer_intent(txt)) / len(by_text)

    # 基线随机划分(seed=7, test_ratio=0.25)下的文本泄漏
    idx = np.random.default_rng(7).permutation(n)
    cut = int(n * 0.75)
    tr, te = set(idx[:cut].tolist()), set(idx[cut:].tolist())
    tr_texts = {T[i]["text"] for i in tr}
    te_texts = {T[i]["text"] for i in te}
    leak_rows = sum(1 for i in te if T[i]["text"] in tr_texts)

    # 分组划分(按唯一文本, seed=7)同样本量下泄漏必然为 0
    return {
        "n_texts": n, "n_unique_texts": len(by_text),
        "label_distribution": dist(stored),
        "intent_distribution": dist(intent),
        "label_source": dist(t["label_source"] for t in T),
        "agreement": {
            "agree": agree, "accuracy": round(po, 4), "expected_agree_pe": round(pe, 4),
            "cohen_kappa": round(kappa, 4),
        },
        "by_source": by_source,
        "confusion_stored_vs_intent": confusion,
        "groupB_confusion": groupB_confusion,
        "conflict_by_text": {
            "conflicting_texts": len(conflict),
            "conflicting_text_ratio": round(len(conflict) / len(by_text), 4),
            "rows_in_conflicting_texts": rows_conflict,
            "rows_in_conflicting_text_ratio": round(rows_conflict / n, 4),
            "groupB_rows_in_conflict": gb_in_conflict,
            "conflict_texts_after_dropping_groupB": conflict_after,
            "conflict_texts_total_after_dropping_groupB": conflict_after,
        },
        "majority_vote": {
            "rows_changed": changed,
            "row_accuracy_vs_intent": round(row_acc, 4),
            "text_accuracy_vs_intent": round(txt_acc, 4),
        },
        "leakage_random_split_seed7": {
            "train_rows": len(tr), "test_rows": len(te),
            "test_rows_with_text_in_train": leak_rows,
            "test_rows_leak_ratio": round(leak_rows / len(te), 4),
            "train_unique_texts": len(tr_texts), "test_unique_texts": len(te_texts),
            "overlap_unique_texts": len(tr_texts & te_texts),
        },
    }


# ---------------------------------------------------------------- 问题清单
def build_issues(prof, cons):
    c = prof["context"]
    t = prof["texts"]
    r = prof["interactions"]
    lk = cons["leakage_random_split_seed7"]
    return [
        {"id": "DQ-01", "severity": "高", "table": "context.csv",
         "field": "is_weekend",
         "desc": "字段名是 is_weekend, 实际恒等于 hour>=18(晚间标记), 与真实周末仅 60.1% 一致",
         "evidence": f"is_weekend=1 共 {c['is_weekend_ones']} 条, 真实周末 {c['actual_weekend_rows']} 条, "
                     f"一致 {c['agreement_with_actual_weekend']}/{c['rows']} ({c['agreement_rate']*100:.1f}%); "
                     f"与 hour>=18 完全等价={c['is_weekend_equals_hour_ge_18']}",
         "suggestion": "重命名为 is_evening, 或由 interactions.ts 重新计算真实周末; 报告与特征中不得当作周末特征使用"},
        {"id": "DQ-02", "severity": "高", "table": "texts.csv",
         "field": "text",
         "desc": "模板化文本高度重复, 900 条只有 121 条唯一文本; 行级随机划分导致训练/测试几乎全重叠",
         "evidence": f"唯一文本 {t['unique_texts']}/{t['rows']}, 单条文本最多重复 {int(t['rows_per_text']['max'])} 次; "
                     f"seed=7 的 75%/25% 随机划分中测试集 {lk['test_rows_with_text_in_train']}/{lk['test_rows']} "
                     f"({lk['test_rows_leak_ratio']*100:.1f}%) 的文本在训练集见过",
         "suggestion": "使用按唯一文本分组划分(见 ml/data.py group_train_test_split), 并单独汇报去重后的指标"},
        {"id": "DQ-03", "severity": "高", "table": "texts.csv",
         "field": "label / label_source",
         "desc": "8.44% 的 groupB 标注与文本内容意图完全不符(0% 一致), 并造成同一文本多标签冲突",
         "evidence": f"groupB {cons['label_source'].get('groupB', 0)}/{cons['n_texts']} 条 "
                     f"({cons['label_source'].get('groupB',0)/cons['n_texts']*100:.2f}%), "
                     f"与内容意图一致 {cons['by_source']['groupB']['agree_with_intent']}/{cons['by_source']['groupB']['n']}; "
                     f"冲突文本 {cons['conflict_by_text']['conflicting_texts']}/{cons['n_unique_texts']}, "
                     f"涉及 {cons['conflict_by_text']['rows_in_conflicting_texts']} 行, 全部冲突可由剔除 groupB 消除",
         "suggestion": "主实验采用多数投票/剔除 groupB 清洗后的标签, 并保留噪声实验作为鲁棒性对照"},
        {"id": "DQ-04", "severity": "中", "table": "interactions.csv",
         "field": "ts",
         "desc": "交互时间跨度为约 840 天(839.96 天, 2026-03-01 至 2028-06-17 23:00), 与 items.created_ts(559~19542, 单位未声明)不对齐",
         "evidence": f"ts_min={r['ts_min']}, ts_max={r['ts_max']}, span={r['ts_span_days']} 天; "
                     f"gen_data.py 中 timedelta(hours=randint(0, 60*24*14)) 实际为 20160 小时≈840 天",
         "suggestion": "在数据说明书中如实标注时间语义; 若需按天/周分析, 以 interactions.ts 为准并重新构造时间特征"},
        {"id": "DQ-05", "severity": "中", "table": "interactions.csv",
         "field": "is_noise",
         "desc": "5% 误点噪声由生成脚本随机打标, 在点击行为、停留时长上无可区分的信号; 基线 build_matrix 未剔除噪声",
         "evidence": f"噪声 {r['is_noise']['count']}/{r['rows']} ({r['is_noise']['rate']*100:.2f}%); "
                     f"click {r['noise_by_action']['click']*100:.1f}% vs collect {r['noise_by_action']['collect']*100:.1f}%; "
                     f"dwell 均值 噪声 {r['dwell_mean_noise']}s vs 正常 {r['dwell_mean_clean']}s",
         "suggestion": "训练/评测时对比 is_noise=0 清洗版与原始版; 论文中如实说明噪声标签为合成真值"},
        {"id": "DQ-06", "severity": "中", "table": "users.csv / interactions.csv",
         "field": "group_id",
         "desc": "group_id 是生成器按用户序号 i%4 分配的隐变量(不是院系等真实属性), 决定 80% 交互的类目偏好, 与 dept 独立",
         "evidence": f"group_id 四组各 80 人; 交互落在偏好类目的占比 {r['pref_category_share']*100:.1f}%",
         "suggestion": "严禁把 group_id 作为推荐/分类特征(会直通生成规则造成泄漏); 仅可用于分析或构造冷启动分组"},
        {"id": "DQ-07", "severity": "中", "table": "users.csv / interactions.csv",
         "field": "user_id",
         "desc": "存在 1 个零交互用户与 10 个不足 3 次交互的冷启动用户",
         "evidence": f"零交互用户 {r['per_user']['zero_users']}; <3 次用户 {r['per_user']['users_lt3']} 人 ({r['per_user']['users_lt3']}/320)",
         "suggestion": "推荐评测保留冷启动子集单独汇报; 特征侧使用 popularity/社交/注册属性兜底"},
        {"id": "DQ-08", "severity": "低", "table": "items.csv",
         "field": "title / category / created_ts / owner_id",
         "desc": "title 为占位符「内容N」无语义; category 按 i%5 轮转(每类 12 条); 60 条内容仅来自 53 个 owner",
         "evidence": f"category 分布 {prof['items']['category']}; owners_unique={prof['items']['owners_unique']}; "
                     f"max_items_per_owner={prof['items']['max_items_per_owner']}; "
                     f"title 示例 {prof['items']['title_examples']}",
         "suggestion": "推荐理由不能依赖 title 文本语义, 应基于类目/行为/社交; 不使用 owner_id 直接作特征避免偏置"},
        {"id": "DQ-09", "severity": "低", "table": "texts.csv",
         "field": "text (PII)",
         "desc": "隐私类文本含仿真的手机号/身份证/住址/钥匙等 PII 占位内容(如 138xxxx1234)",
         "evidence": "如「我把同学手机号放这了…138xxxx1234」, 均为脚本模板合成, 非真实个人信息",
         "suggestion": "说明数据全部合成、不含真实 PII; 演示截图注意脱敏"},
    ]


def md_profile(prof, issues):
    L = ["# 数据画像报告（第 3~5 天 · 数据与特征工程）", "",
         "> 由 `scripts/data_audit.py` 自动生成；数据来源 `data/`（seed=20260101）。", ""]
    L += ["## 1. 各表规模与关键统计", "",
          "| 表 | 行数 | 列 | 关键统计 |", "|---|---|---|---|"]
    t = prof
    L.append(f"| users | {t['users']['rows']} | {', '.join(t['users']['columns'])} | "
             f"age {t['users']['age']['min']}~{t['users']['age']['max']}; dept {t['users']['dept']}; "
             f"device {t['users']['device']}; group_id {t['users']['group_id']} |")
    L.append(f"| items | {t['items']['rows']} | {', '.join(t['items']['columns'])} | "
             f"category {t['items']['category']}; owner 去重 {t['items']['owners_unique']} |")
    L.append(f"| social | {t['social']['rows']} | {', '.join(t['social']['columns'])} | "
             f"度 {t['social']['degree']['min']}~{t['social']['degree']['max']} 均值 {t['social']['degree']['mean']}; "
             f"组内边 {t['social']['within_group_edges']} ({t['social']['within_group_ratio']*100:.1f}%); "
             f"权重均值 {t['social']['weight']['mean']} |")
    r = t["interactions"]
    L.append(f"| interactions | {r['rows']} | {', '.join(r['columns'])} | "
             f"用户覆盖 {r['users_covered']}/{t['users']['rows']}, 内容覆盖 {r['items_covered']}/{t['items']['rows']}; "
             f"人均 {r['per_user']['mean']} 中位 {r['per_user']['median']} 最大 {r['per_user']['max']}; "
             f"action {r['action']}; 噪声 {r['is_noise']['count']} ({r['is_noise']['rate']*100:.2f}%) |")
    c = t["context"]
    L.append(f"| context | {c['rows']} | {', '.join(c['columns'])} | "
             f"与 interactions 行对齐={c['aligned_with_interactions']}; is_weekend=1 {c['is_weekend_ones']} 条, "
             f"但疑为晚间标记(见 DQ-01) |")
    x = t["texts"]
    L.append(f"| texts | {x['rows']} | {', '.join(x['columns'])} | "
             f"label {x['label']}; 唯一文本仅 {x['unique_texts']} 条; groupB {x['label_source']['groupB']} 条"
             f"({x['label_source']['groupB_ratio']*100:.2f}%) |")
    L += ["", "## 2. 数据质量问题清单（自动核对）", "",
          "| 编号 | 级别 | 表 / 字段 | 问题 | 证据 | 处理建议 |", "|---|---|---|---|---|---|"]
    for it in issues:
        L.append(f"| {it['id']} | {it['severity']} | {it['table']} / {it['field']} | {it['desc']} | "
                 f"{it['evidence']} | {it['suggestion']} |")
    L += ["", "## 3. 复现", "",
          "```bash", "python scripts/data_audit.py", "```", ""]
    return "\n".join(L)


def md_consistency(cons):
    a = cons["agreement"]
    lk = cons["leakage_random_split_seed7"]
    cf = cons["conflict_by_text"]
    mv = cons["majority_vote"]
    L = ["# 标注一致性分析报告（第 3~5 天）", "",
         "> 由 `scripts/data_audit.py` 生成。数据：`data/texts.csv`（900 条，4 类）。", "",
         "## 1. 标签与标注来源", "",
         f"- 标签分布：{cons['label_distribution']}",
         f"- 标注来源：{cons['label_source']}（groupB 占 **{cons['label_source'].get('groupB',0)/cons['n_texts']*100:.2f}%**，任务书称约 8%）", "",
         "## 2. 一致性度量（存储标签 vs 文本内容意图）", "",
         "> 内容意图由 `infer_intent()` 按 `scripts/gen_data.py` 的 4 类模板关键词推断，"
         "仅作为合成数据的参照真值，不等价于真实场景的人工标注一致性评估。", "",
         f"- 总体一致率（observed agreement）：**{a['accuracy']*100:.2f}%**（{a['agree']}/{cons['n_texts']}）",
         f"- 随机一致期望 p_e：{a['expected_agree_pe']:.4f}",
         f"- **Cohen's κ = {a['cohen_kappa']:.4f}**", "",
         "### 分标注组", "",
         "| 标注组 | 条数 | 与内容意图一致 | 一致率 |", "|---|---|---|---|"]
    for src in ("groupA", "groupB"):
        v = cons["by_source"][src]
        L.append(f"| {src} | {v['n']} | {v['agree_with_intent']} | {v['agreement_rate']*100:.2f}% |")
    L += ["", "### 混淆矩阵（行=存储 label，列=内容意图）", "",
          "| 存储 \\ 意图 | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for lab in LABELS:
        L.append(f"| {lab} | " + " | ".join(str(cons["confusion_stored_vs_intent"][lab][c2]) for c2 in LABELS) + " |")
    L += ["", "## 3. 重复文本与标签冲突", "",
          f"- 900 条仅有 **{cons['n_unique_texts']} 条唯一文本**（平均每条重复 {900/cons['n_unique_texts']:.1f} 次）",
          f"- 同一文本出现多个不同标签：**{cf['conflicting_texts']}/{cons['n_unique_texts']} 条唯一文本**（{cf['conflicting_text_ratio']*100:.1f}%），"
          f"涉及 **{cf['rows_in_conflicting_texts']} 行**（{cf['rows_in_conflicting_text_ratio']*100:.1f}%）",
          f"- groupB 的 {cons['label_source'].get('groupB',0)} 行中有 **{cf['groupB_rows_in_conflict']}** 行落在冲突文本上",
          f"- 剔除 groupB 后冲突文本数：**{cf['conflict_texts_total_after_dropping_groupB']}**（冲突完全消失）", "",
          "### 消歧方案：按文本多数投票", "",
          f"- 需翻转标签的行数：**{mv['rows_changed']}**（恰好等于 groupB 行数 {cons['label_source'].get('groupB',0)}）",
          f"- 消歧后行级与内容意图一致率：**{mv['row_accuracy_vs_intent']*100:.2f}%**",
          f"- 消歧后文本级与内容意图一致率：{mv['text_accuracy_vs_intent']*100:.2f}%（少数文本存在并列/少数派）", "",
          "## 4. 对建模的影响：行级随机划分的文本泄漏", "",
          f"基线 `train_test_split(seed=7, test_ratio=0.25)` 的结果：", "",
          f"- 训练集 {lk['train_rows']} 行 / 测试集 {lk['test_rows']} 行",
          f"- 测试集中 **{lk['test_rows_with_text_in_train']}/{lk['test_rows']} 行（{lk['test_rows_leak_ratio']*100:.1f}%）** 的文本在训练集中出现过",
          f"- 训练集覆盖唯一文本 {lk['train_unique_texts']}/{cons['n_unique_texts']}，测试集唯一文本 {lk['test_unique_texts']} 条，其中 {lk['overlap_unique_texts']} 条与训练集重叠", "",
          "**结论**：基线有监督指标主要反映“记住模板文本”，而非泛化能力；必须补充按文本分组的划分结果。", "",
          "## 5. 建议处理方案", "",
          "| 方案 | 做法 | 优点 | 风险 |", "|---|---|---|---|",
          "| A（主实验） | 按文本多数投票消歧 + `group_train_test_split` 分组划分 | 去噪、无泄漏、可解释 | 需在报告中同时给出未清洗对照 |",
          "| B（鲁棒性对照） | 保留原标签，仅按文本分组划分 | 保留 8% 噪声真实分布 | 指标略低，用于说明噪声影响 |",
          "| C（不推荐） | 原行级随机划分 | 与基线数字对齐 | 泄漏 100%，分数虚高 |", "",
          "## 6. 复现", "",
          "```bash", "python scripts/data_audit.py", "```", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    d = {k: read_csv(os.path.join(a.data, f"{k}.csv")) for k in
         ("users", "items", "social", "interactions", "texts", "context")}
    prof = profile_tables(d)
    cons = analyze_consistency(d)
    issues = build_issues(prof, cons)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "data_profile.json"), "w", encoding="utf-8") as f:
        json.dump({"tables": prof, "issues": issues}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(a.out, "data_profile.md"), "w", encoding="utf-8") as f:
        f.write(md_profile(prof, issues))
    with open(os.path.join(a.out, "annotation_consistency.json"), "w", encoding="utf-8") as f:
        json.dump(cons, f, ensure_ascii=False, indent=2)
    with open(os.path.join(a.out, "annotation_consistency.md"), "w", encoding="utf-8") as f:
        f.write(md_consistency(cons))
    print("written:", os.path.join(a.out, "data_profile.{json,md}"),
          os.path.join(a.out, "annotation_consistency.{json,md}"))
    print("issues:", [i["id"] for i in issues],
          "| kappa:", cons["agreement"]["cohen_kappa"],
          "| leak:", cons["leakage_random_split_seed7"]["test_rows_leak_ratio"])


if __name__ == "__main__":
    main()
