"""大模型审核模块评测: mock 规则替身 vs 本地 Ollama 真模型(第 9~11 天 · 必做 3)。

用法(代码包根目录):
    py -3.14 scripts/eval_llm.py                    # mock + ollama, 默认前 200 条
    py -3.14 scripts/eval_llm.py --backends mock    # 只跑离线替身(无网络)
    py -3.14 scripts/eval_llm.py --backends ollama --model qwen3:8b --limit 200

固定协议:
    * 样本: data/texts.csv 前 limit 条(默认 200, 与任务书基线同一批样本, 不挑选)
    * 标签: 原始 label(含 groupB 8% 标注噪声, 与任务书基线同口径)
    * 指标:
        - accuracy / macro_f1: 4 类审核标签分类指标(定义同 ml/train.py: metrics)
        - evidence_backtrack: 预测为非 normal 的样本中, 证据非空且为原文连续子串的比例
        - evidence_trigger:   预测为非 normal 且原文含该标签触发词的样本中,
                              证据也覆盖触发词的比例(证明证据不是随便截的原文)
        - json_valid_first:   首次回复即通过 JSON 解析 + schema 校验的调用占比
        - retry_rate:         至少重试 1 次的调用占比
        - fallback_rate:      最终走规则兜底(降级)的调用占比, 含模型请求失败
        - backend_degraded_rate: 模型请求失败(后端掉线/超时/HTTP 错误)的调用占比
        - total_sec / sec_per_sample: 该后端全部样本的总耗时与单条平均耗时

产物:
    reports/llm.json / reports/llm.md
"""
import argparse
import collections
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(ROOT, "ml")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

import data as D  # noqa: E402
import llm_client as LC  # noqa: E402

REPORT_DIR = os.path.join(ROOT, "reports")
DEFAULT_BACKENDS = ("mock", "ollama")
DEFAULT_LIMIT = 200


def _metrics(y_true, y_pred):
    """与 ml/train.py: metrics 同定义: 四类标签的 Accuracy 与 Macro-F1(对真实出现的类取平均)。"""
    n = len(y_true)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n if n else 0.0
    f1s = []
    for c in sorted(set(y_true)):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return round(acc, 4), round(macro_f1, 4)


def _rate(ok, total):
    return round(ok / total, 4) if total else None


def evaluate_backend(backend, texts, limit=200, model=None, timeout=None, verbose=True):
    """在 fixed 样本上评测一个后端, 返回指标 dict。"""
    cli = LC.LLMClient(backend=backend, model=model, timeout=timeout)
    sample = texts[:limit]
    y_true, preds = [], []
    n_nn = ev_ok = trig_total = trig_ok = 0
    retried_calls = 0
    errors = collections.Counter()
    confusion = collections.defaultdict(collections.Counter)
    t0 = time.perf_counter()
    for i, row in enumerate(sample):
        text = row["text"]
        r = cli.moderate(text)
        preds.append(r["label"])
        y_true.append(row["label"])
        confusion[row["label"]][r["label"]] += 1
        meta = cli.last_meta
        if meta["retries"] > 0:
            retried_calls += 1
        for e in meta["errors"]:
            errors[e.split(":")[0]] += 1
        if r["label"] != "normal":
            n_nn += 1
            if LC.evidence_in_text(text, r["evidence"]):
                ev_ok += 1
            if LC.LABEL_PATTERNS[r["label"]].search(text):
                trig_total += 1
                if LC.evidence_covers_trigger(text, r["label"], r["evidence"]):
                    trig_ok += 1
        if verbose and ((i + 1) % 20 == 0 or i + 1 == len(sample)):
            print(f"[{backend}] {i + 1}/{len(sample)}", flush=True)
    total_sec = time.perf_counter() - t0
    n = len(sample)
    acc, macro_f1 = _metrics(y_true, preds)
    st = cli.stats
    out = {
        "backend": backend,
        "model": cli.model,
        "n": n,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "evidence_backtrack": {"ok": ev_ok, "total": n_nn, "rate": _rate(ev_ok, n_nn)},
        "evidence_trigger": {"ok": trig_ok, "total": trig_total, "rate": _rate(trig_ok, trig_total)},
        "json_valid_first": {"ok": st["first_valid"], "total": n, "rate": _rate(st["first_valid"], n)},
        "retry_rate": {"calls": retried_calls, "total": n, "rate": _rate(retried_calls, n)},
        "attempts_per_call": round(st["attempts"] / n, 4) if n else None,
        "fallback_rate": {"calls": st["fallback"], "total": n, "rate": _rate(st["fallback"], n)},
        "backend_degraded_rate": {"calls": st["backend_degraded"], "total": n,
                                   "rate": _rate(st["backend_degraded"], n)},
        "evidence_repaired_calls": st["evidence_repaired"],
        "total_sec": round(total_sec, 3),
        "sec_per_sample": round(total_sec / n, 4) if n else None,
        "error_top": dict(errors.most_common(8)),
        "confusion": {k: dict(v) for k, v in sorted(confusion.items())},
    }
    if verbose:
        print(f"[{backend}] done: acc={acc} f1={macro_f1} "
              f"ev_back={out['evidence_backtrack']['ok']}/{n_nn} "
              f"fallback={st['fallback']}/{n} total={out['total_sec']}s", flush=True)
    return out


def _pct(d):
    return "—" if not d or d.get("rate") is None else f"{d['rate'] * 100:.2f}% ({d['ok'] if 'ok' in d else d['calls']}/{d['total']})"


def run(backends=DEFAULT_BACKENDS, limit=DEFAULT_LIMIT, data=None, model=None,
        timeout=None, verbose=True):
    """运行评测并写 reports/llm.{json,md}; train.py --llm 也委托本函数。"""
    if data is None:
        data = D.load_all(os.path.join(ROOT, "data"))
    texts = data["texts"]
    backends = list(backends)
    results = {}
    for b in backends:
        results[b] = evaluate_backend(b, texts, limit=limit,
                                      model=model if b != "mock" else None,
                                      timeout=timeout, verbose=verbose)

    label_dist = collections.Counter(t["label"] for t in texts[:limit])
    payload = {
        "protocol": {
            "sample": f"data/texts.csv 前 {limit} 条(与任务书基线同一批, 不挑选)",
            "limit": limit,
            "seed": "无(按文件顺序固定截取)",
            "label_source": "原始 label(含 groupB 8% 标注噪声)",
            "label_dist": dict(label_dist),
            "timeout_sec": LC.LLMClient().timeout if timeout is None else timeout,
            "definitions": {
                "accuracy": "四类标签整体准确率",
                "macro_f1": "四类标签 Macro-F1(对真实出现的类取平均)",
                "evidence_backtrack": "预测非 normal 的样本中, 证据非空且为原文连续子串的比例",
                "evidence_trigger": "预测非 normal 且原文含该标签触发词的样本中, 证据也覆盖触发词的比例",
                "json_valid_first": "首次回复即通过 JSON 解析+schema 校验的调用占比",
                "retry_rate": "至少重试 1 次的调用占比",
                "fallback_rate": "最终走规则兜底的调用占比(含模型请求失败)",
                "backend_degraded_rate": "模型请求失败(掉线/超时/HTTP 错误)的调用占比",
            },
        },
        "baseline_task_book": {"backend": "mock", "accuracy": 0.825, "macro_f1": 0.8091,
                               "evidence_backtrack": "96/200(旧口径: 非空证据计数, 且 text[:12] 恒为原文子串)"},
        "results": results,
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "llm.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        "# 大模型审核模块评测: mock 规则替身 vs 本地 Ollama 真模型（第 9~11 天 · 必做 3）",
        "",
        f"- 复现: 代码包根目录 `py -3.14 scripts/eval_llm.py --backends {','.join(backends)} --limit {limit}`",
        f"- 样本: `data/texts.csv` 前 {limit} 条（与任务书基线同一批，不挑选）；标签分布 {dict(label_dist)}；"
        "标签为原始 `label`（含 groupB 8% 标注噪声）",
        "- 证据回溯率：预测非 normal 的样本中，证据非空且为原文连续子串的比例",
        "- 命中词覆盖：预测非 normal 且原文含该标签触发词的样本中，证据也覆盖触发词的比例",
        "- JSON 合法率：首次回复即通过 JSON 解析 + schema 校验的调用占比；重试率：至少重试 1 次的调用占比；"
        "降级率：最终走规则兜底的调用占比（含模型请求失败）",
        "",
        "## 1. 指标对比",
        "",
        "| 后端 | 模型 | Accuracy | Macro-F1 | 证据回溯率 | 命中词覆盖 | JSON 合法率(首答) | 重试率 | 降级率 | 后端失败率 | 总耗时(s) | 单条(s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for b, r in results.items():
        lines.append(
            f"| {r['backend']} | {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
            f"{_pct(r['evidence_backtrack'])} | {_pct(r['evidence_trigger'])} | "
            f"{_pct(r['json_valid_first'])} | {_pct(r['retry_rate'])} | "
            f"{_pct(r['fallback_rate'])} | {_pct(r['backend_degraded_rate'])} | "
            f"{r['total_sec']} | {r['sec_per_sample']}")
    lines += ["", "## 2. 混淆矩阵与错误类型", ""]
    for b, r in results.items():
        lines += [f"### {b}（{r['model']}）", "",
                  "| 真实 \\ 预测 | " + " | ".join(LC.LABELS) + " |",
                  "|---|" + "---|" * len(LC.LABELS)]
        for true in LC.LABELS:
            row = r["confusion"].get(true, {})
            lines.append(f"| {true} | " + " | ".join(str(row.get(p, 0)) for p in LC.LABELS) + " |")
        if r["error_top"]:
            lines += ["", "错误/重试原因计数: " + "，".join(f"`{k}`×{v}" for k, v in r["error_top"].items())]
        lines.append("")
    lines += ["## 3. 与任务书基线对照", "",
              f"- 任务书基线（改前 mock）：Accuracy {payload['baseline_task_book']['accuracy']}，"
              f"Macro-F1 {payload['baseline_task_book']['macro_f1']}，"
              f"证据可回溯 {payload['baseline_task_book']['evidence_backtrack']}。",
              "- 旧口径的问题：`extract_evidence` 恒返回 `text[:12]`，证据必为原文子串但没有覆盖标签命中词，"
              "且 non-normal 之外的样本证据为空，96/200 实际只是非 normal 预测条数；"
              "改后把“原文子串”与“覆盖命中词”拆成两个可复核指标。", ""]
    with open(os.path.join(REPORT_DIR, "llm.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default=",".join(DEFAULT_BACKENDS),
                    help="逗号分隔, 可选 mock/ollama/...; 默认 mock,ollama")
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    ap.add_argument("--model", default=None, help="覆盖非 mock 后端的模型名(默认 ollama=qwen3:8b)")
    ap.add_argument("--timeout", type=float, default=None, help="单次模型请求超时(秒)")
    a = ap.parse_args()
    backends = [b.strip() for b in a.backends.split(",") if b.strip()]
    run(backends=backends, limit=a.limit, model=a.model, timeout=a.timeout)
    print("done ->", REPORT_DIR)


if __name__ == "__main__":
    main()
