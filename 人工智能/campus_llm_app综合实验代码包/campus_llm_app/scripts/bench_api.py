"""推荐接口 P95 基准: 对比优化前(默认 1812b5b)与当前实现的处理耗时分解(必做 4 证据)。

用法(在代码包根目录, 默认 mock 后端、3 轮):
    py -3.14 scripts/bench_api.py
    py -3.14 scripts/bench_api.py --before-ref 1812b5b --rounds 3 --k 10
输出:
    reports/perf.json  完整分阶段样本统计 + 等价性校验
    reports/perf.md    优化前后 P95 对照表与分阶段分解

口径说明:
  * 直接调用路由函数(应用处理耗时, 毫秒), 不含 HTTP 传输/线程池调度;
    uvicorn 空接口底噪 p50 约 1.4 ms, 与优化无关, 未计入下表。
  * 每个场景重置缓存后先跑 320 个真实用户(全部 users) 记样本, 每轮 320 条, 默认 3 轮汇总分位数。
  * before 的分阶段: 打分(score 包裹) / 解释(explain 包裹) / 序列化(JSONResponse 包裹),
    候选过滤+明细构建 = 总耗时 - 以上三项(残差); after 的分阶段由 app/main.py 内部计时给出。
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
import types
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("LLM_BACKEND", "mock")   # 基准固定离线替身, 排除网络/模型波动

REPORT_DIR = os.path.join(ROOT, "reports")
USERS = [f"u{i + 1:04d}" for i in range(320)]
SCENARIOS = [
    ("cold_k10", 10, "冷缓存首轮: 清空全部缓存后依次请求 320 个用户, k=10"),
    ("warm_k10", 10, "重复请求: 先预热一轮 k=10, 再按同顺序请求 320 个用户(响应缓存应命中)"),
    ("newk_k5", 5, "换 k 请求: 先预热一轮 k=10, 再以 k=5 请求 320 个用户(响应缓存不命中)"),
]


# ---------------- 优化前(旧提交的 app/main.py) ----------------
_REF_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _load_legacy(ref):
    # 按提交号从本仓库历史取旧版 app/main.py 并加载执行, 是基准对比的既定做法(执行的是本仓库自己的历史代码)。
    # 静态扫描 SEC002(exec) 的缓解: --before-ref 只接受 7~40 位十六进制提交号(正则白名单),
    # 拒绝分支名/任意字符串/以 - 开头的值, 避免 git 参数注入或误执行非预期对象。
    if not _REF_RE.match(ref):
        raise SystemExit(f"--before-ref 只接受 7~40 位十六进制提交号, 收到: {ref!r}")
    repo = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=ROOT).decode().strip()
    rel = os.path.relpath(os.path.join(ROOT, "app", "main.py"), repo).replace(os.sep, "/")
    src = subprocess.check_output(["git", "show", f"{ref}:{rel}"], cwd=repo).decode("utf-8")
    mod = types.ModuleType("legacy_app_main")
    mod.__file__ = os.path.join(ROOT, "app", "main.py")   # 让 BASE 相对路径按真实目录解析
    exec(compile(src, f"app/main.py@{ref}", "exec"), mod.__dict__)
    mod._warm()
    return mod


def _instrument_legacy(mod):
    ph = {"score": 0.0, "explain": 0.0, "render": 0.0}
    rec, llm = mod.ENGINE["rec"], mod.ENGINE["llm"]
    orig_score, orig_explain = rec.score, llm.explain

    def timed_score(R_):
        t = time.perf_counter()
        out = orig_score(R_)
        ph["score"] += time.perf_counter() - t
        return out

    def timed_explain(*a, **kw):
        t = time.perf_counter()
        out = orig_explain(*a, **kw)
        ph["explain"] += time.perf_counter() - t
        return out

    OrigResp = mod.JSONResponse

    class TimedJSONResponse(OrigResp):
        def __init__(self, *a, **kw):
            t = time.perf_counter()
            OrigResp.__init__(self, *a, **kw)
            ph["render"] += time.perf_counter() - t

    rec.score, llm.explain, mod.JSONResponse = timed_score, timed_explain, TimedJSONResponse
    return ph


def _call_legacy(mod, ph, user, k):
    for key in ph:
        ph[key] = 0.0
    t0 = time.perf_counter()
    resp = mod.recommend(user_id=user, k=k)
    total = (time.perf_counter() - t0) * 1e3
    body = bytes(resp.body)
    score, explain, render = ph["score"] * 1e3, ph["explain"] * 1e3, ph["render"] * 1e3
    detail = max(0.0, total - score - explain - render)
    return {"total_ms": total, "score_ms": score, "detail_ms": detail,
            "explain_ms": explain, "render_ms": render}, body


def _reset_legacy(mod):
    mod.ENGINE["cache"].clear()
    mod.ENGINE["audit"].clear()


# ---------------- 优化后(当前 app/main.py) ----------------
def _reset_cur(M, full=True):
    M.ENGINE["cache"].clear()
    if full:
        M.ENGINE["detail_cache"].clear()
        M.ENGINE["reason_cache"].clear()
    M.ENGINE["audit"].clear()
    M.ENGINE["perf"].clear()
    for key in M.CSTAT:
        M.CSTAT[key] = 0


def _call_cur(M, user, k):
    t0 = time.perf_counter()
    resp = M.recommend(user_id=user, k=k)
    total = (time.perf_counter() - t0) * 1e3
    body = bytes(resp.body)
    p = list(M.ENGINE["perf"])[-1] if M.ENGINE["perf"] else (0.0, 0, 0.0, 0.0, 0.0, 0.0)
    return {"total_ms": total, "lookup_ms": p[2], "detail_ms": p[3],
            "explain_ms": p[4], "render_ms": p[5]}, body


def _pct(vals, q):
    return float(np.percentile(vals, q))


def _summarize(samples, phase_map):
    out = {"n": len(samples)}
    for field, name in [("total_ms", "total")] + list(phase_map.items()):
        vals = np.array([s[field] for s in samples if field in s], dtype=np.float64)
        if len(vals):
            out[name] = {"p50_ms": round(_pct(vals, 50), 4), "p95_ms": round(_pct(vals, 95), 4),
                         "p99_ms": round(_pct(vals, 99), 4), "mean_ms": round(float(vals.mean()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before-ref", default="1812b5b", help="优化前 app/main.py 所在提交")
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    legacy = _load_legacy(args.before_ref)
    ph = _instrument_legacy(legacy)
    import app.main as M  # noqa: E402
    M._warm()

    # 0) 等价性校验: 新旧实现对同一用户/k 返回的 JSON 必须完全一致
    equiv_users = [("u0001", 10), ("u0050", 10), ("u0101", 10), ("u0101", 5), ("u0320", 5)]
    eq_json, eq_bytes, eq_detail = True, True, []
    for uid, k in equiv_users:
        _reset_legacy(legacy)
        _, b_old = _call_legacy(legacy, ph, uid, k)
        _reset_cur(M)
        _, b_new = _call_cur(M, uid, k)
        same = json.loads(b_old) == json.loads(b_new)
        eq_json &= same
        eq_bytes &= (b_old == b_new)
        eq_detail.append({"user_id": uid, "k": k, "same_json": same,
                          "same_bytes": b_old == b_new, "bytes": len(b_new)})

    # 1) 分场景采样
    results = {}
    for name, k, desc in SCENARIOS:
        before_s, after_s = [], []
        for _ in range(args.rounds):
            _reset_legacy(legacy)
            if name != "cold_k10":
                for u in USERS:
                    _call_legacy(legacy, ph, u, 10)
            for u in USERS:
                before_s.append(_call_legacy(legacy, ph, u, k)[0])
            _reset_cur(M)
            if name != "cold_k10":
                for u in USERS:
                    _call_cur(M, u, 10)
            for u in USERS:
                after_s.append(_call_cur(M, u, k)[0])
        b = _summarize(before_s, {"score_ms": "score", "detail_ms": "detail",
                                  "explain_ms": "explain", "render_ms": "render"})
        a = _summarize(after_s, {"lookup_ms": "lookup", "detail_ms": "detail",
                                 "explain_ms": "explain", "render_ms": "render"})
        # 对照口径: 旧"打分"对应新"候选选取"(预计算后切片), 统称 select
        b["select"] = b.pop("score")
        a["select"] = a.pop("lookup")
        sp = round(b["total"]["p95_ms"] / a["total"]["p95_ms"], 2) if a["total"]["p95_ms"] > 0 else None
        results[name] = {"desc": desc, "k": k, "requests": len(USERS) * args.rounds,
                         "before": b, "after": a, "speedup_p95": sp}
        print(f"[{name}] before p95={b['total']['p95_ms']:.3f}ms  after p95={a['total']['p95_ms']:.3f}ms  x{sp}")

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "llm_backend": os.environ.get("LLM_BACKEND"),
        "before_ref": args.before_ref,
        "rounds": args.rounds,
        "requests_per_round": len(USERS),
        "measure": "handler-level (app 处理耗时, 不含 HTTP/线程池); mock 后端",
        "startup": {
            "before_warm_sec": legacy.ENGINE.get("warm_sec"),
            "after_warm_sec": M.ENGINE.get("warm_sec"),
            "after_precompute_ms": M.ENGINE.get("precompute_ms"),
        },
        "equivalent_json": eq_json,
        "equivalent_bytes": eq_bytes,
        "equivalent_samples": eq_detail,
        "scenarios": results,
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "perf.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    _write_md(out)
    print("wrote reports/perf.json, reports/perf.md; equivalent_json =", eq_json)
    return out


def _fmt(v):
    return f"{v:.3f}"


def _write_md(out):
    L = []
    L.append("# 推荐接口 P95 耗时分解（优化前后对照）")
    L.append("")
    L.append(f"> 生成时间 {out['generated_at']} · Python {out['python']} · numpy {out['numpy']} · "
             f"后端 `{out['llm_backend']}` · 优化前参考提交 `{out['before_ref']}`")
    L.append("")
    L.append("## 1. 口径")
    L.append("")
    L.append("- 直接调用 `recommend()` 路由函数测**应用处理耗时**（毫秒），不含 HTTP 传输与线程池调度；"
             "实测 uvicorn 空接口 `/api/stats` 底噪 p50≈1.4 ms，与本次优化无关，未计入。")
    L.append(f"- 每个场景先重置缓存，再对全部 320 个真实用户依次请求，每轮 320 条、共 {out['rounds']} 轮"
             f"（{out['requests_per_round']}×{out['rounds']}={out['requests_per_round'] * out['rounds']} 条）汇总分位数。")
    L.append("- 分阶段：`候选`（旧=逐请求 `ItemKNN.score(R)`；新=读启动预计算候选序切片）、"
             "`明细`（构造 `reason_detail`）、`解释`（`explain` 调 LLM）、`序列化`（`JSONResponse` 渲染）。")
    L.append("- 优化前 `明细` 为 `总耗时 − 打分 − 解释 − 序列化` 的残差（含候选 `argsort` 过滤）；"
             "优化后由 `app/main.py` 内部 `perf_counter` 直接计时。")
    L.append("")
    L.append("## 2. 启动成本")
    L.append("")
    st = out["startup"]
    L.append(f"- 优化前启动 `_warm()`：`ItemKNN.fit` + `similarity()`，{st['before_warm_sec']} s；"
             "分数矩阵 `S` 留到每次缓存未命中时重算。")
    L.append(f"- 优化后启动 `_warm()`：{st['after_warm_sec']} s（`precompute_ms`={st['after_precompute_ms']}），"
             "一次批量算完全部用户 `S` 并预排 `TOPN`、用户×类别计数、排序邻接表。")
    L.append("")
    L.append("## 3. 总耗时 P95 对照")
    L.append("")
    L.append("| 场景 | 说明 | 优化前 P95 (ms) | 优化后 P95 (ms) | 降幅 | 加速比 |")
    L.append("|---|---|---:|---:|---:|---:|")
    label = {"cold_k10": "冷缓存首轮", "warm_k10": "重复请求(命中)", "newk_k5": "换 k (k=10→5)"}
    for name, r in out["scenarios"].items():
        b, a = r["before"]["total"]["p95_ms"], r["after"]["total"]["p95_ms"]
        drop = (1 - a / b) * 100 if b else 0.0
        L.append(f"| `{name}` | {label.get(name, r['desc'])} | {_fmt(b)} | {_fmt(a)} | {drop:.1f}% | ×{r['speedup_p95']} |")
    L.append("")
    L.append("## 4. 分阶段 P95 分解（ms）")
    L.append("")
    for name, r in out["scenarios"].items():
        L.append(f"### {name}：{label.get(name, '')}")
        L.append("")
        L.append("| 阶段 | 优化前 P50 | 优化前 P95 | 优化后 P50 | 优化后 P95 | 优化后占 P95 |")
        L.append("|---|---:|---:|---:|---:|---:|")
        rows = [("select", "候选（打分/选取）"), ("detail", "明细构造"),
                ("explain", "理由生成 explain"), ("render", "JSON 序列化"), ("total", "合计")]
        for key, cn in rows:
            bv, av = r["before"].get(key, {}), r["after"].get(key, {})
            share = (av.get("p95_ms", 0) / r["after"]["total"]["p95_ms"] * 100) if key != "total" and r["after"]["total"]["p95_ms"] else 0
            share_s = "100%" if key == "total" else f"{share:.0f}%"
            L.append(f"| {cn} | {_fmt(bv.get('p50_ms', 0))} | {_fmt(bv.get('p95_ms', 0))} | "
                     f"{_fmt(av.get('p50_ms', 0))} | {_fmt(av.get('p95_ms', 0))} | {share_s} |")
        L.append("")
    L.append("## 5. 等价性校验（优化未改变推荐结果）")
    L.append("")
    L.append(f"- JSON 语义一致：`{out['equivalent_json']}`；字节级一致（含字段顺序）：`{out['equivalent_bytes']}`")
    for e in out["equivalent_samples"]:
        L.append(f"  - `{e['user_id']}` k={e['k']}：{e['bytes']} bytes，json 一致={e['same_json']}，字节一致={e['same_bytes']}")
    L.append("- 回归用例 `tests/test_perf.py` 另对 5 类用户（普通/老用户/冷启动/零候选）逐条比对批量明细与旧逐条实现。")
    L.append("")
    L.append("## 6. 复现")
    L.append("")
    L.append("```bash")
    L.append("py -3.14 scripts/bench_api.py                    # 生成 reports/perf.json / perf.md")
    L.append("py -3.14 -m unittest tests.test_perf -v          # 性能改造回归测试")
    L.append("```")
    L.append("")
    L.append("## 7. 局限")
    L.append("")
    L.append("- 数据仅 320×60，绝对耗时在亚毫秒级，受机器抖动影响约 ±10%；结论看同一次运行内的相对比值。")
    L.append("- 基准用 mock 后端：`explain` 几乎零成本，故优化收益主要来自启动预计算与批量明细；"
             "接 Ollama `qwen3:8b` 时 `explain` 约 3.5 s/次，`(user,item)` 理由缓存与跨 k 复用会把"
             "“换 k / 缓存过期后重复请求”的解释耗时从 k 次模型调用降为 0，这部分收益未在本表体现。")
    L.append("- 单进程顺序请求，未测多 worker 并发下的缓存竞争。")
    L.append("")
    with open(os.path.join(REPORT_DIR, "perf.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
