"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈

第 12~13 天 · 必做 4(工程性能优化: 缓存与批处理, 前后 P95 分解见 reports/perf.md):
  * 启动时批量预计算: 一次 ItemKNN.score(R) 算完全部用户的分数矩阵,
    再为每个用户排好未交互候选序 TOPN; 请求期不再重算 320x60 分数矩阵,
    也不再逐条 np.where / sorted。
  * 明细批处理: _reason_details 一次为 k 个候选向量化算相似历史 / 同类计数 / 社交邻居。
  * 三层缓存: 响应缓存 OrderedDict(LRU + TTL, 存已序列化的 JSON bytes)、
    明细缓存 (user,item)->reason_detail(跨 k 与 TTL 过期后复用)、
    理由缓存 (user,item)->reason(真实 LLM 后端下避免同一用户-内容重复调用模型)。
  * 失效: /api/publish 成功后清空响应缓存; 观测: ENGINE["perf"] 环形记录
    每请求总耗时与分阶段(lookup/detail/explain/render), /api/stats 输出 P50/P95 与命中率。
"""
import os
import sys
import time
from collections import OrderedDict, deque

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
USER_IDS = {u["user_id"] for u in DATA["users"]}
ITEM_BY_ID = {it["item_id"]: it for it in DATA["items"]}
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

# 类别编码(启动批量明细用): item -> 类别下标, 用户×类别已交互计数
CATS = sorted({it["category"] for it in DATA["items"]})
CAT_TO_IDX = {c: k for k, c in enumerate(CATS)}
ITEM_CAT = np.array([CAT_TO_IDX[it["category"]] for it in DATA["items"]], dtype=np.int32)

# 缓存与观测配置(环境变量可调, 便于基准与测试)
CACHE_TTL = float(os.getenv("REC_CACHE_TTL", "300"))   # 响应缓存有效期(秒); <=0 关闭响应缓存
CACHE_MAX = int(os.getenv("REC_CACHE_MAX", "2048"))    # 响应缓存条目上限(LRU 淘汰)
REASON_CACHE_MAX = int(os.getenv("REASON_CACHE_MAX", "20000"))
PERF_WINDOW = 1000                                     # 每请求耗时环形窗口

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "sim": None, "llm": llm_client.LLMClient(),
          "cache": OrderedDict(), "audit": [],
          "reason_cache": {}, "detail_cache": {}, "topn": None, "score_all": None,
          "hist": None, "nbrs": None, "uc": None,
          "perf": deque(maxlen=PERF_WINDOW)}
CSTAT = {"cache_hits": 0, "cache_misses": 0, "cache_evictions": 0,
         "cache_expired": 0, "cache_invalidations": 0,
         "detail_hits": 0, "detail_misses": 0,
         "reason_hits": 0, "reason_misses": 0}


@app.on_event("startup")
def _warm():
    """启动批量预计算: 一次 fit + 一次 score 覆盖全部用户, 并建好每用户候选序与辅助索引。"""
    t0 = time.perf_counter()
    rec = RC.ItemKNN(topk=30).fit(R)
    sim = rec.similarity()
    S = rec.score(R)                      # 批量打分: 320x60 一次算完(原实现每个缓存未命中都重算)
    # 每用户未交互候选序: 与逐请求 [j for j in np.argsort(S[i])[::-1] if R[i,j]==0] 完全同序
    topn = []
    for i in range(N_U):
        order = np.argsort(S[i])[::-1]
        topn.append(order[R[i, order] == 0])
    # 用户×类别 已交互计数: (N_U, n_cats), 替代请求期逐条扫 hist 判类别
    onehot = np.zeros((N_I, len(CATS)), dtype=np.float32)
    onehot[np.arange(N_I), ITEM_CAT] = 1.0
    uc = (R > 0).astype(np.float32) @ onehot
    hist = [np.where(R[i] > 0)[0] for i in range(N_U)]
    # 邻接表按 (-weight, user_id) 排好, 与逐条 sorted(key=(-w, n)) 的 tie-break 一致
    nbrs = []
    for i in range(N_U):
        n = np.where(W[i] > 0)[0]
        nbrs.append(n[np.lexsort((n, -W[i, n]))] if len(n) else n)
    ENGINE.update(rec=rec, sim=sim, score_all=S, topn=topn, hist=hist, nbrs=nbrs, uc=uc)
    ENGINE["warm_sec"] = round(time.perf_counter() - t0, 3)
    ENGINE["precompute_ms"] = round((time.perf_counter() - t0) * 1e3, 2)


def _reason_details(i, cands):
    """批量为用户 i 的候选列表 cands 构造可核验依据, 逐字段与单条版本一致。

    三项事实(均来自 data/*.csv 构建的 R / W 矩阵, 可逐项回查):
      * similar_items: 该用户已交互内容中与候选内容最相似的至多 2 条(ItemKNN 截断对称相似度);
      * same_category: 该用户已交互内容中与候选同类的条数(预计算用户×类别计数, 附前 3 条样例);
      * social_neighbors: 与用户 i 有社交边且交互过候选内容的邻居(count 为总数, users 为权重 top3)。
    """
    hist = ENGINE["hist"][i]
    nbrs = ENGINE["nbrs"][i]
    sim = ENGINE["sim"]
    uc_row = ENGINE["uc"][i]
    k = len(cands)
    if k == 0:
        return []
    c_idx = np.asarray(cands, dtype=np.int64)
    # (k, |hist|) 候选与已交互内容的相似度; 逐行按 -sim 稳定排序(同分时按 item_id 升序)
    if len(hist):
        sh = sim[np.ix_(c_idx, hist)]
        order = np.argsort(-sh, axis=1, kind="stable")
    else:
        sh, order = None, None
    # (|nbrs|, k) 邻居是否交互过候选; nbrs 已按 (-weight, user) 排序
    r_nb = (R[np.ix_(nbrs, c_idx)] > 0) if len(nbrs) else None
    w_nb = W[i, nbrs] if len(nbrs) else None

    out = []
    for t, j in enumerate(cands):
        j = int(j)
        it = ITEM_BY_ID[f"i{j + 1:04d}"]
        cat = it["category"]
        cat_idx = int(ITEM_CAT[j])
        similar = []
        if order is not None:
            for pos in order[t]:
                s = float(sh[t, pos])
                if s <= 0:
                    break
                similar.append((s, int(hist[pos])))
                if len(similar) == 2:
                    break
        same_cnt = int(round(float(uc_row[cat_idx])))
        same_items = [{"item_id": f"i{h + 1:04d}", "title": ITEM_BY_ID[f"i{h + 1:04d}"]["title"]}
                      for h in hist if ITEM_CAT[h] == cat_idx][:3] if same_cnt else []
        if r_nb is not None:
            col = r_nb[:, t]
            soc_cnt = int(col.sum())
            top_pos = np.flatnonzero(col)[:3] if soc_cnt else np.empty(0, dtype=np.int64)
        else:
            soc_cnt, top_pos = 0, np.empty(0, dtype=np.int64)

        basis = ["category"]
        parts = []
        if similar:
            basis.insert(0, "item_similarity")
            titles = "、".join(
                f"《{ITEM_BY_ID[f'i{h + 1:04d}']['title']}》(相似度{round(s, 4)})"
                for s, h in similar)
            parts.append(f"与你交互过的{titles}相似")
        if same_cnt:
            basis.append("same_category")
            parts.append(f"同属「{cat}」类别(你已交互 {same_cnt} 条)")
        if soc_cnt:
            basis.append("social")
            users = "、".join(f"u{int(nbrs[pos]) + 1:04d}" for pos in top_pos)
            parts.append(f"社交好友 {users} 也交互过")
        if not parts:
            parts.append(f"属于「{cat}」分类（暂无同类历史或好友交互记录）")
        out.append({
            "basis": basis,
            "summary": "；".join(parts),
            "same_category": {
                "category": cat,
                "count": same_cnt,
                "items": same_items,
            },
            "similar_items": [
                {"item_id": f"i{h + 1:04d}", "title": ITEM_BY_ID[f"i{h + 1:04d}"]["title"],
                 "similarity": round(s, 4)} for s, h in similar
            ],
            "social_neighbors": {
                "count": soc_cnt,
                "users": [{"user_id": f"u{int(nbrs[pos]) + 1:04d}",
                           "weight": round(float(w_nb[pos]), 4)} for pos in top_pos],
            },
        })
    return out


def _details_cached(i, cands):
    """明细缓存 (user,item)->reason_detail: k 变化或响应缓存过期后不重复构造。"""
    if len(cands) == 0:
        return []
    dc = ENGINE["detail_cache"]
    out = [None] * len(cands)
    miss = []
    for t, j in enumerate(cands):
        d = dc.get((i, int(j)))
        if d is None:
            miss.append(t)
        else:
            out[t] = d
            CSTAT["detail_hits"] += 1
    if miss:
        fresh = _reason_details(i, [int(cands[t]) for t in miss])
        for t, d in zip(miss, fresh):
            dc[(i, int(cands[t]))] = d
            out[t] = d
            CSTAT["detail_misses"] += 1
    return out


def _explain_cached(user_id, j, title, summary):
    """理由缓存 (user,item)->reason: 依据事实不变, 跨 k 复用, 真实 LLM 后端下省掉重复调用。"""
    rc = ENGINE["reason_cache"]
    key = (user_id, j)
    val = rc.get(key)
    if val is not None:
        CSTAT["reason_hits"] += 1
        return val
    CSTAT["reason_misses"] += 1
    val = ENGINE["llm"].explain(user_id, title, summary)
    if len(rc) < REASON_CACHE_MAX:
        rc[key] = val
    return val


def _cache_put(ck, body, now):
    cache = ENGINE["cache"]
    cache[ck] = (now + CACHE_TTL, body)
    cache.move_to_end(ck)
    while len(cache) > CACHE_MAX:
        cache.popitem(last=False)
        CSTAT["cache_evictions"] += 1


def _record_perf(t0, lookup, detail, explain, render, hit):
    """记录单请求总耗时与分阶段耗时(毫秒)到环形窗口, /api/stats 据此算 P95。"""
    total = round((time.perf_counter() - t0) * 1e3, 4)
    ENGINE["perf"].append((total, int(hit), round(lookup * 1e3, 4), round(detail * 1e3, 4),
                           round(explain * 1e3, 4), round(render * 1e3, 4)))


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in USER_IDS:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    # 发布改变了内容池, 清空响应缓存(明细/理由缓存以 R/W 事实为键, 不随发布失效)
    if ENGINE["cache"]:
        ENGINE["cache"].clear()
        CSTAT["cache_invalidations"] += 1
    return {"audit": res, "published": res["label"] == "normal"}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 未交互内容, 并附可核验的事实依据与一句解释。

    流程: 响应缓存(TTL+LRU, 命中直接回放 JSON bytes) -> 预计算候选序取前 k ->
    明细缓存/批量构造 -> 理由缓存/模型解释 -> 序列化并写缓存。
    """
    if user_id not in USER_IDS:
        raise HTTPException(404, "user not found")
    t0 = time.perf_counter()
    ck = f"{user_id}:{k}"
    cache = ENGINE["cache"]
    now = time.monotonic()
    ent = cache.get(ck) if CACHE_TTL > 0 else None
    if ent is not None:
        expire, body = ent
        if expire > now:
            cache.move_to_end(ck)
            CSTAT["cache_hits"] += 1
            t1 = time.perf_counter()
            _record_perf(t0, t1 - t0, 0.0, 0.0, 0.0, hit=True)
            return Response(content=body, media_type="application/json")
        del cache[ck]
        CSTAT["cache_expired"] += 1
    CSTAT["cache_misses"] += 1

    i = int(user_id[1:]) - 1
    t1 = time.perf_counter()
    cands = ENGINE["topn"][i][:k]
    t2 = time.perf_counter()
    details = _details_cached(i, cands)
    t3 = time.perf_counter()
    llm = ENGINE["llm"]
    out = []
    scores = ENGINE["score_all"][i]
    for j, detail in zip(cands, details):
        j = int(j)
        it = ITEM_BY_ID[f"i{j + 1:04d}"]
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(scores[j]), 4),
                    "reason": _explain_cached(user_id, j, it["title"], detail["summary"]),
                    "reason_detail": detail})
    t4 = time.perf_counter()
    body = JSONResponse(out).body
    t5 = time.perf_counter()
    if CACHE_TTL > 0:
        _cache_put(ck, body, now)
    _record_perf(t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, hit=False)
    return Response(content=body, media_type="application/json")


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


def _pct(vals, q):
    return round(float(np.percentile(vals, q)), 3) if len(vals) else None


@app.get("/api/stats")
def stats():
    # perf 为多线程写入的 deque: 快照复制遇并发追加(极少)时重试一次, 避免 stats 轮询 500
    try:
        perf = list(ENGINE["perf"])
    except RuntimeError:
        perf = list(ENGINE["perf"])
    hits, misses = CSTAT["cache_hits"], CSTAT["cache_misses"]
    phases = {}
    if perf:
        arr = np.asarray(perf, dtype=np.float64)   # 列: total, hit, lookup, detail, explain, render
        phases = {name: _pct(arr[:, idx], 95) for name, idx in
                  (("lookup", 2), ("detail", 3), ("explain", 4), ("render", 5))}
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"]),
            "precompute_ms": ENGINE.get("precompute_ms"),
            "cache_hits": hits, "cache_misses": misses,
            "cache_hit_rate": round(hits / (hits + misses), 4) if hits + misses else 0.0,
            "cache_evictions": CSTAT["cache_evictions"],
            "cache_expired": CSTAT["cache_expired"],
            "cache_invalidations": CSTAT["cache_invalidations"],
            "cache_ttl_sec": CACHE_TTL, "cache_max": CACHE_MAX,
            "detail_cache_size": len(ENGINE["detail_cache"]),
            "detail_hits": CSTAT["detail_hits"], "detail_misses": CSTAT["detail_misses"],
            "reason_cache_size": len(ENGINE["reason_cache"]),
            "reason_hits": CSTAT["reason_hits"], "reason_misses": CSTAT["reason_misses"],
            "perf": {"samples": len(perf),
                     "p50_ms": _pct([p[0] for p in perf], 50),
                     "p95_ms": _pct([p[0] for p in perf], 95),
                     "p99_ms": _pct([p[0] for p in perf], 99),
                     "phases_p95_ms": phases}}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
