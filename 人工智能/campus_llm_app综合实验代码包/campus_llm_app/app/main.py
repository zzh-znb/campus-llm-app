"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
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

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "sim": None, "llm": llm_client.LLMClient(),
          "cache": {}, "audit": []}


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["sim"] = ENGINE["rec"].similarity()
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


def _reason_detail(i, j, it):
    """基于真实交互/社交数据构造可核验的推荐依据(不依赖模型, 可逐项回查)。

    三项事实:
      * similar_items: 该用户已交互内容中与候选内容最相似的至多 2 条(ItemKNN 截断对称相似度);
      * same_category: 该用户已交互内容中与候选同类的条数;
      * social_neighbors: 与用户 i 有社交边且交互过候选内容的邻居(至多列 3 个, count 为总数)。
    """
    cat = it["category"]
    hist = list(np.where(R[i] > 0)[0])
    same_cat = [h for h in hist if ITEM_BY_ID[f"i{h + 1:04d}"]["category"] == cat]
    sim = ENGINE.get("sim")
    if sim is None:
        sim = ENGINE["sim"] = ENGINE["rec"].similarity()
    similar = sorted(((float(sim[j, h]), h) for h in hist if float(sim[j, h]) > 0),
                     key=lambda x: (-x[0], x[1]))[:2]
    friends_all = sorted(((float(W[i, n]), n) for n in np.where(W[i] > 0)[0] if R[n, j] > 0),
                         key=lambda x: (-x[0], x[1]))
    friends = friends_all[:3]

    basis = ["category"]
    parts = []
    if similar:
        basis.insert(0, "item_similarity")
        titles = "、".join(
            f"《{ITEM_BY_ID[f'i{h + 1:04d}']['title']}》(相似度{round(s, 4)})"
            for s, h in similar)
        parts.append(f"与你交互过的{titles}相似")
    if same_cat:
        basis.append("same_category")
        parts.append(f"同属「{cat}」类别(你已交互 {len(same_cat)} 条)")
    if friends:
        basis.append("social")
        parts.append(f"社交好友 {'、'.join(f'u{n + 1:04d}' for _, n in friends)} 也交互过")
    if not parts:
        parts.append(f"属于「{cat}」分类（暂无同类历史或好友交互记录）")
    return {
        "basis": basis,
        "summary": "；".join(parts),
        "same_category": {
            "category": cat,
            "count": len(same_cat),
            "items": [{"item_id": f"i{h + 1:04d}", "title": ITEM_BY_ID[f"i{h + 1:04d}"]["title"]}
                      for h in same_cat[:3]],
        },
        "similar_items": [
            {"item_id": f"i{h + 1:04d}", "title": ITEM_BY_ID[f"i{h + 1:04d}"]["title"],
             "similarity": round(s, 4)} for s, h in similar
        ],
        "social_neighbors": {
            "count": len(friends_all),
            "users": [{"user_id": f"u{n + 1:04d}", "weight": round(w, 4)} for w, n in friends],
        },
    }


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
    return {"audit": res, "published": res["label"] == "normal"}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 未交互内容, 并附可核验的事实依据与一句解释。"""
    if user_id not in USER_IDS:
        raise HTTPException(404, "user not found")
    ck = f"{user_id}:{k}"
    if ck in ENGINE["cache"]:
        return JSONResponse(ENGINE["cache"][ck])
    i = int(user_id[1:]) - 1
    S = ENGINE["rec"].score(R)
    # 过滤掉该用户已经交互过的内容, 只保留未读候选(F-10: 原实现误写为 R[i, j] > 0)
    cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:k]
    out = []
    for j in cand:
        it = ITEM_BY_ID[f"i{j + 1:04d}"]
        detail = _reason_detail(i, j, it)
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": ENGINE["llm"].explain(user_id, it["title"], detail["summary"]),
                    "reason_detail": detail})
    ENGINE["cache"][ck] = out
    return JSONResponse(out)


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"])}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)