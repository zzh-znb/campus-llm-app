"""必做 4(第 12~13 天) 推荐接口性能优化回归测试。

覆盖: 批量预计算候选序与逐请求算法同序; 批量明细与逐条实现逐字段一致;
缓存命中/TTL 过期/LRU 淘汰/发布失效; 跨 k 复用明细与理由缓存; /api/stats 观测字段。
运行(在代码包根目录):
    py -3.14 -m unittest tests.test_perf -v
"""
import os
import sys
import time
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient  # noqa: E402

import app.main as M  # noqa: E402
import llm_client as LC  # noqa: E402


def _scalar_detail(i, j, it):
    """改造前 app/main.py `_reason_detail` 的逐条实现(参考版, 用于对账批量实现)。"""
    cat = it["category"]
    hist = list(np.where(M.R[i] > 0)[0])
    same_cat = [h for h in hist if M.ITEM_BY_ID[f"i{h + 1:04d}"]["category"] == cat]
    sim = M.ENGINE["sim"]
    similar = sorted(((float(sim[j, h]), h) for h in hist if float(sim[j, h]) > 0),
                     key=lambda x: (-x[0], x[1]))[:2]
    friends_all = sorted(((float(M.W[i, n]), n) for n in np.where(M.W[i] > 0)[0] if M.R[n, j] > 0),
                         key=lambda x: (-x[0], x[1]))
    friends = friends_all[:3]
    basis = ["category"]
    parts = []
    if similar:
        basis.insert(0, "item_similarity")
        titles = "、".join(
            f"《{M.ITEM_BY_ID[f'i{h + 1:04d}']['title']}》(相似度{round(s, 4)})" for s, h in similar)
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
            "items": [{"item_id": f"i{h + 1:04d}", "title": M.ITEM_BY_ID[f"i{h + 1:04d}"]["title"]}
                      for h in same_cat[:3]],
        },
        "similar_items": [
            {"item_id": f"i{h + 1:04d}", "title": M.ITEM_BY_ID[f"i{h + 1:04d}"]["title"],
             "similarity": round(s, 4)} for s, h in similar
        ],
        "social_neighbors": {
            "count": len(friends_all),
            "users": [{"user_id": f"u{n + 1:04d}", "weight": round(w, 4)} for w, n in friends],
        },
    }


class TestPerfOptimization(unittest.TestCase):
    """必做 4: 启动批量预计算 + 三层缓存 + 分阶段耗时统计。"""

    @classmethod
    def setUpClass(cls):
        M.ENGINE["llm"] = LC.LLMClient(backend="mock")
        cls._ctx = TestClient(M.app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._ctx.__exit__(None, None, None)

    def setUp(self):
        M.ENGINE["cache"].clear()
        M.ENGINE["detail_cache"].clear()
        M.ENGINE["reason_cache"].clear()
        M.ENGINE["audit"].clear()
        M.ENGINE["perf"].clear()
        for key in M.CSTAT:
            M.CSTAT[key] = 0
        self._ttl, self._max = M.CACHE_TTL, M.CACHE_MAX

    def tearDown(self):
        M.CACHE_TTL, M.CACHE_MAX = self._ttl, self._max

    def _rec(self, uid, k=10):
        r = self.client.get("/api/recommend", params={"user_id": uid, "k": k})
        self.assertEqual(r.status_code, 200)
        return r

    # ---------- 正确性: 批处理结果与逐请求实现完全一致 ----------
    def test_precomputed_topn_same_order_as_per_request_reference(self):
        S = M.ENGINE["score_all"]
        self.assertEqual(S.shape, (M.N_U, M.N_I))
        for i in list(range(0, M.N_U, 16)) + [318, 319]:
            ref_all = [j for j in np.argsort(S[i])[::-1] if M.R[i, j] == 0]
            got = M.ENGINE["topn"][i]
            self.assertEqual(got.tolist(), ref_all, f"user u{i + 1:04d} 候选序应与逐请求实现同序")
            for k in (5, 10, 20):
                self.assertLessEqual(len(got[:k]), k)

    def test_batch_details_equal_scalar_reference(self):
        # 覆盖: 有历史普通用户 / 历史很多的老用户 / 零交互冷启动用户 / 已交互满 60 条的用户
        for i in (0, 100, 101, 250, 319):
            cands = M.ENGINE["topn"][i][:20]
            got = M._reason_details(i, cands)
            self.assertEqual(len(got), len(cands))
            for j, d in zip(cands, got):
                ref = _scalar_detail(i, int(j), M.ITEM_BY_ID[f"i{int(j) + 1:04d}"])
                self.assertEqual(d, ref, f"u{i + 1:04d} -> i{int(j) + 1:04d} 批量明细应与逐条一致")
        # u0001 已交互全部 60 条: 无候选, 批量函数不应报错
        self.assertEqual(M._reason_details(0, M.ENGINE["topn"][0][:10]), [])

    def test_details_cached_matches_batch_and_reuses(self):
        cands = M.ENGINE["topn"][101][:5]
        fresh = M._details_cached(101, cands)
        self.assertEqual(M.CSTAT["detail_misses"], 5)
        again = M._details_cached(101, cands)
        self.assertEqual(M.CSTAT["detail_hits"], 5)
        self.assertEqual(M.CSTAT["detail_misses"], 5)
        self.assertEqual(again, fresh)
        for d in fresh:
            self.assertIsInstance(d["summary"], str)

    # ---------- 缓存行为: 命中 / TTL / LRU / 发布失效 / 跨 k 复用 ----------
    def test_cache_hit_returns_identical_bytes(self):
        a = self._rec("u0101", 10)
        self.assertEqual(len(M.ENGINE["cache"]), 1)
        self.assertIn("u0101:10", M.ENGINE["cache"])
        b = self._rec("u0101", 10)
        self.assertEqual(a.content, b.content)
        self.assertEqual(M.CSTAT["cache_misses"], 1)
        self.assertEqual(M.CSTAT["cache_hits"], 1)
        perf = list(M.ENGINE["perf"])
        self.assertEqual(len(perf), 2)
        self.assertEqual((perf[0][1], perf[1][1]), (0, 1), "perf 第 2 列 hit 标记: 首次 0, 再次 1")

    def test_ttl_expiry_recomputes(self):
        M.CACHE_TTL = 0.05
        a = self._rec("u0101", 5)
        self._rec("u0101", 5)
        self.assertEqual(M.CSTAT["cache_hits"], 1)
        time.sleep(0.08)
        b = self._rec("u0101", 5)
        self.assertEqual(M.CSTAT["cache_expired"], 1)
        self.assertEqual(M.CSTAT["cache_misses"], 2)
        self.assertEqual(a.content, b.content)

    def test_lru_eviction_keeps_recent(self):
        M.CACHE_MAX = 2
        for uid in ("u0101", "u0102", "u0103"):
            self._rec(uid, 5)
        self.assertEqual(len(M.ENGINE["cache"]), 2)
        self.assertEqual(M.CSTAT["cache_evictions"], 1)
        self.assertNotIn("u0101:5", M.ENGINE["cache"])
        self.assertIn("u0102:5", M.ENGINE["cache"])
        self.assertIn("u0103:5", M.ENGINE["cache"])
        self._rec("u0102", 5)                     # 命中并把 u0102 移到最近使用端
        self.assertEqual(M.CSTAT["cache_hits"], 1)
        self._rec("u0104", 5)                     # 再把最久未用的 u0103 淘汰
        self.assertIn("u0102:5", M.ENGINE["cache"])
        self.assertNotIn("u0103:5", M.ENGINE["cache"])

    def test_publish_invalidates_response_cache(self):
        self._rec("u0101", 5)
        self.assertEqual(len(M.ENGINE["cache"]), 1)
        r = self.client.post("/api/publish", json={"text": "今晚七点图书馆自习，有人一起吗"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(M.ENGINE["cache"]), 0)
        self.assertEqual(M.CSTAT["cache_invalidations"], 1)
        self._rec("u0101", 5)                      # 失效后重新计算, 结果不变
        self.assertEqual(M.CSTAT["cache_misses"], 2)

    def test_cross_k_reuses_detail_and_reason_caches(self):
        a = self._rec("u0101", 10).json()
        self.assertEqual((M.CSTAT["detail_misses"], M.CSTAT["reason_misses"]), (10, 10))
        b = self._rec("u0101", 5).json()
        # 响应缓存按 user:k 未命中; 但 5 条明细与理由全部复用, 无需再批量构造/调模型
        self.assertEqual(M.CSTAT["cache_misses"], 2)
        self.assertEqual((M.CSTAT["detail_hits"], M.CSTAT["detail_misses"]), (5, 10))
        self.assertEqual((M.CSTAT["reason_hits"], M.CSTAT["reason_misses"]), (5, 10))
        self.assertEqual(b, a[:5], "k=5 应是 k=10 的前 5 条(候选序一致)")
        self.assertIn("u0101:10", M.ENGINE["cache"])
        self.assertIn("u0101:5", M.ENGINE["cache"])

    # ---------- 观测: /api/stats 旧字段不变并新增性能字段 ----------
    def test_stats_exposes_perf_and_keeps_legacy_fields(self):
        for uid in ("u0101", "u0102"):
            self._rec(uid, 10)
        self._rec("u0101", 10)
        s = self.client.get("/api/stats").json()
        for key in ("users", "items", "interactions", "llm_backend", "llm_model",
                    "warm_sec", "cache_size"):
            self.assertIn(key, s)
        self.assertEqual((s["users"], s["items"], s["interactions"]), (320, 60, 5290))
        self.assertEqual(s["cache_hits"], 1)
        self.assertEqual(s["cache_misses"], 2)
        self.assertAlmostEqual(s["cache_hit_rate"], round(1 / 3, 4), places=4)
        self.assertEqual(s["perf"]["samples"], 3)
        for key in ("p50_ms", "p95_ms", "p99_ms"):
            self.assertIsNotNone(s["perf"][key])
            self.assertGreaterEqual(s["perf"][key], 0)
        self.assertEqual(set(s["perf"]["phases_p95_ms"]),
                         {"lookup", "detail", "explain", "render"})
        self.assertGreater(s["precompute_ms"], 0)
        self.assertEqual(s["detail_cache_size"], 20)
        self.assertEqual(s["reason_cache_size"], 20)


if __name__ == "__main__":
    unittest.main()
