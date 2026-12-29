"""app/main.py 接口单元测试(仅标准库 unittest + fastapi TestClient, 强制 mock 后端不联网)。

运行(在代码包根目录):
    py -3.14 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient  # noqa: E402

import app.main as M  # noqa: E402
import llm_client as LC  # noqa: E402


class TestRecommendAPI(unittest.TestCase):
    """必做 5 后端: 推荐过滤已交互内容, 并给出可逐项回查的事实依据。"""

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
        M.ENGINE["audit"].clear()

    def _rec(self, uid, k=10):
        r = self.client.get("/api/recommend", params={"user_id": uid, "k": k})
        self.assertEqual(r.status_code, 200)
        return r.json()

    def test_recommend_excludes_interacted_items(self):
        # F-10 回归: 原实现写 R[i,j] > 0 把已交互内容当候选, 现应只推 R[i,j] == 0 的未读内容
        uid = "u0101"
        i = int(uid[1:]) - 1
        hist = set(np.where(M.R[i] > 0)[0].tolist())
        body = self._rec(uid, 10)
        self.assertEqual(len(body), 10)
        scores = []
        for x in body:
            j = int(x["item_id"][1:]) - 1
            self.assertEqual(M.R[i, j], 0, f"已交互内容 {x['item_id']} 不应被推荐")
            self.assertNotIn(j, hist)
            self.assertNotIn(x["item_id"], {f"i{h + 1:04d}" for h in hist})
            scores.append(x["score"])
        self.assertEqual(scores, sorted(scores, reverse=True), "推荐应按 score 降序")

    def test_user_with_all_items_interacted_gets_empty_list(self):
        # u0001 已交互全部 60 条 → 没有未读候选, 应返回空列表而不是把已读内容当推荐
        self.assertEqual(int((M.R[0] > 0).sum()), 60)
        self.assertEqual(self._rec("u0001", 10), [])

    def test_reason_detail_matches_raw_data(self):
        uid = "u0101"
        i = int(uid[1:]) - 1
        body = self._rec(uid, 10)
        self.assertTrue(body)
        sim = M.ENGINE["sim"]
        hist = np.where(M.R[i] > 0)[0]
        for x in body:
            j = int(x["item_id"][1:]) - 1
            d = x["reason_detail"]
            self.assertEqual(set(x.keys()),
                             {"item_id", "title", "category", "score", "reason", "reason_detail"})
            # 1) 同类别已交互条数/样例可回查
            self.assertEqual(d["same_category"]["category"], x["category"])
            exp_same = [h for h in hist
                        if M.ITEM_BY_ID[f"i{h + 1:04d}"]["category"] == x["category"]]
            self.assertEqual(d["same_category"]["count"], len(exp_same))
            for s in d["same_category"]["items"]:
                self.assertIn(s["item_id"], {f"i{h + 1:04d}" for h in exp_same})
                self.assertEqual(M.ITEM_BY_ID[s["item_id"]]["title"], s["title"])
                self.assertEqual(M.ITEM_BY_ID[s["item_id"]]["category"], x["category"])
            # 2) 相似历史内容 = ItemKNN 相似度 top2, 且确实已交互、相似度为真实值
            exp_sim = sorted(((float(sim[j, h]), int(h)) for h in hist if float(sim[j, h]) > 0),
                             key=lambda t: (-t[0], t[1]))[:2]
            self.assertEqual([s["item_id"] for s in d["similar_items"]],
                             [f"i{h + 1:04d}" for _, h in exp_sim])
            for s, (val, h) in zip(d["similar_items"], exp_sim):
                self.assertAlmostEqual(s["similarity"], round(val, 4), places=4)
                self.assertIn(s["item_id"], {f"i{k + 1:04d}" for k in hist})
                self.assertGreater(s["similarity"], 0)
            # 3) 社交好友: 有社交边且交互过该候选内容
            nb = [int(n) for n in np.where(M.W[i] > 0)[0] if M.R[n, j] > 0]
            self.assertEqual(d["social_neighbors"]["count"], len(nb))
            for u in d["social_neighbors"]["users"]:
                n = int(u["user_id"][1:]) - 1
                self.assertIn(n, nb)
                self.assertAlmostEqual(u["weight"], round(float(M.W[i, n]), 4), places=4)
            # 4) basis 标记与事实一致; reason 由 LLM 基于 summary 改写(此处置 mock, 应包含 summary)
            self.assertIn("category", d["basis"])
            self.assertEqual("item_similarity" in d["basis"], bool(d["similar_items"]))
            self.assertEqual("same_category" in d["basis"], d["same_category"]["count"] > 0)
            self.assertEqual("social" in d["basis"], d["social_neighbors"]["count"] > 0)
            self.assertTrue(d["summary"])
            self.assertIn(d["summary"], x["reason"])

    def test_cold_user_reason_still_verifiable(self):
        # u0320 零交互: 相似历史/同类历史都为空, 依据退化为社交好友或纯分类, 不得编造
        body = self._rec("u0320", 5)
        self.assertEqual(len(body), 5)
        for x in body:
            d = x["reason_detail"]
            self.assertEqual(d["similar_items"], [])
            self.assertEqual(d["same_category"]["count"], 0)
            self.assertEqual("same_category" in d["basis"], False)
            self.assertIn("category", d["basis"])
            self.assertIn(d["summary"], x["reason"])

    def test_recommend_cache_and_errors(self):
        a = self._rec("u0101", 5)
        self.assertIn("u0101:5", M.ENGINE["cache"])
        self.assertEqual(self._rec("u0101", 5), a)
        M.ENGINE["cache"].clear()
        self.assertEqual(self._rec("u0101", 5), a, "清缓存后重算结果应一致(无随机性)")
        self.assertEqual(
            self.client.get("/api/recommend", params={"user_id": "u9999"}).status_code, 404)
        self.assertEqual(
            self.client.post("/api/login", json={"user_id": "u9999"}).status_code, 404)


class TestPublishAPI(unittest.TestCase):
    """审核接口: audit 永远只返回三字段, 证据可回溯; 短文本 400。"""

    @classmethod
    def setUpClass(cls):
        M.ENGINE["llm"] = LC.LLMClient(backend="mock")
        cls._ctx = TestClient(M.app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._ctx.__exit__(None, None, None)

    def setUp(self):
        M.ENGINE["audit"].clear()

    def test_publish_returns_three_field_audit(self):
        cases = [("低价出售第三章课后题答案，需要的私聊", "ad", False),
                 ("今晚七点图书馆自习，有人一起吗", "normal", True)]
        for text, exp_label, exp_pub in cases:
            with self.subTest(text=text):
                r = self.client.post("/api/publish", json={"text": text})
                self.assertEqual(r.status_code, 200)
                b = r.json()
                self.assertEqual(set(b.keys()), {"audit", "published"})
                a = b["audit"]
                self.assertEqual(set(a.keys()), {"label", "confidence", "evidence"})
                self.assertEqual(a["label"], exp_label)
                self.assertEqual(b["published"], exp_pub)
                if exp_label == "normal":
                    self.assertEqual(a["evidence"], "")
                else:
                    self.assertTrue(a["evidence"])
                    self.assertIn(a["evidence"], text)
        logs = self.client.get("/api/audit", params={"limit": 10}).json()
        self.assertEqual(len(logs), 2)
        self.assertEqual(set(logs[-1].keys()), {"text", "label", "confidence", "evidence"})

    def test_short_text_rejected(self):
        r = self.client.post("/api/publish", json={"text": "短"})
        self.assertEqual(r.status_code, 400)

    def test_login_returns_user_id_and_name(self):
        r = self.client.post("/api/login", json={"user_id": "u0001"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"user_id": "u0001", "name": "用户0001"})


if __name__ == "__main__":
    unittest.main()
