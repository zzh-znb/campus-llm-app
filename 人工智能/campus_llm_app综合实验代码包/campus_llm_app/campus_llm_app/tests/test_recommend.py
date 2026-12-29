"""ml/recommend.py 单元测试(仅标准库 unittest + numpy)。

运行(在代码包根目录):
    py -3.14 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))

import recommend as RC  # noqa: E402


class TestItemKNNTopK(unittest.TestCase):
    """回归测试: topk 截断后的相似度矩阵应保持对称, 且对角线为 0。"""

    def _R(self):
        return np.array([
            [1, 1, 1, 0, 0, 0],
            [1, 1, 0, 1, 0, 0],
            [1, 0, 1, 0, 1, 0],
            [0, 1, 0, 1, 1, 0],
            [0, 0, 1, 0, 1, 1],
            [0, 0, 0, 0, 1, 1],
        ], dtype=np.float32)

    def test_similarity_is_symmetric_after_topk(self):
        knn = RC.ItemKNN(topk=2).fit(self._R())
        S = knn.similarity()

        np.testing.assert_allclose(S, S.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(S), 0.0, atol=1e-12)
        self.assertEqual(S.shape, (6, 6))

    def test_old_rowwise_truncation_was_asymmetric(self):
        """证明该用例能区分旧实现: 按行截断(不并集)时矩阵不对称。"""
        knn = RC.ItemKNN(topk=2).fit(self._R())
        raw = knn.S_.copy()
        keep = np.argsort(raw, axis=1)[:, ::-1][:, :2]
        mask = np.zeros(raw.shape, dtype=bool)
        rows = np.repeat(np.arange(raw.shape[0]), keep.shape[1])
        mask[rows, keep.ravel()] = True
        raw_masked = np.where(mask, raw, 0.0)

        self.assertFalse(np.allclose(raw_masked, raw_masked.T, atol=1e-9))
        # 修复后的矩阵至少包含旧实现保留的全部边(只增不减)
        S = knn.similarity()
        self.assertTrue(np.all(S[mask & (raw > 0)] > 0))

    def test_score_shape(self):
        R = self._R()
        knn = RC.ItemKNN(topk=3).fit(R)
        S = knn.score(R)
        self.assertEqual(S.shape, (6, 6))


class TestMFUpdate(unittest.TestCase):
    """回归测试: MF 的 Q 梯度使用更新前的 P[i], 而非刚更新的 P[i]。"""

    def test_q_update_uses_pre_update_p(self):
        R = np.array([[1.0]], dtype=np.float32)
        k, lr, lam, seed = 2, 0.5, 0.1, 7
        m = RC.MF(k=k, epochs=1, lr=lr, lam=lam, seed=seed).fit(R)

        rng = np.random.default_rng(seed)
        P0 = rng.normal(0, 0.1, (1, k))
        Q0 = rng.normal(0, 0.1, (1, k))
        err = 1.0 - P0[0] @ Q0[0]
        P1 = P0[0] + lr * (err * Q0[0] - lam * P0[0])
        Q1 = Q0[0] + lr * (err * P0[0] - lam * Q0[0])  # 旧 P0

        np.testing.assert_allclose(m.P_[0], P1, atol=1e-12)
        np.testing.assert_allclose(m.Q_[0], Q1, atol=1e-12)

        q_wrong = Q0[0] + lr * (err * P1 - lam * Q0[0])  # 旧实现: 用新 P1
        self.assertFalse(np.allclose(Q1, q_wrong, atol=1e-6))

    def test_score_shape(self):
        R = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.float32)
        m = RC.MF(k=2, epochs=2, seed=1).fit(R)
        self.assertEqual(m.score(R).shape, R.shape)


class TestSocialMFUpdate(unittest.TestCase):
    """回归测试: 社交项为全量同步 Laplacian 更新, 梯度系数 2*alpha。"""

    def _W(self):
        W = np.zeros((3, 3), dtype=float)
        W[0, 1] = W[1, 0] = 1.0
        W[1, 2] = W[2, 1] = 0.5
        return W

    def test_social_step_is_synchronous_laplacian(self):
        """R 全 0 时只有社交项: P1 = P0 + lr*2*alpha*(D*P0 - W@P0), Q 不变。"""
        R = np.zeros((3, 2), dtype=np.float32)
        W = self._W()
        k, lr, lam, alpha, seed = 2, 0.1, 0.05, 0.6, 3
        m = RC.SocialMF(k=k, epochs=1, lr=lr, lam=lam, alpha=alpha, seed=seed).fit(R, W)

        rng = np.random.default_rng(seed)
        P0 = rng.normal(0, 0.1, (3, k))
        Q0 = rng.normal(0, 0.1, (2, k))
        D = W.sum(axis=1)
        P1 = P0 + lr * 2.0 * alpha * (D[:, None] * P0 - W @ P0)

        np.testing.assert_allclose(m.P_, P1, atol=1e-12)
        np.testing.assert_allclose(m.Q_, Q0, atol=1e-12)
        # 所有有社交边的用户都被更新(旧实现只在行循环内更新当行, 这里对齐检查)
        self.assertTrue(np.all(np.abs(m.P_ - P0).sum(axis=1) > 1e-8))
        # 与不带系数 2 的更新不同
        P1_half = P0 + lr * alpha * (D[:, None] * P0 - W @ P0)
        self.assertFalse(np.allclose(P1, P1_half, atol=1e-9))
        # 与按行异步更新不同: 同步更新用同一 P0 快照; 异步第 1 行已改后会影响第 2 行
        P_async = P0.copy()
        for i in range(3):
            P_async[i] += lr * 2.0 * alpha * (D[:, None] * P_async - W @ P_async)[i]
        self.assertFalse(np.allclose(P1, P_async, atol=1e-9))

    def test_data_step_then_social_step(self):
        """两步顺序: 先逐交互 SGD(Q 用旧 P), 再社交同步更新。"""
        R = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        W = self._W()
        k, lr, lam, alpha, seed = 2, 0.1, 0.05, 0.6, 5
        m = RC.SocialMF(k=k, epochs=1, lr=lr, lam=lam, alpha=alpha, seed=seed).fit(R, W)

        rng = np.random.default_rng(seed)
        P = rng.normal(0, 0.1, (3, k))
        Q = rng.normal(0, 0.1, (2, k))
        for i in range(3):
            for j in np.where(R[i] > 0)[0]:
                err = R[i, j] - P[i] @ Q[j]
                p_old = P[i].copy()
                P[i] += lr * (err * Q[j] - lam * P[i])
                Q[j] += lr * (err * p_old - lam * Q[j])
        D = W.sum(axis=1)
        P = P + lr * 2.0 * alpha * (D[:, None] * P - W @ P)

        np.testing.assert_allclose(m.P_, P, atol=1e-12)
        np.testing.assert_allclose(m.Q_, Q, atol=1e-12)

    def test_score_shape(self):
        R = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.float32)
        W = np.array([[0, 1.0], [1.0, 0]], dtype=float)
        m = RC.SocialMF(k=2, epochs=2, seed=1).fit(R, W)
        self.assertEqual(m.score(R).shape, R.shape)


class TestBaselinesBasic(unittest.TestCase):
    """评测函数的基础行为与输出形状。"""

    def test_precision_recall_range(self):
        rng = np.random.default_rng(0)
        R = (rng.random((5, 8)) < 0.4).astype(np.float32)
        Rtr = R.copy()
        mask = rng.random(R.shape) < 0.2
        Rte = (R * mask).astype(np.float32)
        Rtr = R - Rte
        S = np.random.default_rng(1).random(R.shape).astype(np.float32)
        p = RC.precision_at_k(Rtr, Rte, S, k=3)
        r = RC.recall_at_k(Rtr, Rte, S, k=3)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)
        self.assertGreaterEqual(r, 0.0)
        self.assertLessEqual(r, 1.0)

    def test_popularity_score_shape(self):
        R = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.float32)
        pop = RC.Popularity().fit(R)
        self.assertEqual(pop.score(R).shape, R.shape)


class TestColdStartSocialMF(unittest.TestCase):
    """冷启动改进: 社交邻居热启动 + 热度回退混合。"""

    def _data(self):
        R = np.zeros((5, 4), dtype=np.float32)
        R[0, [0, 1, 2]] = 1.0   # n=3, 非冷启动
        R[1, [0, 1]] = 1.0      # n=2, 冷启动(有社交边)
        R[2, [2]] = 1.0         # n=1, 冷启动(无社交边 -> 热启动不改变)
        R[3, []] = 1.0          # 无交互
        R[4, [1, 2, 3]] = 1.0   # n=3
        W = np.zeros((5, 5), dtype=float)
        W[3, 0] = W[0, 3] = 3.0
        W[3, 1] = W[1, 3] = 1.0
        return R, W

    def _mf_base(self, R, k=2, epochs=2, seed=7):
        rng = np.random.default_rng(seed)
        n, m = R.shape
        P = rng.normal(0, 0.1, (n, k))
        Q = rng.normal(0, 0.1, (m, k))
        lr, lam = 0.01, 0.05
        for _ in range(epochs):
            for i in range(n):
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - P[i] @ Q[j]
                    p_old = P[i].copy()
                    P[i] += lr * (err * Q[j] - lam * P[i])
                    Q[j] += lr * (err * p_old - lam * Q[j])
        return P, Q

    def test_plain_variant_equals_mf(self):
        R, W = self._data()
        m1 = RC.ColdStartSocialMF(k=2, epochs=3, seed=7, warm=False, blend=False).fit(R, W)
        m2 = RC.MF(k=2, epochs=3, seed=7).fit(R)
        np.testing.assert_allclose(m1.P_, m2.P_, atol=1e-12)
        np.testing.assert_allclose(m1.score(R), m2.score(R), atol=1e-12)

    def test_warm_replaces_cold_user_p_with_neighbor_mean(self):
        R, W = self._data()
        m = RC.ColdStartSocialMF(k=2, epochs=2, seed=7, warm=True, blend=False).fit(R, W)
        P0, Q0 = self._mf_base(R)

        exp_P = P0.copy()
        deg = W.sum(axis=1)
        for i in np.where((R > 0).sum(axis=1) < 3)[0]:
            if deg[i] > 0:
                exp_P[i] = (W[i] @ P0) / deg[i]
        np.testing.assert_allclose(m.P_, exp_P, atol=1e-12)
        np.testing.assert_allclose(m.Q_, Q0, atol=1e-12)
        # user0 非冷启动(3 条)不变
        np.testing.assert_allclose(m.P_[0], P0[0], atol=1e-12)
        # user3 无交互且连到 0(权重 3) 与 1(权重 1): 应为加权平均而非简单平均
        np.testing.assert_allclose(m.P_[3], (3 * P0[0] + P0[1]) / 4.0, atol=1e-12)
        self.assertFalse(np.allclose(m.P_[3], (P0[0] + P0[1]) / 2.0, atol=1e-6))
        # user2 无社交边(deg=0) 保持原 P, 不应被置 0
        np.testing.assert_allclose(m.P_[2], P0[2], atol=1e-12)

    def test_warm_false_keeps_p(self):
        R, W = self._data()
        m = RC.ColdStartSocialMF(k=2, epochs=2, seed=7, warm=False, blend=False).fit(R, W)
        P0, _ = self._mf_base(R)
        np.testing.assert_allclose(m.P_, P0, atol=1e-12)

    def test_warm_without_w_raises(self):
        R, _ = self._data()
        with self.assertRaises(ValueError):
            RC.ColdStartSocialMF(k=2, epochs=1, seed=7, warm=True).fit(R)

    def test_blend_fallback_formula(self):
        R, W = self._data()
        base = RC.ColdStartSocialMF(k=2, epochs=2, seed=7, warm=False, blend=False).fit(R, W)
        bl = RC.ColdStartSocialMF(k=2, epochs=2, seed=7, warm=False, blend=True, gamma=1.0).fit(R, W)
        S0, S = base.score(R), bl.score(R)

        pop = R.sum(axis=0).astype(float)
        pop_n = (pop - pop.min()) / (pop.max() - pop.min() + 1e-9)

        # n=0 -> beta=1 -> 完全热度回退
        np.testing.assert_allclose(S[3], pop_n, atol=1e-12)
        # n>=min_inter -> beta=0 -> 与纯 MF 分数逐元素相同
        np.testing.assert_allclose(S[0], S0[0], atol=1e-12)
        np.testing.assert_allclose(S[4], S0[4], atol=1e-12)
        # n=2, min_inter=3 -> beta=1/3
        s = S0[1]
        s_n = (s - s.min()) / (s.max() - s.min() + 1e-9)
        np.testing.assert_allclose(S[1], (2.0 / 3.0) * s_n + (1.0 / 3.0) * pop_n, atol=1e-12)
        # n=1 -> beta=2/3
        s = S0[2]
        s_n = (s - s.min()) / (s.max() - s.min() + 1e-9)
        np.testing.assert_allclose(S[2], (1.0 / 3.0) * s_n + (2.0 / 3.0) * pop_n, atol=1e-12)
        # 非冷启动用户的排序完全不变
        self.assertTrue(np.array_equal(np.argsort(S[0])[::-1], np.argsort(S0[0])[::-1]))
        self.assertTrue(np.array_equal(np.argsort(S[4])[::-1], np.argsort(S0[4])[::-1]))

    def test_blend_gamma_zero_is_pure_cf(self):
        R, W = self._data()
        m0 = RC.ColdStartSocialMF(k=2, epochs=2, seed=7, warm=False, blend=False).fit(R, W)
        m1 = RC.ColdStartSocialMF(k=2, epochs=2, seed=7, warm=False, blend=True, gamma=0.0).fit(R, W)
        np.testing.assert_allclose(m1.score(R), m0.score(R), atol=1e-12)

    def test_score_shape_with_warm_and_blend(self):
        R, W = self._data()
        m = RC.ColdStartSocialMF(k=2, epochs=2, seed=7, warm=True, blend=True).fit(R, W)
        self.assertEqual(m.score(R).shape, R.shape)


if __name__ == "__main__":
    unittest.main()
