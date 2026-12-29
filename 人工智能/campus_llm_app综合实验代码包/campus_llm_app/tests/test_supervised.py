"""ml/supervised.py 单元测试(仅标准库 unittest + numpy)。

运行(在代码包根目录):
    py -3.14 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))

import supervised as SV  # noqa: E402


class TestLogisticRegressionBiasGradient(unittest.TestCase):
    """回归测试: bias 梯度应与权重项同为按样本求和, 而非按样本平均。"""

    def test_one_step_matches_sum_gradient(self):
        X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        y = np.array([0, 1, 0, 2])
        lr, l2 = 0.1, 0.01
        m = SV.LogisticRegression(lr=lr, l2=l2, epochs=1).fit(X, y)

        Y = SV._onehot(y, 3)
        P = np.full_like(Y, 1.0 / 3.0)
        err = P - Y
        exp_w = -lr * (X.T @ err + l2 * np.zeros((2, 3)))
        exp_b_sum = -lr * err.sum(axis=0)
        exp_b_mean = -lr * err.mean(axis=0)

        np.testing.assert_allclose(m.w_, exp_w, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(m.b_, exp_b_sum, rtol=1e-10, atol=1e-12)
        # 旧实现(平均)与正确实现(求和)在 n=4 时差 4 倍, 不应再相等
        self.assertFalse(np.allclose(m.b_, exp_b_mean, rtol=1e-6, atol=1e-9))

    def test_bias_gradient_scale_is_sum_not_mean(self):
        rng = np.random.default_rng(0)
        X = rng.integers(0, 2, size=(30, 5)).astype(float)
        y = rng.integers(0, 4, size=30)
        lr = 0.05
        m = SV.LogisticRegression(lr=lr, epochs=1).fit(X, y)
        Y = SV._onehot(y, 4)
        err = np.full_like(Y, 0.25) - Y
        np.testing.assert_allclose(m.b_, -lr * err.sum(axis=0), rtol=1e-10, atol=1e-12)


class TestOtherSupervisedBasic(unittest.TestCase):
    def test_predict_shapes(self):
        X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        y = np.array([0, 1, 2, 2])
        for model in [SV.KNN(k=1), SV.GaussianNB(), SV.DecisionTree(max_depth=2)]:
            p = model.fit(X, y).predict(X)
            self.assertEqual(p.shape, (4,))


if __name__ == "__main__":
    unittest.main()
