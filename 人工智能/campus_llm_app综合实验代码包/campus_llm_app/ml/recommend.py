"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def similarity(self):
        """返回 topk 截断后的对称物品相似度矩阵。

        原实现按行截断后直接使用: 若 i 把 j 视为近邻而 j 不把 i 视为近邻,
        S[i, j] 被保留而 S[j, i] 被置 0, 相似度矩阵不再对称。
        这里取两个方向的并集(任一侧进入 topk 即保留该边)后再截断,
        截断后的矩阵仍满足 S == S.T, 且对角线仍为 0。
        """
        S = self.S_.copy()
        if self.topk < S.shape[0]:
            keep = np.argsort(S, axis=1)[:, ::-1][:, :self.topk]
            mask = np.zeros(S.shape, dtype=bool)
            rows = np.repeat(np.arange(S.shape[0]), keep.shape[1])
            mask[rows, keep.ravel()] = True
            mask |= mask.T
            S[~mask] = 0.0
        return S

    def score(self, R):
        return R @ self.similarity()


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    # 先保存更新前的 P[i]: Q[j] 的梯度必须用旧 P[i] 计算,
                    # 否则同一次 SGD 内 Q 依赖的是刚更新的 P[i], 与梯度公式不符
                    p_old = self.P_[i].copy()
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * p_old - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_{i<j} W_ij * ||P_i - P_j||^2
    其中 W 为对称社交关系矩阵(无向边只计一次), alpha 控制社交正则强度。

    每 epoch 的更新:
      1) 数据项: 逐交互 SGD; Q[j] 的梯度使用更新前的 P[i];
      2) 社交项: 用该 epoch 的 P 快照做一次全量同步梯度下降。
         对 P_i 求导: grad = 2*alpha * sum_j W_ij (P_i - P_j)
                           = 2*alpha * (D_i * P_i - (W P)_i), D = W 1
    原实现只在用户 i 的行循环里就地改 P_i(按行异步), 且漏了系数 2。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        W = np.asarray(W, dtype=float)
        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    p_old = self.P_[i].copy()
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * p_old - self.lam * self.Q_[j])
            # 社交正则: 全量同步更新(Laplacian 形式), 使用同一 epoch 的 P 快照
            if self.alpha:
                P_old = self.P_.copy()
                lap = D[:, None] * P_old - W @ P_old
                self.P_ = P_old + self.lr * 2.0 * self.alpha * lap
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))