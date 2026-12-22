"""数据加载与切分。所有算法只依赖 numpy，便于学生逐行读懂。"""
import csv
import os
from collections import Counter, defaultdict

import numpy as np


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all(data_dir="data"):
    return {
        "users": _read(os.path.join(data_dir, "users.csv")),
        "items": _read(os.path.join(data_dir, "items.csv")),
        "social": _read(os.path.join(data_dir, "social.csv")),
        "inter": _read(os.path.join(data_dir, "interactions.csv")),
        "texts": _read(os.path.join(data_dir, "texts.csv")),
        "context": _read(os.path.join(data_dir, "context.csv")),
    }


def build_matrix(inter, n_users, n_items):
    """返回 0/1 隐式反馈矩阵 R (n_users x n_items)。"""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    iid = {f"i{j + 1:04d}": j for j in range(n_items)}
    for r in inter:
        R[uid[r["user_id"]], iid[r["item_id"]]] = 1.0
    return R


def train_test_split(rows, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def group_train_test_split(texts, test_ratio=0.25, seed=7):
    """按唯一文本分组的训练/测试划分, 防止同一文本跨集造成泄漏。

    data_audit.py 的核查显示: 900 条语料仅 121 条唯一文本, 行级随机划分下
    测试集 100% 的文本都在训练集出现过。这里以 text 字段为组, 整组进出,
    返回 (train_idx, test_idx) 行号列表, 与 train_test_split 的返回值类型一致。
    """
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, t in enumerate(texts):
        groups[t["text"]].append(i)
    keys = list(groups)
    order = rng.permutation(len(keys))
    target = int(round(len(texts) * test_ratio))
    test_groups, n_test = set(), 0
    for k in order:
        rows = groups[keys[k]]
        if test_groups and n_test + len(rows) > target:
            continue
        test_groups.add(k)
        n_test += len(rows)
    test_idx = sorted(i for k in test_groups for i in groups[keys[k]])
    train_idx = sorted(i for k in range(len(keys)) if k not in test_groups
                       for i in groups[keys[k]])
    return train_idx, test_idx


def resolve_text_label_conflicts(texts):
    """同一文本存在多个标签时按出现次数多数投票消歧(并列取字典序最小标签)。

    返回新的 dict 列表, 不修改入参; 只改写 label 字段, 其余字段原样保留。
    核查显示这可纠正全部 76 行 groupB 错标且不误伤 groupA 行。
    """
    votes = defaultdict(Counter)
    for t in texts:
        votes[t["text"]][t["label"]] += 1
    majority = {txt: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                for txt, c in votes.items()}
    return [{**t, "label": majority[t["text"]]} for t in texts]


def build_text_matrix(texts, ngram_max=2, min_df=1):
    """字符 n-gram 词袋特征(默认 1-gram + 2-gram), 返回 X, y, vocab, labels。

    原实现只统计了单字词袋, 与本函数注释“词袋 + 二元特征”不一致;
    现补齐字符二元组, 并可用 min_df 过滤低频特征。特征为二值出现(0/1)。
    """
    labels = sorted({t["label"] for t in texts})
    y = np.array([labels.index(t["label"]) for t in texts])
    docs, df = [], Counter()
    for t in texts:
        s = t["text"]
        grams = set()
        for n in range(1, ngram_max + 1):
            for i in range(len(s) - n + 1):
                grams.add(s[i:i + n])
        docs.append(grams)
        df.update(grams)
    vocab = {g: i for i, g in enumerate(
        sorted(g for g, c in df.items() if c >= min_df))}
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, grams in enumerate(docs):
        for g in grams:
            j = vocab.get(g)
            if j is not None:
                X[i, j] = 1.0
    return X, y, vocab, labels


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


def jaccard_matrix(R):
    """由交互矩阵估计用户相似度(社交关系的补充信号)。"""
    inter = R > 0
    n = R.shape[0]
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = inter[i], inter[j]
            denom = u.sum() + v.sum() - (u & v).sum()
            S[i, j] = S[j, i] = (u & v).sum() / denom if denom else 0.0
    return S


def group_users_by_dept(users):
    g = defaultdict(list)
    for u in users:
        g[u["dept"]].append(u["user_id"])
    return dict(g)