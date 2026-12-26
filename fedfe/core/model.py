"""样本分派与个性化模型。量化策略由调用方逐轮选择。"""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from fedfe.range_check.policy import DEFAULT_SCALE as SCALE, LIMIT, MINIMUM, encode

N = 5


def check(test, msg):
    if not test:
        raise ValueError(msg)


def split_counts(total, p):
    # 最大余数分配，同一类样本分完且不重复。
    target = p * total
    counts = np.floor(target).astype(int)
    counts[np.argsort(-(target - counts), kind="stable")[: total - counts.sum()]] += 1
    return counts


def make_data(ds, split, seed, full_pool=False, alpha=0.5):
    n = N
    check(ds in ("WDBC", "Digits") and split in ("iid", "non_iid"), "配置错误")
    check(np.isfinite(alpha) and alpha > 0, "Dirichlet 参数需要为正有限数")
    # 加载方式与 sklearn.load_*(return_X_y=True) 相同。WDBC 的恶性标签重新编码为 1。
    if ds == "WDBC":
        X, y = load_breast_cancer(return_X_y=True)
        y = 1 - y
    else:
        X, y = load_digits(return_X_y=True)
        X = X / 16.0
    classes = np.unique(y)
    ids = np.arange(len(y))
    a, b = train_test_split(ids, test_size=0.2, random_state=seed, stratify=y)
    # 默认保留旧划分以复核配对数据，留出的样本不用于训练或标准化。
    held_out = np.array([], dtype=int)
    if not full_pool:
        a, held_out = train_test_split(a, test_size=0.10, random_state=seed + 3000, stratify=y[a])
    rng = np.random.default_rng(seed + 1000)
    # 先固定留出集，再为每一类抽取客户端比例，训练与测试按同一比例分派。
    for trial in range(10000):
        P = (
            np.ones((len(classes), n)) / n
            if split == "iid"
            else rng.dirichlet(np.full(n, float(alpha)), size=len(classes))
        )
        allot = np.stack([split_counts(int(np.sum(y[a] == c)), p) for c, p in zip(classes, P)])
        if min(allot.sum(axis=0)) >= min(25, len(a) // (2 * n)):
            break
    else:
        raise ValueError(
            f"{ds} seed={seed} alpha={alpha} 无法满足每站点至少 25 条训练记录，请调大 alpha"
        )
    train = [[] for _ in range(n)]
    test = [[] for _ in range(n)]
    for pool, clients in [(a, train), (b, test)]:
        for c, p in zip(classes, P):
            sel = rng.permutation(pool[y[pool] == c])
            counts = split_counts(len(sel), p)
            parts = np.split(sel, np.cumsum(counts)[:-1])
            for i, part in enumerate(parts):
                clients[i].extend(part.tolist())
    check(sorted(sum(train, []) + sum(test, []) + list(held_out)) == ids.tolist(), "重复或漏样本")
    check(set(sum(train, [])) == set(a) and set(sum(test, [])) == set(b), "训练测试污染")
    local = []
    for i, (a1, b1) in enumerate(zip(train, test)):
        check(len(a1) > 0 and len(b1) > 0, "空客户端")
        xtr, xts = X[a1], X[b1]
        if ds == "WDBC":
            scale = StandardScaler().fit(xtr)
            xtr, xts = scale.transform(xtr), scale.transform(xts)
        local.append((xtr, y[a1], xts, y[b1]))
    return local


def initial(local, ds, seed):
    rng = np.random.default_rng(seed + 2000)
    p = local[0][0].shape[1]
    c = 1 if ds == "WDBC" else 10

    def glorot(m, k):
        return rng.uniform(-1.0, 1.0, (m, k)) * np.sqrt(6.0 / (m + k))

    A = glorot(p, 16)
    H = glorot(16, c)
    return H, [(A.copy(), np.zeros(16), np.zeros(c)) for _ in local]


def prob(v):
    if v.shape[1] == 1:
        return 1 / (1 + np.exp(-np.clip(v, -80, 80)))
    t = np.exp(v - v.max(axis=1, keepdims=True))
    return t / t.sum(axis=1, keepdims=True)


def site_step(data, H, priv):
    X, y, _, _ = data
    A, a, b = priv
    z = np.tanh(X @ A + a)
    target = y[:, None] if H.shape[1] == 1 else np.eye(H.shape[1])[y]
    hi = H.copy()
    for _ in range(3):
        g = (prob(z @ hi + b) - target) / len(y)
        hi = hi - 0.15 * z.T @ g
        b = b - 0.15 * g.sum(axis=0)
    g = (prob(z @ hi + b) - target) / len(y)
    da = (g @ hi.T) * (1 - z * z)
    return (hi - H).ravel(), (A - 0.10 * X.T @ da, a - 0.10 * da.sum(axis=0), b)


def local_updates(local, H, priv):
    delta, new = zip(*(site_step(data, H, p) for data, p in zip(local, priv, strict=True)))
    delta = np.stack(delta)
    check(np.isfinite(delta).all(), "非有限值")
    return delta, list(new)


def quantize(delta, scale=SCALE):
    """Round only. Use encode_round(mode="legacy") for archived clipped runs."""
    return encode(delta, scale)


def evaluate(local, H, priv):
    # 独立本地模型有各自的分类矩阵。其余方案共用同一分类矩阵。
    heads = [H] * len(local) if H.ndim == 2 else H
    c = 2 if H.shape[-1] == 1 else H.shape[-1]
    confusion = np.zeros((c, c), int)
    scores = []
    for (_, _, x, y), (A, a, b), head in zip(local, priv, heads, strict=True):
        p = prob(np.tanh(x @ A + a) @ head + b)
        pred = (p[:, 0] >= 0.5).astype(int) if c == 2 else p.argmax(axis=1)
        np.add.at(confusion, (y, pred), 1)
        scores.append((pred == y).mean())
    diag = np.diag(confusion)
    return dict(
        accuracy=diag.sum() / confusion.sum(),
        macro_f1=np.mean(2 * diag / np.maximum(confusion.sum(0) + confusion.sum(1), 1)),
        mean_site_accuracy=np.mean(scores),
        min_site_accuracy=min(scores),
    )
