"""全参与的浮点 FedAvg、FedProx 和独立本地模型。共享模型顺序为 H、A、a、b。"""

import numpy as np
from fedfe.core.model import prob, check


def gradients(params, features, labels):
    """平均交叉熵的四组梯度，均在同一更新前的参数上计算。"""
    head, encoder, hidden_bias, class_bias = params
    hidden = np.tanh(features @ encoder + hidden_bias)
    errors = prob(hidden @ head + class_bias)
    if head.shape[1] == 1:
        errors[:, 0] -= labels
    else:
        errors[np.arange(len(labels)), labels] -= 1.0
    errors /= len(labels)
    hidden_grad = (errors @ head.T) * (1 - hidden**2)
    return (
        hidden.T @ errors,
        features.T @ hidden_grad,
        hidden_grad.sum(axis=0),
        errors.sum(axis=0),
    )


def client_update(start, data, epochs, batch_size, lr, mu, shuffle_seed):
    """每家对自己的训练集做多轮本地 SGD。mu>0 时，以本轮公共起点为近端项中心。"""
    features, labels, _, _ = data
    params = start
    n = len(labels)
    size = min(n, batch_size) if batch_size else n
    rng = np.random.default_rng(shuffle_seed)
    for _ in range(epochs):
        order = rng.permutation(n) if size < n else np.arange(n)
        for begin in range(0, n, size):
            ids = order[begin : begin + size]
            grads = gradients(params, features[ids], labels[ids])
            params = tuple(
                theta - lr * (grad + mu * (theta - anchor))
                for theta, grad, anchor in zip(params, grads, start, strict=True)
            )
    check(all(np.isfinite(a).all() for a in params), "非有限本地参数，请检查学习率和近端系数")
    return params


def average_models(candidates, weights):
    """逐层按本地样本数加权平均，包含全部权重矩阵和偏置。"""
    check(
        len(candidates) == len(weights) and len(weights) > 0 and np.all(np.asarray(weights) > 0),
        "FedAvg 的模型和正样本量须一一对应",
    )
    return tuple(
        np.average(np.stack(layer), axis=0, weights=weights)
        for layer in zip(*candidates, strict=True)
    )


def fit_sites(head, private, data, method, seed, step, options):
    """返回各家本地模型。FedAvg 和 FedProx 共享完全相同的小批量顺序。"""
    independent = method == "local"
    mu = options.mu if method == "fedprox" else 0.0
    models = []
    for index, (state, site) in enumerate(zip(private, data, strict=True)):
        current = head[index] if independent else head
        models.append(
            client_update(
                (current, *state),
                site,
                options.epochs,
                options.batch_size,
                options.lr,
                mu,
                [seed, step, index],
            )
        )
    return models
