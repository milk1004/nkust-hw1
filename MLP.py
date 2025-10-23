# mlp_numpy_from_scratch.py
# 純 NumPy MLP（二層：in -> hidden -> out），Softmax 交叉熵，含 L2 正則
# 反向傳播手刻，清楚展現 W* = W + ΔW

import numpy as np
from typing import Tuple

def standardize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-8
    return (X - mu) / std, mu, std

def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    Y = np.zeros((y.shape[0], num_classes))
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y

def relu(z):
    return np.maximum(0, z)

def relu_grad(z):
    return (z > 0).astype(z.dtype)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    expz = np.exp(z)
    return expz / (expz.sum(axis=1, keepdims=True) + 1e-12)

class MLP:
    """
    結構：
      h = ReLU(X W1 + b1)
      yhat = softmax(h W2 + b2)
    損失：
      L = CE(y, yhat) + (lambda/2)(||W1||^2 + ||W2||^2)
    """
    def __init__(self, in_dim: int, hidden: int, out_dim: int, reg_lambda: float = 1e-4):
        # Xavier/He 混合簡化初始化
        limit1 = np.sqrt(6 / (in_dim + hidden))
        limit2 = np.sqrt(6 / (hidden + out_dim))
        self.W1 = np.random.uniform(-limit1, limit1, (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = np.random.uniform(-limit2, limit2, (hidden, out_dim))
        self.b2 = np.zeros(out_dim)
        self.reg_lambda = reg_lambda

    def forward(self, X):
        z1 = X @ self.W1 + self.b