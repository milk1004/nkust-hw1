# svm_numpy_sgd.py
# 純 NumPy 線性 SVM（Hinge Loss + L2 正則）訓練與推論
# 支援 SGD 或 Mini-batch；重點標示 w* = w + Δw

import numpy as np
from typing import Tuple

def standardize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-8
    return (X - mu) / std, mu, std

class LinearSVM:
    """
    目標:
      L(w,b) = (lambda/2)||w||^2 + (1/m) * sum_i max(0, 1 - y_i (x_i^T w + b))
    其中 y_i ∈ {+1, -1}
    """
    def __init__(self, dim: int, reg_lambda: float = 1e-3):
        self.w = np.zeros(dim)    # 權重
        self.b = 0.0              # 偏置
        self.reg_lambda = reg_lambda

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, 1, -1)

    def hinge_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        margins = 1 - y * self.decision_function(X)
        return (self.reg_lambda / 2.0) * np.dot(self.w, self.w) + np.maximum(0, margins).mean()

    def step(self, Xb: np.ndarray, yb: np.ndarray, lr: float):
        """
        對一個 mini-batch 執行一次梯度/次梯度更新
        Δw = -η ∇_w L,  w ← w + Δw
        """
        m = Xb.shape[0]
        scores = Xb @ self.w + self.b
        margins = 1 - yb * scores
        active = margins > 0  # 違反間隔者

        # 次梯度：∇_w L = λ w + (1/m) * sum_{i∈active} (-y_i x_i)
        grad_w = self.reg_lambda * self.w
        if np.any(active):
            grad_w += (- (yb[active, None] * Xb[active]).sum(axis=0)) / m

        # 對 b 的次梯度：∇_b L = (1/m) * sum_{i∈active} (-y_i)
        grad_b = 0.0
        if np.any(active):
            grad_b = (-(yb[active].sum()) / m)

        # --- 關鍵更新：w* = w + Δw ---
        delta_w = -lr * grad_w
        delta_b = -lr * grad_b

        self.w = self.w + delta_w
        self.b = self.b + delta_b

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 20, lr: float = 1e-2, batch_size: int = 1, verbose: bool = True):
        n = X.shape[0]
        for ep in range(1, epochs + 1):
            idx = np.random.permutation(n)
            Xs, ys = X[idx], y[idx]

            # Mini-batch 迭代
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                self.step(Xs[start:end], ys[start:end], lr)

            if verbose:
                loss = self.hinge_loss(X, y)
                pred = self.predict(X)
                acc = (pred == y).mean()
                print(f"[Epoch {ep:02d}] loss={loss:.4f} acc={acc:.3f} ||w||={np.linalg.norm(self.w):.3f}")

# --- Demo（合成資料） ---
if __name__ == "__main__":
    np.random.seed(0)
    n_per_class, d = 200, 2
    X_pos = np.random.randn(n_per_class, d) + np.array([2.0, 2.0])
    X_neg = np.random.randn(n_per_class, d) + np.array([-2.0, -2.0])
    X = np.vstack([X_pos, X_neg])
    y = np.hstack([np.ones(n_per_class), -np.ones(n_per_class)])

    X, mu, std = standardize(X)

    svm = LinearSVM(dim=d, reg_lambda=1e-2)
    svm.fit(X, y, epochs=20, lr=5e-2, batch_size=32, verbose=True)

    # 測試預測
    pred = svm.predict(X)
    print("Train accuracy:", (pred == y).mean())