import numpy as np


class NumPyKNN:
    def __init__(self, k=5, metric="euclidean"):
        if k < 1:
            raise ValueError("k must be at least 1")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric must be euclidean or manhattan")
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        if self.k > len(self.X):
            raise ValueError("k cannot be larger than the training set")
        if not np.isin(self.y, (0, 1)).all():
            raise ValueError("NumPyKNN requires binary labels encoded as 0 and 1")
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        predictions = []
        for row in X:
            if self.metric == "euclidean":
                distances = np.sqrt(np.sum((self.X - row) ** 2, axis=1))
            else:
                distances = np.sum(np.abs(self.X - row), axis=1)
            nearest = np.argsort(distances, kind="stable")[: self.k]
            labels = self.y[nearest]
            counts = np.bincount(labels.astype(int), minlength=2)
            if counts[0] == counts[1]:
                nearest_order = np.argsort(distances[nearest], kind="stable")
                predictions.append(int(labels[nearest_order[0]]))
            else:
                predictions.append(int(np.argmax(counts)))
        return np.asarray(predictions)


class NumPyLinearClassifier:
    def __init__(self, activation="sigmoid", learning_rate=0.05, epochs=500, seed=42):
        if activation not in (
            "step",
            "linear",
            "sigmoid",
            "tanh",
            "relu",
            "leaky_relu",
            "softsign",
        ):
            raise ValueError(
                "activation must be step, linear, sigmoid, tanh, relu, "
                "leaky_relu, or softsign"
            )
        self.activation = activation
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed

    def _activate(self, score):
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(score, -500, 500)))
        if self.activation == "tanh":
            return np.tanh(score)
        if self.activation == "linear":
            return score
        if self.activation == "relu":
            return np.maximum(score, 0.0)
        if self.activation == "leaky_relu":
            return np.where(score >= 0.0, score, 0.01 * score)
        if self.activation == "softsign":
            return score / (1.0 + np.abs(score))
        return (score >= 0).astype(float)

    def _activate_derivative(self, score):
        if self.activation == "sigmoid":
            output = self._activate(score)
            return output * (1.0 - output)
        if self.activation == "tanh":
            output = self._activate(score)
            return 1.0 - output**2
        if self.activation == "linear":
            return np.ones_like(score)
        if self.activation == "relu":
            return (score >= 0.0).astype(float)
        if self.activation == "leaky_relu":
            return np.where(score >= 0.0, 1.0, 0.01)
        if self.activation == "softsign":
            return 1.0 / (1.0 + np.abs(score)) ** 2
        return np.zeros_like(score)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(0.0, 0.01, X.shape[1])
        self.b = 0.0
        target = np.where(y > 0, 1.0, -1.0) if self.activation == "tanh" else y

        for _ in range(self.epochs):
            if self.activation == "step":
                for features, label in zip(X, target):
                    score = float(features @ self.w + self.b)
                    prediction = 1.0 if score >= 0.0 else 0.0
                    update = self.learning_rate * (label - prediction)
                    if update != 0.0:
                        self.w += update * features
                        self.b += update
            else:
                score = X @ self.w + self.b
                output = self._activate(score)
                gradient_output = 2.0 * (output - target) / len(X)
                gradient_score = gradient_output * self._activate_derivative(score)
                self.w -= self.learning_rate * (X.T @ gradient_score)
                self.b -= self.learning_rate * gradient_score.sum()
        return self

    def decision_scores(self, X):
        return np.asarray(X) @ self.w + self.b

    def predict(self, X):
        output = self._activate(self.decision_scores(X))
        threshold = {
            "sigmoid": 0.5,
            "relu": 0.5,
            "tanh": 0.0,
            "step": 0.0,
            "linear": 0.0,
            "leaky_relu": 0.0,
            "softsign": 0.0,
        }[self.activation]
        return (output >= threshold).astype(int)
