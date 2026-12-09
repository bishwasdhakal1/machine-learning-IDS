import numpy as np
from collections import Counter

def _softmax(scores):
    scores = scores - np.max(scores, axis=1, keepdims=True)
    exp = np.exp(np.clip(scores, -50, 50))
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)

class GaussianNaiveBayes:
    def fit(self, X, y):
        self.classes_, inverse = np.unique(y, return_inverse=True)
        n, d = X.shape
        self.means_ = np.zeros((len(self.classes_), d))
        self.vars_ = np.zeros_like(self.means_)
        self.log_priors_ = np.zeros(len(self.classes_))
        for i, cls in enumerate(self.classes_):
            rows = X[inverse == i]
            self.means_[i] = rows.mean(axis=0)
            self.vars_[i] = rows.var(axis=0) + 1e-6
            self.log_priors_[i] = np.log(max(len(rows) / n, 1e-12))
        return self

    def predict(self, X):
        scores = []
        for i in range(len(self.classes_)):
            var = self.vars_[i]
            log_likelihood = -0.5 * np.sum(
                np.log(2 * np.pi * var) + ((X - self.means_[i]) ** 2) / var, axis=1
            )
            scores.append(log_likelihood + self.log_priors_[i])
        return self.classes_[np.argmax(np.column_stack(scores), axis=1)]

class LogisticRegressionScratch:
    """Multiclass softmax regression trained by mini-batch gradient descent."""
    def __init__(self, epochs=250, learning_rate=0.08, l2=1e-4, batch_size=2048, seed=42):
        self.epochs, self.lr, self.l2 = epochs, learning_rate, l2
        self.batch_size, self.seed = batch_size, seed

    def fit(self, X, y):
        self.classes_, yi = np.unique(y, return_inverse=True)
        n, d = X.shape
        rng = np.random.default_rng(self.seed)
        self.W = np.zeros((d, len(self.classes_)))
        self.b = np.zeros(len(self.classes_))
        Y = np.eye(len(self.classes_))[yi]
        for epoch in range(self.epochs):
            order = rng.permutation(n)
            lr = self.lr / (1.0 + 0.003 * epoch)
            for start in range(0, n, self.batch_size):
                idx = order[start:start+self.batch_size]
                xb, yb = X[idx], Y[idx]
                probs = _softmax(xb @ self.W + self.b)
                error = (probs - yb) / len(idx)
                grad_w = xb.T @ error + self.l2 * self.W
                grad_b = error.sum(axis=0)
                self.W -= lr * grad_w
                self.b -= lr * grad_b
        return self

    def predict(self, X):
        return self.classes_[np.argmax(X @ self.W + self.b, axis=1)]

class DecisionTreeScratch:
    """Numeric CART classifier using Gini impurity and threshold candidates."""
    def __init__(self, max_depth=12, min_samples_split=20, min_samples_leaf=10,
                 max_features="sqrt", max_thresholds=16, seed=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_thresholds = max_thresholds
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _gini(counts):
        total = counts.sum()
        if total == 0: return 0.0
        p = counts / total
        return 1.0 - np.sum(p*p)

    def fit(self, X, y):
        self.classes_, yi = np.unique(y, return_inverse=True)
        self.n_features_ = X.shape[1]
        self.importances_ = np.zeros(self.n_features_)
        self.root_ = self._build(X, yi, 0)
        total = self.importances_.sum()
        if total > 0: self.importances_ /= total
        return self

    def _leaf(self, y):
        counts = np.bincount(y, minlength=len(self.classes_))
        return {"leaf": True, "prediction": int(np.argmax(counts))}

    def _build(self, X, y, depth):
        n, d = X.shape
        counts = np.bincount(y, minlength=len(self.classes_))
        if (depth >= self.max_depth or n < self.min_samples_split or
            np.count_nonzero(counts) <= 1):
            return self._leaf(y)

        parent_gini = self._gini(counts)
        m = self.max_features
        if m == "sqrt": m = max(1, int(np.sqrt(d)))
        elif m == "log2": m = max(1, int(np.log2(d)))
        elif m is None: m = d
        else: m = max(1, min(d, int(m)))
        features = self.rng.choice(d, size=min(m, d), replace=False)
        best_gain, best = 0.0, None

        for feature in features:
            vals = X[:, feature]
            unique = np.unique(vals)
            if len(unique) < 2: continue
            if len(unique) > self.max_thresholds + 1:
                qs = np.linspace(0.05, 0.95, self.max_thresholds)
                thresholds = np.unique(np.quantile(vals, qs))
            else:
                thresholds = (unique[:-1] + unique[1:]) / 2.0
            for threshold in thresholds:
                mask = vals <= threshold
                nl = int(mask.sum()); nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf: continue
                yl, yr = y[mask], y[~mask]
                lc = np.bincount(yl, minlength=len(self.classes_))
                rc = np.bincount(yr, minlength=len(self.classes_))
                gain = parent_gini - (nl/n)*self._gini(lc) - (nr/n)*self._gini(rc)
                if gain > best_gain:
                    best_gain = gain
                    best = (feature, float(threshold), mask, nl, nr)
        if best is None:
            return self._leaf(y)
        feature, threshold, mask, nl, nr = best
        self.importances_[feature] += best_gain * n
        return {
            "leaf": False, "feature": int(feature), "threshold": threshold,
            "left": self._build(X[mask], y[mask], depth+1),
            "right": self._build(X[~mask], y[~mask], depth+1)
        }

    def predict(self, X):
        out = np.empty(len(X), dtype=int)
        for i, row in enumerate(X):
            node = self.root_
            while not node["leaf"]:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            out[i] = node["prediction"]
        return self.classes_[out]

class RandomForestScratch:
    def __init__(self, n_estimators=20, max_depth=12, min_samples_split=20,
                 min_samples_leaf=10, max_features="sqrt", seed=42):
        self.n_estimators = n_estimators
        self.tree_args = dict(max_depth=max_depth, min_samples_split=min_samples_split,
                              min_samples_leaf=min_samples_leaf, max_features=max_features)
        self.seed = seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.classes_ = np.unique(y)
        self.trees_ = []
        n = len(y)
        for i in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)  # bootstrap sample
            tree = DecisionTreeScratch(**self.tree_args, seed=self.seed+i+1)
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
            print(f"  [RF] trained tree {i+1}/{self.n_estimators}")
        return self

    def predict(self, X):
        # All trees predict labels; majority vote per row.
        votes = np.stack([t.predict(X) for t in self.trees_], axis=0)
        result = []
        for col in votes.T:
            vals, counts = np.unique(col, return_counts=True)
            result.append(vals[np.argmax(counts)])
        return np.asarray(result)

    @property
    def feature_importances_(self):
        return np.mean([t.importances_ for t in self.trees_], axis=0)


class NeuralNetworkScratch:
    """Five-layer MLP: four ReLU hidden layers plus a softmax output layer.
    """
    def __init__(self, hidden_layers=(128, 64, 32, 16), epochs=30,
                 learning_rate=0.001, batch_size=1024, l2=1e-4,
                 class_weight_power=0.5, max_class_weight=5.0, seed=42):
        if not hidden_layers or any(int(h) <= 0 for h in hidden_layers):
            raise ValueError("hidden_layers must contain positive layer sizes")
        self.hidden_layers = tuple(int(h) for h in hidden_layers)
        self.epochs = int(epochs)
        self.lr = float(learning_rate)
        self.batch_size = int(batch_size)
        self.l2 = float(l2)
        self.class_weight_power = float(class_weight_power)
        self.max_class_weight = float(max_class_weight)
        self.seed = int(seed)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_, yi = np.unique(y, return_inverse=True)
        n, n_features = X.shape
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("NeuralNetworkScratch requires at least two classes")

        rng = np.random.default_rng(self.seed)
        layer_sizes = (n_features,) + self.hidden_layers + (n_classes,)
        self.weights_ = []
        self.biases_ = []
        for layer_index, (fan_in, fan_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            # He initialization for ReLU hidden layers; Xavier-style output initialization.
            scale = np.sqrt(2.0 / fan_in) if layer_index < len(layer_sizes) - 2 else np.sqrt(1.0 / fan_in)
            self.weights_.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases_.append(np.zeros((1, fan_out), dtype=np.float64))

        # Square-root inverse-frequency weights, clipped to avoid extreme updates
        # for classes represented by only one or two training examples
        counts = np.bincount(yi, minlength=n_classes).astype(np.float64)
        raw_weights = (n / np.maximum(n_classes * counts, 1.0)) ** self.class_weight_power
        raw_weights = np.minimum(raw_weights, self.max_class_weight)
        raw_weights /= np.sum(counts * raw_weights) / n
        sample_weights = raw_weights[yi]
        Y = np.eye(n_classes, dtype=np.float64)[yi]

        # Adam optimizer state.
        mw = [np.zeros_like(w) for w in self.weights_]
        vw = [np.zeros_like(w) for w in self.weights_]
        mb = [np.zeros_like(b) for b in self.biases_]
        vb = [np.zeros_like(b) for b in self.biases_]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        for epoch in range(self.epochs):
            order = rng.permutation(n)
            epoch_loss = 0.0
            seen = 0
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb = X[idx], Y[idx]
                wb = sample_weights[idx]

                # Forward propagation.
                activations = [xb]
                pre_activations = []
                a = xb
                for layer in range(len(self.weights_) - 1):
                    z = a @ self.weights_[layer] + self.biases_[layer]
                    pre_activations.append(z)
                    a = np.maximum(z, 0.0)  # ReLU
                    activations.append(a)
                logits = a @ self.weights_[-1] + self.biases_[-1]
                shifted = logits - np.max(logits, axis=1, keepdims=True)
                exp_scores = np.exp(np.clip(shifted, -50, 50))
                probs = exp_scores / np.maximum(exp_scores.sum(axis=1, keepdims=True), 1e-12)

                # Weighted cross-entropy and output-layer gradient.
                denom = max(float(wb.sum()), 1e-12)
                batch_loss = -np.sum(wb * np.log(np.maximum(probs[np.arange(len(idx)), yi[idx]], 1e-12))) / denom
                batch_loss += 0.5 * self.l2 * sum(np.sum(w*w) for w in self.weights_)
                epoch_loss += batch_loss * len(idx)
                seen += len(idx)

                delta = (probs - yb) * wb[:, None] / denom
                grad_w = [None] * len(self.weights_)
                grad_b = [None] * len(self.biases_)
                grad_w[-1] = activations[-1].T @ delta + self.l2 * self.weights_[-1]
                grad_b[-1] = np.sum(delta, axis=0, keepdims=True)

                # Backpropagate through hidden ReLU layers.
                for layer in range(len(self.weights_) - 2, -1, -1):
                    delta = (delta @ self.weights_[layer + 1].T) * (pre_activations[layer] > 0)
                    grad_w[layer] = activations[layer].T @ delta + self.l2 * self.weights_[layer]
                    grad_b[layer] = np.sum(delta, axis=0, keepdims=True)

                # Adam parameter updates.
                step += 1
                for layer in range(len(self.weights_)):
                    mw[layer] = beta1 * mw[layer] + (1.0 - beta1) * grad_w[layer]
                    vw[layer] = beta2 * vw[layer] + (1.0 - beta2) * (grad_w[layer] ** 2)
                    mb[layer] = beta1 * mb[layer] + (1.0 - beta1) * grad_b[layer]
                    vb[layer] = beta2 * vb[layer] + (1.0 - beta2) * (grad_b[layer] ** 2)
                    mw_hat = mw[layer] / (1.0 - beta1 ** step)
                    vw_hat = vw[layer] / (1.0 - beta2 ** step)
                    mb_hat = mb[layer] / (1.0 - beta1 ** step)
                    vb_hat = vb[layer] / (1.0 - beta2 ** step)
                    self.weights_[layer] -= self.lr * mw_hat / (np.sqrt(vw_hat) + eps)
                    self.biases_[layer] -= self.lr * mb_hat / (np.sqrt(vb_hat) + eps)

            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == self.epochs - 1:
                print(f"  [NN] epoch {epoch + 1}/{self.epochs} | weighted_loss={epoch_loss / max(seen, 1):.5f}")
        return self

    def predict(self, X):
        a = np.asarray(X, dtype=np.float64)
        for layer in range(len(self.weights_) - 1):
            a = np.maximum(a @ self.weights_[layer] + self.biases_[layer], 0.0)
        logits = a @ self.weights_[-1] + self.biases_[-1]
        return self.classes_[np.argmax(logits, axis=1)]
