import numpy as np

# ═══════════════════════════════════════════════════════════════
#  ACTIVATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def relu(Z):
    return np.maximum(0, Z)

def relu_backward(Z):
    return (Z > 0).astype(float)

def sigmoid(Z):
    return 1 / (1 + np.exp(-np.clip(Z, -500, 500)))

def sigmoid_backward(Z):
    s = sigmoid(Z)
    return s * (1 - s)

def softmax(Z):
    # subtract row max for numerical stability
    Z_stable = Z - np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(Z_stable)
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)

ACTIVATIONS = {
    'relu':    (relu,    relu_backward),
    'sigmoid': (sigmoid, sigmoid_backward),
    'softmax': (softmax, None),  # handled analytically in backprop
}

# ═══════════════════════════════════════════════════════════════
#  LOSS
# ═══════════════════════════════════════════════════════════════

def cross_entropy_loss(A_out, Y):
    """
    A_out : (num_classes, m) — softmax probabilities
    Y     : (num_classes, m) — one-hot ground truth
    """
    m = Y.shape[1]
    loss = -np.sum(Y * np.log(A_out + 1e-8)) / m
    return loss

# ═══════════════════════════════════════════════════════════════
#  NEURAL NETWORK
# ═══════════════════════════════════════════════════════════════

class NeuralNetwork:
    """
    Fully-connected neural network built from scratch with NumPy.

    Parameters
    ----------
    layer_dims   : list[int]  — neuron count per layer including input
                   e.g. [784, 256, 128, 10]
    activations  : list[str]  — one per hidden+output layer
                   e.g. ['relu', 'relu', 'softmax']
    learning_rate: float
    """

    def __init__(self, layer_dims, activations, learning_rate=0.01):
        assert len(activations) == len(layer_dims) - 1, \
            "Need exactly one activation per layer transition."

        self.layer_dims   = layer_dims
        self.activations  = activations
        self.lr           = learning_rate
        self.L            = len(layer_dims) - 1  # number of layers

        self.params       = {}
        self.cache        = {}
        self.grads        = {}

        self.loss_history = []
        self.acc_history  = []

        self._init_params()

    # ─── Parameter Initialization ───────────────────────────────

    def _init_params(self):
        for l in range(1, self.L + 1):
            fan_in = self.layer_dims[l - 1]

            # He init for ReLU, Xavier for others
            if self.activations[l - 1] == 'relu':
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)

            self.params[f'W{l}'] = np.random.randn(self.layer_dims[l], fan_in) * scale
            self.params[f'b{l}'] = np.zeros((self.layer_dims[l], 1))

    # ─── Forward Pass ───────────────────────────────────────────

    def _forward(self, X):
        self.cache['A0'] = X

        for l in range(1, self.L + 1):
            W  = self.params[f'W{l}']
            b  = self.params[f'b{l}']
            A_prev = self.cache[f'A{l-1}']

            Z = W @ A_prev + b
            act_fn, _ = ACTIVATIONS[self.activations[l - 1]]
            A = act_fn(Z)

            self.cache[f'Z{l}'] = Z
            self.cache[f'A{l}'] = A

        return self.cache[f'A{self.L}']

    # ─── Backward Pass ──────────────────────────────────────────

    def _backward(self, Y):
        m = Y.shape[1]

        # Gradient of softmax + cross-entropy combined (analytic shortcut)
        # dL/dZ at output layer = A_out - Y
        dZ = self.cache[f'A{self.L}'] - Y

        for l in reversed(range(1, self.L + 1)):
            A_prev = self.cache[f'A{l-1}']
            W      = self.params[f'W{l}']

            self.grads[f'dW{l}'] = (dZ @ A_prev.T) / m
            self.grads[f'db{l}'] = np.sum(dZ, axis=1, keepdims=True) / m

            if l > 1:
                # propagate error to previous layer
                dA_prev = W.T @ dZ
                _, act_back = ACTIVATIONS[self.activations[l - 2]]
                dZ = dA_prev * act_back(self.cache[f'Z{l-1}'])

    # ─── Parameter Update ───────────────────────────────────────

    def _update(self):
        for l in range(1, self.L + 1):
            self.params[f'W{l}'] -= self.lr * self.grads[f'dW{l}']
            self.params[f'b{l}'] -= self.lr * self.grads[f'db{l}']

    # ─── Training Loop ──────────────────────────────────────────

    def train(self, X, Y, epochs=20, batch_size=128, X_val=None, Y_val=None, verbose=True):
        """
        X : (features, m)
        Y : (classes,  m)  — one-hot
        """
        m = X.shape[1]

        for epoch in range(1, epochs + 1):
            perm = np.random.permutation(m)
            X_s, Y_s = X[:, perm], Y[:, perm]

            epoch_loss  = 0.0
            num_batches = 0

            for start in range(0, m, batch_size):
                Xb = X_s[:, start : start + batch_size]
                Yb = Y_s[:, start : start + batch_size]

                A_out = self._forward(Xb)
                loss  = cross_entropy_loss(A_out, Yb)
                self._backward(Yb)
                self._update()

                epoch_loss  += loss
                num_batches += 1

            avg_loss = epoch_loss / num_batches

            # evaluate on full train set (or val if provided)
            eval_X = X_val if X_val is not None else X
            eval_Y = Y_val if Y_val is not None else Y
            acc = self.evaluate(eval_X, eval_Y)

            self.loss_history.append(avg_loss)
            self.acc_history.append(acc)

            if verbose:
                split = "val" if X_val is not None else "train"
                print(f"Epoch {epoch:>3}/{epochs}  |  loss: {avg_loss:.4f}  |  {split}_acc: {acc*100:.2f}%")

    # ─── Inference ──────────────────────────────────────────────

    def predict(self, X):
        probs = self._forward(X)
        return np.argmax(probs, axis=0)

    def evaluate(self, X, Y):
        preds  = self.predict(X)
        labels = np.argmax(Y, axis=0)
        return float(np.mean(preds == labels))

    # ─── Persist ────────────────────────────────────────────────

    def save(self, path='model.npy'):
        np.save(path, self.params)
        print(f"Saved → {path}")

    def load(self, path='model.npy'):
        self.params = np.load(path, allow_pickle=True).item()
        print(f"Loaded ← {path}")