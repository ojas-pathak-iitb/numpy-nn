import numpy as np
import matplotlib.pyplot as plt

from nn import NeuralNetwork
from data_loader import load_mnist

# ═══════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════

def one_hot(y, num_classes=10):
    m = len(y)
    Y = np.zeros((num_classes, m))
    Y[y, np.arange(m)] = 1
    return Y

def confusion_matrix_np(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

# ═══════════════════════════════════════════════════════════════
#  LOAD MNIST
# ═══════════════════════════════════════════════════════════════

X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_mnist()

X_train = X_train_raw.T        # (784, 60000)
X_test  = X_test_raw.T         # (784, 10000)
Y_train = one_hot(y_train_raw) # (10,  60000)
Y_test  = one_hot(y_test_raw)  # (10,  10000)

print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

# ... rest of train.py stays exactly the same

# ═══════════════════════════════════════════════════════════════
#  BUILD & TRAIN
# ═══════════════════════════════════════════════════════════════

model = NeuralNetwork(
    layer_dims   = [784, 256, 128, 10],
    activations  = ['relu', 'relu', 'softmax'],
    learning_rate= 0.1,
)

print("\nTraining...\n")
model.train(
    X_train, Y_train,
    epochs     = 25,
    batch_size = 128,
    X_val      = X_test,
    Y_val      = Y_test,
)

model.save('mnist_model.npy')

# ═══════════════════════════════════════════════════════════════
#  FINAL METRICS
# ═══════════════════════════════════════════════════════════════

test_acc  = model.evaluate(X_test, Y_test)
train_acc = model.evaluate(X_train, Y_train)

print(f"\nTrain Accuracy : {train_acc*100:.2f}%")
print(f"Test  Accuracy : {test_acc*100:.2f}%")

# ═══════════════════════════════════════════════════════════════
#  PLOTS
# ═══════════════════════════════════════════════════════════════

# 1. Loss + Accuracy curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

ax1.plot(model.loss_history, color='crimson', linewidth=2)
ax1.set_title('Training Loss (Cross-Entropy)')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.grid(True, alpha=0.3)

ax2.plot([a * 100 for a in model.acc_history], color='steelblue', linewidth=2)
ax2.set_title('Validation Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
plt.show()

# 2. Confusion matrix (no sklearn)
preds = model.predict(X_test)
cm    = confusion_matrix_np(y_test_raw, preds)

fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(cm, cmap='Blues')
plt.colorbar(im)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual',    fontsize=12)
ax.set_title('Confusion Matrix — Test Set', fontsize=13)

for i in range(10):
    for j in range(10):
        ax.text(j, i, str(cm[i, j]),
                ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black',
                fontsize=8)

plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# 3. Visualize learned weights of layer 1 (each neuron as 28×28 image)
W1 = model.params['W1']   # (256, 784)

fig, axes = plt.subplots(8, 16, figsize=(16, 8))
for i, ax in enumerate(axes.flatten()):
    neuron = W1[i].reshape(28, 28)
    # normalize per neuron for visibility
    neuron = (neuron - neuron.min()) / (neuron.max() - neuron.min() + 1e-8)
    ax.imshow(neuron, cmap='RdBu_r')
    ax.axis('off')

plt.suptitle('Learned Weights — Layer 1 (each = one neuron, 28×28)', fontsize=12)
plt.tight_layout()
plt.savefig('learned_weights.png', dpi=150)
plt.show()

# 4. Sample predictions grid
fig, axes = plt.subplots(3, 10, figsize=(15, 5))
for i, ax in enumerate(axes.flatten()):
    idx = np.random.randint(0, X_test.shape[1])
    img = X_test[:, idx].reshape(28, 28)
    pred  = preds[idx]
    truth = y_test_raw[idx]
    ax.imshow(img, cmap='gray')
    color = 'green' if pred == truth else 'red'
    ax.set_title(f"P:{pred} T:{truth}", color=color, fontsize=8)
    ax.axis('off')

plt.suptitle('Random Predictions  (green = correct)', fontsize=12)
plt.tight_layout()
plt.savefig('sample_predictions.png', dpi=150)
plt.show()