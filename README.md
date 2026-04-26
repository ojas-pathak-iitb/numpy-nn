# numpy-nn

A fully-connected neural network built from scratch using **only NumPy** — no PyTorch, no TensorFlow, no sklearn.

Trained on MNIST (70,000 handwritten digits). Every component — forward pass, backpropagation, mini-batch SGD, and even the MNIST binary parser — is implemented from first principles.

---

## What's implemented

- **IDX binary parser** — downloads and parses raw MNIST files directly, zero dataset libraries
- **Forward propagation** — configurable depth and activation functions
- **Backpropagation** — full chain rule, gradients derived analytically
- **He / Xavier initialization** — correct scaling per activation type
- **Mini-batch SGD** — shuffled batches each epoch
- **Softmax + cross-entropy** — numerically stable combined gradient
- **Confusion matrix** — built from scratch, no sklearn

---

## Architecture

```
Input (784)  →  Dense(256, ReLU)  →  Dense(128, ReLU)  →  Output(10, Softmax)
```

---

## Results

| Metric          | Value  |
|-----------------|--------|
| Train Accuracy  | ~98.5% |
| Test Accuracy   | ~97.5% |
| Epochs          | 25     |
| Batch Size      | 128    |
| Learning Rate   | 0.1    |

---

## Outputs

| File                     | Description                                     |
|--------------------------|-------------------------------------------------|
| `training_curves.png`    | Loss and validation accuracy over epochs        |
| `confusion_matrix.png`   | Per-class prediction breakdown on test set      |
| `learned_weights.png`    | 256 layer-1 neurons visualized as 28×28 patches |
| `sample_predictions.png` | Random test predictions — green correct, red wrong |
| `mnist_model.npy`        | Saved weights                                   |

---

## Project structure

```
numpy-nn/
│
├── nn.py            # Core engine — forward, backward, update
├── train.py         # Training pipeline + all visualizations
├── data_loader.py   # Raw IDX binary downloader and parser
└── README.md
```

---

## Run

```bash
pip install numpy matplotlib
python train.py
```

MNIST is downloaded automatically on first run and cached in `mnist_cache/`.

---

## Dependencies

| Library      | Purpose                        |
|--------------|-------------------------------|
| `numpy`      | All math and model logic       |
| `matplotlib` | Plots and weight visualization |

No ML frameworks. No dataset libraries.