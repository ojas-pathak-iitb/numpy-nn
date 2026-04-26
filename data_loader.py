import numpy as np
import urllib.request
import gzip
import os
import struct

MNIST_URLS = {
    'train_images': 'https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz',
    'train_labels': 'https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz',
    'test_images':  'https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz',
    'test_labels':  'https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz',
}

def _download(url, dest):
    if not os.path.exists(dest):
        print(f"Downloading {os.path.basename(dest)}...")
        urllib.request.urlretrieve(url, dest)
    else:
        print(f"Found cached {os.path.basename(dest)}")

def _parse_images(path):
    with gzip.open(path, 'rb') as f:
        magic, n, rows, cols = struct.unpack('>IIII', f.read(16))
        assert magic == 2051, "Not an IDX image file"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols).astype(np.float32) / 255.0

def _parse_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, n = struct.unpack('>II', f.read(8))
        assert magic == 2049, "Not an IDX label file"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.astype(int)

def load_mnist(cache_dir='mnist_cache'):
    os.makedirs(cache_dir, exist_ok=True)

    paths = {}
    for key, url in MNIST_URLS.items():
        dest = os.path.join(cache_dir, os.path.basename(url))
        _download(url, dest)
        paths[key] = dest

    X_train = _parse_images(paths['train_images'])  # (60000, 784)
    y_train = _parse_labels(paths['train_labels'])  # (60000,)
    X_test  = _parse_images(paths['test_images'])   # (10000, 784)
    y_test  = _parse_labels(paths['test_labels'])   # (10000,)

    print(f"\nLoaded MNIST — Train: {X_train.shape}  Test: {X_test.shape}")
    return X_train, y_train, X_test, y_test