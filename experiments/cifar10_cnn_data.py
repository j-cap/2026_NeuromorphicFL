"""Training-only CIFAR cache and fresh ten-client CNN allocations.

The archive contains both official splits. Calibration opens, hashes and parses
only the five training batches; opening the test cache is a separate operation.
Raw uint8 NCHW images preserve the frozen CNN's normalization and SGD.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments")]
import numpy as np
from neuromorphicfl.cifar10_benchmark import download_cifar10, _read_batch
from fmnist_mlp_data import atomic_json, digest, file_hash

DEV_SEED, SPLIT_SEED, DEV_TRAIN_SEED = 15000, 25000, 105000
SEEDS = tuple(range(15100, 16100, 100))
TRAIN_SEEDS = {seed: 90000 + seed for seed in SEEDS}


def prepare_cache(root, *, include_test=False):
    root = Path(root)
    extracted = download_cifar10(root)
    cache = root / "cnn_calibrated_cache_v1"
    cache.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for scope in (("train", "test") if include_test else ("train",)):
        names = [f"data_batch_{i}" for i in range(1, 6)] if scope == "train" else ["test_batch"]
        raw = {name: file_hash(extracted / name) for name in names}
        path = cache / f"{scope}_manifest.json"
        count = 50000 if scope == "train" else 10000
        if path.exists():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if (manifest["raw_sha256"] != raw or manifest["scope"] != scope
                    or manifest["examples"] != count
                    or manifest["layout"] != "uint8_NCHW_frozen_CNN_forward_normalizes"
                    or set(manifest["cache_sha256"]) != {f"{scope}_images.npy", f"{scope}_labels.npy"}):
                raise RuntimeError("CNN cache provenance differs")
            for name, sha in manifest["cache_sha256"].items():
                if not (cache / name).is_file() or file_hash(cache / name) != sha:
                    raise RuntimeError(f"Corrupt CNN cache: {name}")
            manifests[scope] = manifest
            continue
        parts = [_read_batch(extracted / name) for name in names]
        images = np.concatenate([a for a, _ in parts])
        labels = np.concatenate([b for _, b in parts])
        if (images.shape != (count, 3, 32, 32) or images.dtype != np.uint8
                or labels.shape != (count,) or labels.dtype != np.int64
                or not np.array_equal(np.bincount(labels, minlength=10), np.full(10, count // 10))):
            raise RuntimeError("Official CIFAR image/label layout differs")
        hashes = {}
        for kind, array in (("images", images), ("labels", labels)):
            destination = cache / f"{scope}_{kind}.npy"
            temporary = destination.with_suffix(f".tmp-{os.getpid()}")
            try:
                with temporary.open("wb") as stream:
                    np.save(stream, array, allow_pickle=False)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            hashes[destination.name] = file_hash(destination)
        manifest = {"scope": scope, "examples": count,
                    "layout": "uint8_NCHW_frozen_CNN_forward_normalizes",
                    "raw_sha256": raw, "cache_sha256": hashes}
        atomic_json(path, manifest, immutable=True)
        manifests[scope] = manifest
    return cache, manifests


def open_arrays(cache, *, include_test):
    names = ["train_images", "train_labels"] + (["test_images", "test_labels"] if include_test else [])
    return {name: np.load(Path(cache) / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in names}


class IndexedImages:
    """Share raw images between workers and materialize only selected batches."""
    def __init__(self, images, indices):
        self.images, self.indices = images, np.asarray(indices, dtype=np.int64)
        self.shape = (len(self.indices), *images.shape[1:])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, key):
        return self.images[self.indices[key]]


def allocation(labels, *, seed, validation):
    labels = np.asarray(labels)
    if labels.shape != (50000,) or not np.array_equal(np.bincount(labels, minlength=10), np.full(10, 5000)):
        raise ValueError("Expected balanced original CIFAR-10 training labels")
    rng, split_rng = np.random.default_rng(seed), np.random.default_rng(SPLIT_SEED)
    pools, heldout = [], []
    for cls in range(10):
        indices = np.flatnonzero(labels == cls)
        if validation:
            split_rng.shuffle(indices)
            heldout.extend(indices[:500])
            indices = indices[500:].copy()
        rng.shuffle(indices)
        pools.append(indices)
    size = 4500 if validation else 5000
    counts = np.full((10, 10), size // 20, dtype=np.int64)
    np.fill_diagonal(counts, 11 * size // 20)
    offsets, clients = np.zeros(10, dtype=np.int64), []
    for client in range(10):
        pieces = []
        for cls in range(10):
            take = int(counts[client, cls])
            pieces.append(pools[cls][offsets[cls]:offsets[cls] + take])
            offsets[cls] += take
        indices = np.concatenate(pieces)
        clients.append(indices[rng.permutation(size)])
    all_train = np.concatenate(clients)
    heldout = np.asarray(heldout, dtype=np.int64)
    diagnostic = rng.choice(all_train, size=5000, replace=False)
    if not np.array_equal(np.sort(np.r_[all_train, heldout]), np.arange(50000)):
        raise AssertionError("CNN allocation duplicates or drops examples")
    ids_hash = lambda ids: hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
    manifest = {"partition_seed": seed, "split_seed": SPLIT_SEED if validation else None,
                "training_examples": len(all_train), "validation_examples": len(heldout),
                "examples_per_client": size, "class_counts": counts.tolist(),
                "client_indices_sha256": [ids_hash(ids) for ids in clients],
                "heldout_indices_sha256": ids_hash(heldout),
                "diagnostic_indices_sha256": ids_hash(diagnostic)}
    return clients, heldout, diagnostic, manifest


def task_data(arrays, *, seed, validation):
    clients, heldout, diagnostic, manifest = allocation(arrays["train_labels"], seed=seed, validation=validation)
    images, labels = arrays["train_images"], arrays["train_labels"]
    X_holdout = IndexedImages(images, heldout) if validation else arrays["test_images"]
    y_holdout = labels[heldout] if validation else arrays["test_labels"]
    return {"client_X": tuple(IndexedImages(images, ids) for ids in clients),
            "client_y": tuple(labels[ids] for ids in clients),
            "X_diagnostic": IndexedImages(images, diagnostic), "y_diagnostic": labels[diagnostic],
            "X_holdout": X_holdout, "y_holdout": y_holdout,
            "scope": "validation" if validation else "test", "manifest": manifest}
