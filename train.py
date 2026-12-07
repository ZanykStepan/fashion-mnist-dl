"""Compare Fashion-MNIST classifiers and export the validation-selected CNN."""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.datasets import FashionMNIST

from model import LABELS, build_baseline, build_cnn


def load_data(csv_dir=None):
    if csv_dir:
        import pandas as pd

        def read(split):
            frame = pd.read_csv(Path(csv_dir) / f"fashion-mnist_{split}.csv")
            labels = torch.from_numpy(frame.pop("label").to_numpy(dtype=np.int64))
            pixels = torch.from_numpy(frame.to_numpy(dtype=np.uint8)).reshape(-1, 28, 28)
            return pixels, labels

        return read("train"), read("test")

    def read(split):
        data = FashionMNIST("data", train=split, download=True)
        return data.data, data.targets

    return read(True), read(False)


def loader(pixels, labels, indices=None, shuffle=False):
    dataset = TensorDataset(pixels, labels)
    if indices is not None:
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=128, shuffle=shuffle)


def predict(model, batches, device):
    model.eval()
    predictions, targets = [], []
    with torch.inference_mode():
        for pixels, labels in batches:
            x = pixels.to(device, torch.float32).unsqueeze(1) / 255
            predictions.extend(model(x).argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    return np.asarray(targets), np.asarray(predictions)


def fit(model, training, validation, epochs, device):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_accuracy = -1
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        for pixels, labels in training:
            x = pixels.to(device, torch.float32).unsqueeze(1) / 255
            optimizer.zero_grad()
            loss = criterion(model(x), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        actual, expected = predict(model, validation, device)
        accuracy = float(np.mean(actual == expected))
        history.append({"loss": loss_sum / len(training.dataset), "val_accuracy": accuracy})
        print(f"{epoch + 1}/{epochs}  loss={history[-1]['loss']:.4f}  val_accuracy={accuracy:.4f}", flush=True)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    return history


def run(epochs, csv_dir, output, data=None):
    torch.manual_seed(42)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (train_x, train_y), (test_x, test_y) = data if data is not None else load_data(csv_dir)
    train_idx, val_idx = train_test_split(
        np.arange(len(train_y)), test_size=0.1, random_state=42, stratify=train_y.numpy()
    )
    validation = loader(train_x, train_y, val_idx)
    test = loader(test_x, test_y)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, build in (("linear", build_baseline), ("cnn", build_cnn)):
        torch.manual_seed(42)
        training = loader(train_x, train_y, train_idx, shuffle=True)
        model = build()
        print(name, flush=True)
        history = fit(model, training, validation, epochs, device)
        actual, predicted = predict(model, test, device)
        results[name] = {
            "history": history,
            "test": classification_report(actual, predicted, labels=list(range(len(LABELS))),
                                          target_names=LABELS, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(actual, predicted, labels=list(range(len(LABELS)))).tolist(),
        }
        if name == "cnn":
            torch.save(model.cpu().state_dict(), output / "fashion_cnn.pt")
    (output / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--csv-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    run(args.epochs, args.csv_dir, args.output)
