"""Compare saved model variants on a held-out split of the original URL CSV."""

import argparse
import json
import os
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, log_loss

from baseline_model import NewsClassifier as BaselineClassifier
from baseline_model import _hash_token, _simple_tokenize
from model_nn import BagMLP, NewsClassifier as EnsembleClassifier, TextCNN, collate, encode
from model_svm import NewsClassifier as SVMClassifier
from model_tfidf import NewsClassifier as TfidfClassifier
from training_data import build_source_split

DATASET_NAMES = ("original", "original_plus_old_scraped", "original_plus_new_scraped")
MODEL_BUILDERS = {
    "baseline": BaselineClassifier,
    "linear_svm": SVMClassifier,
    "tfidf_new": TfidfClassifier,
    "nn": TextCNN,
    "bag": BagMLP,
    "ensemble": EnsembleClassifier,
}


def _probabilities(model_name: str, model, texts: List[str]) -> np.ndarray:
    model.eval()
    probabilities = []
    encoded = [encode(text) for text in texts] if model_name in {"nn", "bag"} else []
    with torch.no_grad():
        for start in range(0, len(texts), 512):
            batch_texts = texts[start:start + 512]
            if model_name == "baseline":
                flat_ids = []
                offsets = []
                for text in batch_texts:
                    offsets.append(len(flat_ids))
                    token_ids = [
                        _hash_token(token, model.num_buckets)
                        for token in _simple_tokenize(text)
                    ] or [0]
                    flat_ids.extend(token_ids)
                logits = model(
                    torch.tensor(flat_ids, dtype=torch.long),
                    torch.tensor(offsets, dtype=torch.long),
                )
            elif model_name in {"linear_svm", "tfidf_new", "ensemble"}:
                logits = model(batch_texts)
            else:
                logits = model(*collate(encoded[start:start + 512]))
            probabilities.extend(F.softmax(logits, dim=1).cpu().numpy())
    probabilities_array = np.asarray(probabilities, dtype=np.float64).reshape(-1, 2)
    if len(probabilities_array):
        probabilities_array /= probabilities_array.sum(axis=1, keepdims=True)
    return probabilities_array


def _load_model(model_name: str, checkpoint_path: str):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}. "
            "Run train_model_comparison.py before evaluation."
        )
    model = MODEL_BUILDERS[model_name]()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint is not a state dict: {checkpoint_path}")
    model.load_state_dict(state)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate all model/data-set checkpoints using accuracy, F1, and log-loss."
    )
    parser.add_argument("--csv", default="url_train.csv", help="Original labeled URL CSV")
    parser.add_argument("--model-dir", default="data/model_comparison",
                        help="Checkpoint directory created by train_model_comparison.py")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=None)
    args = parser.parse_args()

    metadata_path = os.path.join(args.model_dir, "training.json")
    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(
            f"Missing training metadata: {metadata_path}. "
            "Run train_model_comparison.py before evaluation."
        )
    with open(metadata_path) as file:
        metadata = json.load(file)
    if os.path.abspath(args.csv) != metadata["source_csv"]:
        raise ValueError(
            "Evaluation must use the same original CSV used for training "
            f"({metadata['source_csv']})."
        )
    seed = metadata["seed"] if args.seed is None else args.seed
    validation_fraction = (
        metadata["validation_fraction"]
        if args.validation_fraction is None
        else args.validation_fraction
    )
    if seed != metadata["seed"] or validation_fraction != metadata["validation_fraction"]:
        raise ValueError(
            "Evaluation split options must match the values saved during training "
            f"(seed={metadata['seed']}, validation_fraction={metadata['validation_fraction']})."
        )

    evaluation_data = build_source_split(args.csv, seed=seed, validation_fraction=validation_fraction)
    labels = np.asarray([0 if label == "FoxNews" else 1 for label in evaluation_data.validation_labels],
                        dtype=np.int64)
    if len(labels) != metadata["validation_rows"]:
        raise RuntimeError(
            f"Expected {metadata['validation_rows']} held-out rows from the training "
            f"split, but rebuilt {len(labels)}."
        )
    print(
        f"Evaluation uses {len(labels)} held-out unique headline slugs from "
        f"{args.csv}. This script reads no scraped CSVs; scraped examples may "
        "have been used to train some checkpoints."
    )

    rows: List[Tuple[str, str, float, float, float]] = []
    for model_name in MODEL_BUILDERS:
        for dataset_name in DATASET_NAMES:
            path = os.path.join(args.model_dir, model_name, f"{dataset_name}.pt")
            model = _load_model(model_name, path)
            probabilities = _probabilities(
                model_name, model, evaluation_data.validation_texts
            )
            if len(probabilities) != len(labels):
                raise RuntimeError(
                    f"{model_name}/{dataset_name} predicted {len(probabilities)} rows "
                    f"for {len(labels)} evaluation examples."
                )
            predictions = probabilities.argmax(axis=1)
            accuracy = float(accuracy_score(labels, predictions))
            f1 = float(f1_score(labels, predictions, pos_label=1, zero_division=0))
            loss = float(log_loss(labels, probabilities, labels=[0, 1]))
            rows.append((model_name, dataset_name, accuracy, f1, loss))

    model_width = max(len("Model"), max(len(row[0]) for row in rows))
    data_width = max(len("Training data"), max(len(row[1]) for row in rows))
    header = (
        f"{'Model':<{model_width}}  {'Training data':<{data_width}}"
        f"  {'Accuracy':>8}  {'F1 (NBC)':>8}  {'Log-loss':>8}"
    )
    print("\n" + header)
    print("-" * len(header))
    for model_name, dataset_name, accuracy, f1, loss in rows:
        print(
            f"{model_name:<{model_width}}  {dataset_name:<{data_width}}"
            f"  {accuracy:>8.4f}  {f1:>8.4f}  {loss:>8.4f}"
        )


if __name__ == "__main__":
    main()
