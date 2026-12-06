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
from data_split import load_splits
from ensemble import choose_mix, component_probs
from model_nn import BagMLP, NewsClassifier as EnsembleClassifier, TextCNN, collate, encode
from model_tfidf import NewsClassifier as TfidfClassifier
from training_data import build_source_split

DATASET_NAMES = ("original", "original_plus_old_scraped", "original_plus_new_scraped")
CV_MODELS = ("lr", "cnn", "bag")
MODEL_BUILDERS = {
    "baseline": BaselineClassifier,
    "tfidf_new": TfidfClassifier,
    "nn": TextCNN,
    "bag": BagMLP,
    "ensemble": EnsembleClassifier,
}


def _metrics(probabilities: np.ndarray, labels: np.ndarray) -> Tuple[float, float, float]:
    probability_matrix = np.column_stack((1.0 - probabilities, probabilities))
    predictions = probabilities > 0.5
    return (
        float(accuracy_score(labels, predictions)),
        float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        float(log_loss(labels, probability_matrix, labels=[0, 1])),
    )


def _evaluate_tuned_models(csv_path: str, scraped_path: str, tfidf_dir: str,
                           nn_dir: str, ensemble_dir: str, folds: int,
                           seed: int, expected_test_texts: List[str],
                           expected_test_labels: np.ndarray) -> None:
    split = load_splits(csv_path, scraped_path, n_folds=folds, seed=seed)
    train_labels = split.y[split.idx_trval]
    test_texts = [split.texts[index] for index in split.idx_test]
    test_labels = split.y[split.idx_test]
    if test_texts != expected_test_texts or not np.array_equal(
        test_labels, expected_test_labels
    ):
        raise ValueError(
            "CV and local-test artifacts use different splits. Use the same seed "
            "and 20% holdout when training the CV models and ensemble checkpoint."
        )
    model_dirs = {
        "lr": tfidf_dir,
        "cnn": os.path.join(nn_dir, "cnn"),
        "bag": os.path.join(nn_dir, "bag"),
    }
    oofs = {}
    for model_name, model_dir in model_dirs.items():
        path = os.path.join(model_dir, "oof_probs.npy")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing {model_name} OOF probabilities: {path}")
        probabilities = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
        if probabilities.shape != train_labels.shape:
            raise ValueError(
                f"{model_name} OOF probabilities have shape {probabilities.shape}; "
                f"expected {train_labels.shape}."
            )
        if not np.all(np.isfinite(probabilities)) or np.any(
            (probabilities < 0.0) | (probabilities > 1.0)
        ):
            raise ValueError(f"{model_name} OOF probabilities must be finite values in [0, 1].")
        oofs[model_name] = probabilities

    model_oofs = [oofs[name] for name in CV_MODELS]
    mix, oof_accuracy = choose_mix(model_oofs, train_labels)
    nested_accuracies = []
    for train_indices, validation_indices in split.folds:
        fold_mix, _ = choose_mix(
            [oofs[name][train_indices] for name in CV_MODELS],
            train_labels[train_indices],
        )
        ensemble_oof = sum(
            weight * oofs[name][validation_indices]
            for weight, name in zip(fold_mix, CV_MODELS)
        )
        nested_accuracies.append(
            _metrics(ensemble_oof, train_labels[validation_indices])[0]
        )

    checkpoint_path = os.path.join(ensemble_dir, "best_trainval.pt")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Missing local-test checkpoint: {checkpoint_path}. "
            "Run ensemble.py with the same CSV, scraped data, fold count, and seed."
        )
    model = _load_model("ensemble", checkpoint_path)
    components = component_probs(model, test_texts)
    test_probabilities = dict(zip(CV_MODELS, components))
    test_probabilities["ensemble"] = sum(
        weight * probabilities
        for weight, probabilities in zip(mix, components)
    )

    print(
        f"\nCV-selected ensemble mix (lr/cnn/bag): {mix.round(2).tolist()} "
        f"| full OOF tuning accuracy: {oof_accuracy:.4f}"
    )
    print(
        f"{'Model':<12}  {'5-fold CV / OOF':<28}  {'Local TEST':>10}  "
        f"{'F1 (NBC)':>8}  {'Log-loss':>8}"
    )
    display_names = {"lr": "TF-IDF LR", "cnn": "TextCNN", "bag": "BagMLP",
                     "ensemble": "Ensemble"}
    for model_name in (*CV_MODELS, "ensemble"):
        oof_probabilities = (
            sum(weight * oofs[name] for weight, name in zip(mix, CV_MODELS))
            if model_name == "ensemble" else oofs[model_name]
        )
        oof_accuracy = _metrics(oof_probabilities, train_labels)[0]
        cv_display = f"{oof_accuracy:.2%}"
        if model_name == "ensemble":
            cv_display += f" (nested {np.mean(nested_accuracies):.2%})"
        test_accuracy, test_f1, test_loss = _metrics(
            test_probabilities[model_name], test_labels
        )
        print(
            f"{display_names[model_name]:<12}  {cv_display:<28}  {test_accuracy:>9.2%}  "
            f"{test_f1:>8.3f}  {test_loss:>8.3f}"
        )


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
            elif model_name in {"tfidf_new", "ensemble"}:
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
    parser.add_argument("--scraped", default="data/scraped_matched.csv",
                        help="Scraped CSV used for CV splits")
    parser.add_argument("--tfidf-dir", default="data/tfidf")
    parser.add_argument("--nn-dir", default="data/nn")
    parser.add_argument("--ensemble-dir", default="data/ensemble",
                        help="Directory containing best_trainval.pt")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-seed", type=int, default=None,
                        help="Seed used for CV splits (defaults to --seed or training metadata)")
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
    _evaluate_tuned_models(
        args.csv, args.scraped, args.tfidf_dir, args.nn_dir, args.ensemble_dir,
        args.folds, seed if args.cv_seed is None else args.cv_seed,
        evaluation_data.validation_texts, labels,
    )
    print(
        f"Evaluation uses {len(labels)} held-out unique headline slugs from "
        f"{args.csv}. Scraped examples are only used by training and are not "
        "part of evaluation rows."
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
