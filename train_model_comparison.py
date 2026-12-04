"""Train all classifier variants on original and scraped-data configurations."""

import argparse
import json
import os
import random
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from baseline_model import NewsClassifier as BaselineClassifier
from baseline_model import _hash_token, _simple_tokenize
from model_nn import BagMLP, NewsClassifier as EnsembleClassifier, TextCNN, collate, encode
from model_svm import NewsClassifier as SVMClassifier
from model_tfidf import NewsClassifier as TfidfClassifier
from training_data import TrainingExperiment, build_training_comparison

DATASET_NAMES = {
    "url_train only": "original",
    "url_train + old scraping": "original_plus_old_scraped",
    "url_train + scrape_matched": "original_plus_new_scraped",
}
BASELINE_EPOCHS = 8
NEURAL_EPOCHS = 8
BATCH_SIZE = 128


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _features(model, texts: Sequence[str]):
    word = model.word.transform([str(text) for text in texts])
    char = model.char.transform([str(text) for text in texts])
    return hstack([word, char], format="csr")


def _train_baseline(texts: Sequence[str], labels: Sequence[int], seed: int) -> BaselineClassifier:
    _set_seed(seed)
    model = BaselineClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    targets = torch.tensor(labels, dtype=torch.long)
    rng = np.random.default_rng(seed)

    encoded = []
    for text in texts:
        token_ids = [_hash_token(token, model.num_buckets)
                     for token in _simple_tokenize(text)] or [0]
        encoded.append(token_ids)

    for _ in range(BASELINE_EPOCHS):
        model.train()
        order = rng.permutation(len(texts))
        for start in range(0, len(texts), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            flat_ids = []
            offsets = []
            for index in indices:
                offsets.append(len(flat_ids))
                flat_ids.extend(encoded[index])
            token_ids = torch.tensor(flat_ids, dtype=torch.long)
            batch_offsets = torch.tensor(offsets, dtype=torch.long)
            logits = model(token_ids, batch_offsets)
            loss = F.cross_entropy(logits, targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def _train_linear_models(model_name: str, texts: Sequence[str], labels: Sequence[int], seed: int):
    model = SVMClassifier() if model_name == "linear_svm" else TfidfClassifier()
    features = _features(model, texts)
    target_array = np.asarray(labels, dtype=np.int64)
    if model_name == "linear_svm":
        classifier = LinearSVC(C=0.6, dual="auto", max_iter=5000, random_state=seed)
    else:
        classifier = LogisticRegression(C=3.0, solver="lbfgs", max_iter=1000, random_state=seed)
    with threadpool_limits(limits=1):
        classifier.fit(features, target_array)
    if classifier.classes_.tolist() != [0, 1]:
        raise RuntimeError(f"Unexpected classes for {model_name}: {classifier.classes_.tolist()}")
    coef = classifier.coef_[0].astype(np.float32)
    bias = np.float32(classifier.intercept_[0])
    model.linear.weight.data.copy_(torch.from_numpy(np.vstack([-0.5 * coef, 0.5 * coef])))
    model.linear.bias.data.copy_(torch.tensor([-0.5 * bias, 0.5 * bias]))
    return model


def _train_neural_model(model_name: str, texts: Sequence[str], labels: Sequence[int], seed: int):
    arch = "cnn" if model_name == "nn" else "bag"
    config: Dict[str, float] = {"lr": 2e-3 if arch == "cnn" else 3e-3, "dropout": 0.3}
    _set_seed(seed)
    model = TextCNN(config["dropout"]) if arch == "cnn" else BagMLP(config["dropout"])
    encoded = [encode(text) for text in texts]
    target_array = np.asarray(labels, dtype=np.int64)
    targets = torch.tensor(target_array, dtype=torch.long)
    sparse_parameters = [
        parameter
        for module in model.modules()
        if getattr(module, "sparse", False)
        for parameter in module.parameters()
    ]
    sparse_ids = {id(parameter) for parameter in sparse_parameters}
    dense_parameters = [parameter for parameter in model.parameters() if id(parameter) not in sparse_ids]
    optimizers = [
        torch.optim.Adam(dense_parameters, lr=config["lr"]),
        torch.optim.SparseAdam(sparse_parameters, lr=config["lr"]),
    ]
    rng = np.random.default_rng(seed)
    for _ in range(NEURAL_EPOCHS):
        model.train()
        order = rng.permutation(len(encoded))
        for start in range(0, len(order), BATCH_SIZE):
            batch_indices = order[start:start + BATCH_SIZE]
            logits = model(*collate([encoded[index] for index in batch_indices]))
            loss = F.cross_entropy(logits, targets[batch_indices])
            for optimizer in optimizers:
                optimizer.zero_grad()
            loss.backward()
            for optimizer in optimizers:
                optimizer.step()
    return model


def _train_one(model_name: str, experiment: TrainingExperiment, seed: int):
    label_ids = [0 if label == "FoxNews" else 1 for label in experiment.train_labels]
    if model_name == "baseline":
        return _train_baseline(experiment.train_texts, label_ids, seed)
    if model_name in {"linear_svm", "tfidf_new"}:
        return _train_linear_models(model_name, experiment.train_texts, label_ids, seed)
    return _train_neural_model(model_name, experiment.train_texts, label_ids, seed)


def _predict(model_name: str, model, texts: Sequence[str]) -> np.ndarray:
    if model_name in {"baseline", "linear_svm", "tfidf_new", "ensemble"}:
        predictions = []
        with torch.no_grad():
            for start in range(0, len(texts), 512):
                predictions.extend(model.predict(texts[start:start + 512]))
        return np.asarray(predictions, dtype=np.int64)

    model.eval()
    encoded = [encode(text) for text in texts]
    predictions = []
    with torch.no_grad():
        for start in range(0, len(encoded), BATCH_SIZE):
            logits = model(*collate(encoded[start:start + BATCH_SIZE]))
            predictions.extend(logits.argmax(dim=1).tolist())
    return np.asarray(predictions, dtype=np.int64)


def _build_ensemble(models: Dict[str, torch.nn.Module]) -> EnsembleClassifier:
    ensemble = EnsembleClassifier()
    ensemble.linear.load_state_dict(models["tfidf_new"].linear.state_dict())
    ensemble.cnn.load_state_dict(models["nn"].state_dict())
    ensemble.bag.load_state_dict(models["bag"].state_dict())
    ensemble.mix.copy_(torch.tensor([1 / 3, 1 / 3, 1 / 3], dtype=torch.float32))
    ensemble.eval()
    return ensemble


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all model variants and report validation accuracy only.")
    parser.add_argument("--csv", default="url_train.csv", help="Original labeled URL CSV")
    parser.add_argument("--matched-csv", default="data/scraped_matched.csv",
                        help="Output CSV from scrape_matched.py")
    parser.add_argument("--output-dir", default="data/model_comparison",
                        help="Directory for the model/data-set checkpoint matrix")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2,
                        help="Original rows reserved for evaluation; never used in training")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    experiments = build_training_comparison(
        args.csv,
        args.matched_csv,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    metadata = {
        "source_csv": os.path.abspath(args.csv),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "validation_rows": len(next(iter(experiments.values())).validation_texts),
        "datasets": {},
    }

    model_names = ("baseline", "linear_svm", "tfidf_new", "nn", "bag")
    validation_labels = np.asarray(
        [0 if label == "FoxNews" else 1 for label in next(iter(experiments.values())).validation_labels],
        dtype=np.int64,
    )
    validation_texts = next(iter(experiments.values())).validation_texts
    results = []
    for experiment_name, experiment in experiments.items():
        dataset_name = DATASET_NAMES[experiment_name]
        metadata["datasets"][dataset_name] = {
            "train_rows": len(experiment.train_texts),
            "validation_rows": len(experiment.validation_texts),
        }
        trained_models = {}
        for model_name in model_names:
            print(f"Training {model_name} on {dataset_name}...", flush=True)
            model = _train_one(model_name, experiment, args.seed)
            model.eval()
            predictions = _predict(model_name, model, validation_texts)
            if len(predictions) != len(validation_labels):
                raise RuntimeError(
                    f"{model_name} predicted {len(predictions)} rows for "
                    f"{len(validation_labels)} validation examples."
                )
            accuracy = float(np.mean(predictions == validation_labels))
            print(f"{model_name} | {dataset_name} | validation accuracy: {accuracy:.4f}")
            results.append((model_name, dataset_name, accuracy))
            checkpoint_path = os.path.join(
                args.output_dir, model_name, f"{dataset_name}.pt"
            )
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved {checkpoint_path}", flush=True)
            trained_models[model_name] = model

        ensemble = _build_ensemble(trained_models)
        ensemble_predictions = _predict("ensemble", ensemble, validation_texts)
        ensemble_accuracy = float(np.mean(ensemble_predictions == validation_labels))
        print(f"ensemble | {dataset_name} | validation accuracy: {ensemble_accuracy:.4f}")
        results.append(("ensemble", dataset_name, ensemble_accuracy))
        ensemble_path = os.path.join(
            args.output_dir, "ensemble", f"{dataset_name}.pt"
        )
        os.makedirs(os.path.dirname(ensemble_path), exist_ok=True)
        torch.save(ensemble.state_dict(), ensemble_path)
        print(f"Saved {ensemble_path}", flush=True)

    with open(os.path.join(args.output_dir, "training.json"), "w") as file:
        json.dump(metadata, file, indent=2)
    header = f"{'Model':<14}{'Training data':<30}{'Validation accuracy':>21}"
    print("\n" + header)
    print("-" * len(header))
    for model_name, dataset_name, accuracy in results:
        print(f"{model_name:<14}{dataset_name:<30}{accuracy:>21.4f}")
    print(f"Training complete. Checkpoints saved under {args.output_dir}")


if __name__ == "__main__":
    main()
