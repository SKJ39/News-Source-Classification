"""Build comparable training sets with a shared url_train-only validation split."""

import os
from typing import Dict, List, NamedTuple, Sequence, Tuple
from sklearn.model_selection import train_test_split
from build_data import build_training_data

class TrainingExperiment(NamedTuple):
    train_texts: List[str]
    train_labels: List[str]
    validation_texts: List[str]
    validation_labels: List[str]


def _deduplicate_source_rows(texts: Sequence[str], labels: Sequence[str]) -> Tuple[List[str], List[str]]:
    unique_texts: List[str] = []
    unique_labels: List[str] = []
    labels_by_text: Dict[str, str] = {}
    for text, label in zip(texts, labels):
        if label not in {"FoxNews", "NBC"}:
            raise RuntimeError(f"Unexpected label in source data: {label!r}")
        previous_label = labels_by_text.get(text)
        if previous_label is not None:
            if previous_label != label:
                raise RuntimeError(f"Conflicting source labels for the same headline: {text!r}")
            continue
        labels_by_text[text] = label
        unique_texts.append(text)
        unique_labels.append(label)
    return unique_texts, unique_labels


def build_source_split(source_path: str, seed: int, validation_fraction: float = 0.2) -> TrainingExperiment:
    """
    Split unique supplied-CSV headlines into training and evaluation rows.
    """
    raw_texts, raw_labels = build_training_data(source_path, fetch_online=False)
    if not raw_texts:
        raise RuntimeError("No training rows were produced from the supplied CSV.")
    texts, labels = _deduplicate_source_rows(raw_texts, raw_labels)
    train_indices, validation_indices = train_test_split(list(range(len(texts))),
                                                         test_size=validation_fraction,
                                                         random_state=seed,
                                                         stratify=labels)
    return TrainingExperiment([texts[index] for index in train_indices],
                              [labels[index] for index in train_indices],
                              [texts[index] for index in validation_indices],
                              [labels[index] for index in validation_indices])


def _append_unique_scraped(texts: List[str], labels: List[str], scraped_texts: Sequence[str],
                           scraped_labels: Sequence[str], seen_texts: set[str]) -> None:
    for text, label in zip(scraped_texts, scraped_labels):
        if label not in {"FoxNews", "NBC"}:
            raise RuntimeError(f"Unexpected label in scraped data: {label!r}")
        if text in seen_texts:
            continue
        texts.append(text)
        labels.append(label)
        seen_texts.add(text)


def build_training_comparison(source_path: str, matched_scrape_path: str, seed: int,
                              validation_fraction: float = 0.2) -> Dict[str, TrainingExperiment]:
    """
    Build baseline, legacy-scrape, and matched-scrape training experiments.
    """
    
    if not os.path.isfile(matched_scrape_path):
        raise FileNotFoundError(f"Matched scrape CSV not found: {matched_scrape_path}. "
                                f"Generate it with scrape_matched.py --csv {source_path} "
                                f"--output {matched_scrape_path}.")

    source_split = build_source_split(source_path, seed, validation_fraction)
    source_train_texts = source_split.train_texts
    source_train_labels = source_split.train_labels
    validation_texts = source_split.validation_texts
    validation_labels = source_split.validation_labels

    raw_source_texts, raw_source_labels = build_training_data(source_path, fetch_online=False)
    source_texts, _ = _deduplicate_source_rows(raw_source_texts, raw_source_labels)

    base = TrainingExperiment(source_train_texts, source_train_labels, validation_texts, validation_labels)
    experiments = {"url_train only": base}

    old_texts, old_labels = build_training_data(source_path, fetch_online=True)
    raw_source_count = len(raw_source_texts)
    if (old_texts[:raw_source_count] != raw_source_texts
            or old_labels[:raw_source_count] != raw_source_labels):
        raise RuntimeError("The old scraper must preserve supplied CSV rows before appended scraped rows.")
    old_train_texts = list(source_train_texts)
    old_train_labels = list(source_train_labels)
    seen_source_texts = set(source_texts)
    _append_unique_scraped(old_train_texts, old_train_labels, old_texts[raw_source_count:],
                           old_labels[raw_source_count:], seen_source_texts)
    experiments["url_train + old scraping"] = TrainingExperiment(old_train_texts, old_train_labels,
                                                                 validation_texts, validation_labels)

    matched_texts, matched_labels = build_training_data(matched_scrape_path, fetch_online=False)
    matched_train_texts = list(source_train_texts)
    matched_train_labels = list(source_train_labels)
    _append_unique_scraped(matched_train_texts, matched_train_labels, matched_texts, matched_labels, set(source_texts))
    experiments["url_train + scrape_matched"] = TrainingExperiment(matched_train_texts, matched_train_labels,
                                                                   validation_texts, validation_labels)
    return experiments
