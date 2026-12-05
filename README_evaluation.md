# News-Source-Classification
Train a binary text classifier that predicts whether a news article comes from Fox News or NBC News, using only the article’s link.

## Training and evaluation

Train the baseline, Linear SVM, new TF-IDF, TextCNN, BagMLP, and their
TF-IDF/CNN/Bag ensemble on three data configurations. Training validates using
accuracy only. The standalone evaluator then measures accuracy on the same
held-out split from the original `url_train.csv`. Validation rows are never
included in training; scraped URLs are never included in evaluation. Duplicate
headline slugs are removed before the stratified split.

```bash
python scrape_matched.py --csv url_train.csv --output data/scraped_matched.csv
python train_model_comparison.py --csv url_train.csv \
  --matched-csv data/scraped_matched.csv --output-dir data/model_comparison
python evaluate_model_comparison.py --csv url_train.csv \
  --model-dir data/model_comparison
```

The training script only trains models, reports validation accuracy, and saves
checkpoints. `evaluate_model_comparison.py` reports accuracy, NBC-positive
binary F1, and log-loss on the same original-CSV holdout. It reads no scraped
CSV files during evaluation; scraped examples may still be present in models
trained on the two scraped-data configurations. Log-loss uses class
probabilities derived from each model's output scores (the Linear SVM scores
are converted with softmax, not separately calibrated). `train_nn.py` and
`train_tfidf_new.py` remain separate CV-tuning workflows. Checkpoints are saved as
`<output-dir>/<model>/<dataset>.pt`, where datasets are `original`,
`original_plus_old_scraped`, and `original_plus_new_scraped`.

## Held-out model results

The following results were produced by `evaluate_model_comparison.py` on 934
held-out unique headline slugs from `url_train.csv`.

| Model | Training data | Accuracy | F1 (NBC) | Log-loss |
|---|---|---:|---:|---:|
| baseline | original | 0.7355 | 0.7259 | 0.6879 |
| baseline | original_plus_old_scraped | 0.7762 | 0.7467 | 0.7047 |
| baseline | original_plus_new_scraped | 0.8426 | 0.8393 | 0.5401 |
| linear_svm | original | 0.8244 | 0.8124 | 0.5169 |
| linear_svm | original_plus_old_scraped | 0.8051 | 0.7759 | 0.4937 |
| linear_svm | original_plus_new_scraped | 0.8651 | 0.8621 | 0.4278 |
| tfidf_new | original | 0.8180 | 0.8041 | 0.4093 |
| tfidf_new | original_plus_old_scraped | 0.7966 | 0.7625 | 0.4305 |
| tfidf_new | original_plus_new_scraped | 0.8651 | 0.8609 | 0.3384 |
| nn | original | 0.7645 | 0.7909 | 0.5662 |
| nn | original_plus_old_scraped | 0.8009 | 0.7842 | 0.5856 |
| nn | original_plus_new_scraped | 0.8383 | 0.8435 | 0.4407 |
| bag | original | 0.7591 | 0.7381 | 0.7285 |
| bag | original_plus_old_scraped | 0.7698 | 0.7309 | 1.0091 |
| bag | original_plus_new_scraped | 0.8405 | 0.8313 | 0.6998 |
| ensemble | original | 0.8126 | 0.8075 | 0.4186 |
| ensemble | original_plus_old_scraped | 0.8019 | 0.7724 | 0.4550 |
| ensemble | original_plus_new_scraped | 0.8619 | 0.8587 | 0.3488 |
