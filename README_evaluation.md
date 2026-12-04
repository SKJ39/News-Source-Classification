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
