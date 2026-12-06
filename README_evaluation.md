# News-Source-Classification
Train a binary text classifier that predicts whether a news article comes from Fox News or NBC News, using only the article’s link.

## Training and evaluation

Train the baseline, new TF-IDF, TextCNN, BagMLP, and their TF-IDF/CNN/Bag
ensemble on three data configurations. The standalone evaluator then measures accuracy on the same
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
probabilities derived from each model's output scores. The comparison defaults
now use the selected settings: TF-IDF `C=10`, TextCNN for 5 epochs, BagMLP for
8 epochs at learning rate `0.01`, scraped rows at weight `0.5`, and ensemble
mixing weights `0.65/0.10/0.25`. `train_nn.py` and
`train_tfidf_new.py` remain separate CV-tuning workflows. Checkpoints are saved as
`<output-dir>/<model>/<dataset>.pt`, where datasets are `original`,
`original_plus_old_scraped`, and `original_plus_new_scraped`.

## Held-out model results

The following results were produced by `evaluate_model_comparison.py` on 934
held-out unique headline slugs from `url_train.csv`.

| Model | Training data | Accuracy | F1 (NBC) | Log-loss |
|---|---|---:|---:|---:|
| baseline | original | 0.7355 | 0.7259 | 0.6879 |
| baseline | original_plus_old_scraped | 0.7730 | 0.7408 | 0.7150 |
| baseline | original_plus_new_scraped | 0.8426 | 0.8393 | 0.5401 |
| tfidf_new | original | 0.8191 | 0.8064 | 0.4011 |
| tfidf_new | original_plus_old_scraped | 0.8084 | 0.7804 | 0.4317 |
| tfidf_new | original_plus_new_scraped | 0.8597 | 0.8556 | 0.3384 |
| nn | original | 0.8116 | 0.8005 | 0.4309 |
| nn | original_plus_old_scraped | 0.8116 | 0.8057 | 0.4716 |
| nn | original_plus_new_scraped | 0.8287 | 0.8354 | 0.4267 |
| bag | original | 0.7495 | 0.7254 | 1.3063 |
| bag | original_plus_old_scraped | 0.7719 | 0.7237 | 1.4779 |
| bag | original_plus_new_scraped | 0.8330 | 0.8227 | 0.9908 |
| ensemble | original | 0.8094 | 0.7954 | 0.4156 |
| ensemble | original_plus_old_scraped | 0.8073 | 0.7772 | 0.4396 |
| ensemble | original_plus_new_scraped | 0.8683 | 0.8635 | 0.3427 |

**Exploratory Data Augmentation Experiments** 

`training_data.py`, `train_model_comparison.py`, and `evaluate_model_comparison.py` compare model performance across different training-data configurations using fixed experimental settings. The results informed our dataset selection but differ from the final model evaluation, which uses cross-validation-based hyperparameter selection.
