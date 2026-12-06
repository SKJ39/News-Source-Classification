# News-Source-Classification
Train a binary text classifier that predicts whether a news article comes from Fox News or NBC News, using only the article’s link.

## Training and evaluation

No additional source file needs to be pushed for this comparison, as long as
the repository retains its existing support files: `baseline_model.py`,
`model_nn.py`, `model_tfidf.py`, `build_data.py`, `data_split.py`,
`scrape_matched.py`, `train_tfidf.py`, `train_nn.py`, and `ensemble.py`.
`training_data.py`, `train_model_comparison.py`, and
`evaluate_model_comparison.py` use these files.

The evaluator needs generated model artifacts as well as the source files:

- `url_train.csv` and `data/scraped_matched.csv`
- `data/model_comparison/training.json` and the model checkpoints created by
  `train_model_comparison.py`
- `data/tfidf/oof_probs.npy`, `data/nn/cnn/oof_probs.npy`, and
  `data/nn/bag/oof_probs.npy`, created by the CV tuning scripts
- `data/ensemble/best_trainval.pt`, created by `ensemble.py`

Generate the artifacts and run the evaluation in this order:

```bash
python scrape_matched.py --csv url_train.csv --output data/scraped_matched.csv
python train_model_comparison.py --csv url_train.csv \
  --matched-csv data/scraped_matched.csv --output-dir data/model_comparison
python train_tfidf.py --csv url_train.csv --scraped data/scraped_matched.csv
python train_nn.py --arch cnn --csv url_train.csv --scraped data/scraped_matched.csv
python train_nn.py --arch bag --csv url_train.csv --scraped data/scraped_matched.csv
python ensemble.py --csv url_train.csv --scraped data/scraped_matched.csv
python evaluate_model_comparison.py
```

Use the same CSV, scraped data, fold count, and seed throughout (the defaults
are `url_train.csv`, `data/scraped_matched.csv`, 5 folds, and seed 42). The
evaluator accepts path and split overrides; see
`python evaluate_model_comparison.py --help`. The comparison training script
also fetches its legacy scraped-data variant, so it may require network access.

The CV-tuned summary is computed at evaluation time from the OOF probabilities
and the `trainval + scraped` ensemble checkpoint. It reports the selected
LR/CNN/Bag mixing weights, each model's OOF accuracy, and the ensemble's nested
CV accuracy. Local TEST accuracy, NBC-positive F1, and log-loss are computed
from probabilities on the held-out original-CSV rows. The evaluator then
reports accuracy, F1, and log-loss for each model trained on the three data
configurations. These result groups are distinct: the CV summary uses the
tuning workflow's OOF predictions, while the comparison table evaluates its
saved comparison checkpoints. Scraped examples are training-only and are never
included in evaluation rows.

Log-loss in the comparison checkpoint table uses class probabilities derived
from each model's output scores. Checkpoints are saved as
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
