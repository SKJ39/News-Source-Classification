# News-Source-Classification
Train a binary text classifier that predicts whether a news article comes from Fox News or NBC News, using only the article’s link.

## Training and evaluation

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

Use the same CSV, scraped data, fold count, and seed throughout (the defaults are `url_train.csv`, `data/scraped_matched.csv`, 5 folds, and seed 42). The evaluator accepts path and split overrides; see `python evaluate_model_comparison.py --help`. The comparison training script also fetches its legacy scraped-data variant, so it may require network access.

The CV-tuned summary is computed at evaluation time from the OOF probabilities and the `trainval + scraped` ensemble checkpoint. It reports the selected LR/CNN/Bag mixing weights, each model's OOF accuracy, and the ensemble's nested CV accuracy. Local TEST accuracy, NBC-positive F1, and log-loss are computed from probabilities on the held-out original-CSV rows. The evaluator then reports accuracy, F1, and log-loss for each model trained on the three data configurations.

The comparison ensemble uses fixed LR/CNN/Bag mixing weights of `0.65`, `0.10`, and `0.25`, respectively, in `train_model_comparison.py`. These weights sum to `1.0` and determine the relative contribution of each component when the ensemble's held-out performance is evaluated. They are used consistently for each training-data configuration so that the ensemble row represents the final model architecture fairly and is comparable across original, legacy-scraped, and matched-scraped training data.

These result groups are distinct: the CV summary uses the tuning workflow's OOF predictions, while the comparison table evaluates its saved comparison checkpoints. Scraped examples are training-only and are never included in evaluation rows.

Log-loss in the comparison checkpoint table uses class probabilities derived from each model's output scores. Checkpoints are saved as `<output-dir>/<model>/<dataset>.pt`, where datasets are `original`, `original_plus_old_scraped`, and `original_plus_new_scraped`.

## CV-selected LR/CNN/Bag ensemble results

The ensemble mix is selected from out-of-fold probabilities on the training rows, not on the held-out test rows. For the saved five-fold artifacts, the selected LR/CNN/Bag mix is `0.65 / 0.10 / 0.25`. The ensemble's full-OOF tuning accuracy is `86.46%`, and the nested five-fold accuracy is `85.97%`.

| Model | 5-fold CV / OOF | Local TEST accuracy | F1 (NBC) | Log-loss |
|---|---:|---:|---:|---:|
| TF-IDF LR | 86.05% | 85.76% | 0.854 | 0.354 |
| TextCNN | 83.49% | 84.26% | 0.852 | 0.429 |
| BagMLP | 83.75% | 84.48% | 0.834 | 0.882 |
| Ensemble (`0.65 / 0.10 / 0.25`) | 86.46% (nested 85.97%) | 86.08% | 0.856 | 0.335 |

These values are computed by `evaluate_model_comparison.py` from saved OOF probabilities and the `data/ensemble/best_trainval.pt` checkpoint. The local TEST score is the held-out evaluation for the final tuned ensemble workflow; it is not used to select the mixing weights.

## Held-out model results

The following results were produced by `evaluate_model_comparison.py` on 934 held-out unique headline slugs from `url_train.csv`.

| Model | Training data | Accuracy | F1 (NBC) | Log-loss |
|---|---|---:|---:|---:|
| baseline | original | 0.7355 | 0.7259 | 0.6879 |
| baseline | original_plus_old_scraped | 0.7677 | 0.7389 | 0.7012 |
| baseline | original_plus_new_scraped | 0.8426 | 0.8393 | 0.5401 |
| tfidf_new | original | 0.8191 | 0.8064 | 0.4011 |
| tfidf_new | original_plus_old_scraped | 0.8084 | 0.7820 | 0.4351 |
| tfidf_new | original_plus_new_scraped | 0.8597 | 0.8556 | 0.3384 |
| nn | original | 0.8116 | 0.8005 | 0.4309 |
| nn | original_plus_old_scraped | 0.7794 | 0.7923 | 0.5450 |
| nn | original_plus_new_scraped | 0.8287 | 0.8354 | 0.4267 |
| bag | original | 0.7495 | 0.7254 | 1.3063 |
| bag | original_plus_old_scraped | 0.7602 | 0.7106 | 1.4895 |
| bag | original_plus_new_scraped | 0.8330 | 0.8227 | 0.9908 |
| ensemble | original | 0.8094 | 0.7954 | 0.4156 |
| ensemble | original_plus_old_scraped | 0.8062 | 0.7768 | 0.4404 |
| ensemble | original_plus_new_scraped | 0.8683 | 0.8635 | 0.3427 |
