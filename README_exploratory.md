# Exploratory analysis

Research question: how sensitive is the news source classifier to individual words in headline slugs?

## Run
Copy `exploratory_analysis.py` to the root of the xiaozhu branch and run:

```bash
python exploratory_analysis.py
```

The script uses the existing dependencies, `url_train.csv`, `data/scraped_matched.csv`, and `data/tfidf/best.json`. It refits the existing logistic regression on TRAINVAL and scraped training rows only. It does not change the submitted model or access leaderboard data.

## Experiments
- Word signals: inspect approximate unigram hash-bucket coefficients for words occurring in at least 30 training documents. Positive coefficients favor NBC, negative coefficients favor Fox. Other n-grams can collide with these hash buckets.
- One-word deletion: compare the original local holdout accuracy, the exact expected accuracy when a word position is chosen uniformly at random, and accuracy when the deletion maximally reduces the original prediction margin. The deletion choice does not use the true label.
- Error analysis: confusion matrix and accuracy by slug length. The longest group contains only 14 examples.

## Results
On 934 local holdout rows, accuracy was 85.76% before deletion, 84.82% for random deletion in expectation, and 79.01% after targeted deletion. These results are for logistic regression, not the final ensemble. The holdout is used for exploratory evaluation, not for selecting new model hyperparameters.

## AI assistance
ChatGPT helped design the experiments, generate and refactor the analysis script, and run and interpret the results. Review the code and independently reproduce the results before submission; report actual AI usage in accordance with the course policy.
