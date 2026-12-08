# Predicting Bank Account Ownership in East Africa

Traditional machine learning vs. deep learning on survey data from Kenya, Rwanda, Tanzania and Uganda.

Author: Harmony Naomi Niyongabo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hniyongabo/financial_inclusion_summative/blob/main/Financial_Inclusion_(5).ipynb)

- Video: https://youtu.be/2oid8_oKD-I
- Data, models, figures, results and TensorBoard logs: [Google Drive](https://drive.google.com/drive/folders/1p3r0whgqyN77tWMuHmgAFyLNb0ys6vIV?usp=sharing)

## Mission

My mission is to empower women through technology. This project predicts who has a bank account and checks whether the model serves women as well as men.

## Dataset

[Financial Inclusion in Africa](https://www.kaggle.com/datasets/dhiebtarak/financial-inclusion-in-africa) (Zindi, via Kaggle): 23,524 survey rows from 2016–2018, 10 features. Only 14.1% have an account. No missing values. 1,746 rows have identical answers but opposite labels.

## Method

- Dropped `uniqueid` and `year`; added 6 engineered features (urban phone owner, working age, formal job, head of household, married, education score).
- Stratified 70/15/15 split (seed 42); scaling and one-hot encoding fitted on training rows only.
- Class weights for imbalance; models compared on validation PR-AUC; cut-off tuned on validation; test set used once.

| Run | Model / change | Val PR-AUC | Val ROC-AUC | Gap |
|---|---|---|---|---|
| E1 | Logistic regression, original columns | 0.545 | 0.845 | 0.008 |
| E2 | E1 + engineered features | 0.547 | 0.848 | 0.007 |
| **E3** | **Random forest (300 trees, depth 12)** | **0.568** | 0.860 | 0.045 |
| E4 | Gradient boosting | 0.551 | 0.861 | 0.029 |
| E5 | E4 tuned by random search | 0.555 | 0.861 | 0.018 |
| E6 | E5 with cut-off 0.647 | 0.555 | 0.861 | 0.018 |
| E8 | Neural network 64-32, no regularisation | 0.550 | 0.852 | 0.049 |
| E9 | E8 + early stopping | 0.576 | 0.863 | 0.019 |
| E10 | E9 + dropout 0.3 | 0.574 | 0.866 | 0.016 |
| E11 | Deeper (128-64-32), lr 0.0005 | 0.571 | 0.866 | 0.016 |
| **E12** | **64-32, dropout 0.3, batch norm** | **0.578** | 0.862 | 0.018 |

*Gap = training − validation ROC-AUC. There is no E7. Full table: `results/experiment_results_table.csv`.*

## Results (test set)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Random forest (E3) | 0.447 | 0.700 | 0.546 | 0.591 | 0.867 |
| Neural network (E12) | 0.477 | 0.648 | 0.550 | 0.581 | 0.869 |
| Always predict "no" | 0 | 0 | 0 | 0.141 | 0.500 |

- The two approaches tie; the forest is faster and simpler.
- Regularisation and the cut-off mattered more than the algorithm.
- The model misses more women (recall 0.63 vs 0.76 for men), rural people (0.60) and Rwandans (0.58). Use it to study exclusion, not to decide who gets services.

## Repository

```
Financial_Inclusion_(5).ipynb   # Full pipeline
requirements.txt
README.md
```

Data, saved models, figures, results CSVs and TensorBoard logs (`tensorboard_logs.zip`) are in the Google Drive folder.

## How to run

1. Open the notebook in Colab (badge above).
2. Upload `kaggle.json` so the first cell can download the data, or unzip `financial_inclusion_dataset.zip` from the Drive folder next to the notebook.
3. Run all cells. Skip the last cell (Google Drive copy) if not needed.

Locally: `pip install -r requirements.txt`, then run the notebook. View logs with `tensorboard --logdir logs/fit` after unzipping `tensorboard_logs.zip` into `logs/`.

## Limitations

Duplicate answers can appear in both train and test sets; no income or distance-to-bank data; four countries surveyed in different years; small subgroup counts.
