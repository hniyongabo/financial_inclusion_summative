# Predicting Bank Account Ownership in East Africa

**Traditional machine learning vs. deep learning on survey data from Kenya, Rwanda, Tanzania and Uganda.**

Author: Harmony Naomi Niyongabo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hniyongabo/financial_inclusion_summative/blob/main/Financial_Inclusion_(5).ipynb)

- Notebook: [`Financial_Inclusion_(5).ipynb`](Financial_Inclusion_(5).ipynb)
- Video presentation: https://youtu.be/2oid8_oKD-I
- Data, models, figures, results and TensorBoard logs: [Google Drive folder](https://drive.google.com/drive/folders/1p3r0whgqyN77tWMuHmgAFyLNb0ys6vIV?usp=sharing)

---

## The question

Given a few answers from a household survey, can we tell whether a person has a bank account?

**Mission.** My mission is to empower women through technology, and in this project that means financial empowerment. A bank account lets a woman save, borrow and receive payments in her own name, and global data shows women in East Africa are still less likely than men to hold one [1], [2]. This project uses machine learning to understand who is left out of the formal financial system, and checks openly whether the model itself serves women as well as men.

In the held-out test set, 10.7% of women have an account, against 19.0% of men. A model that shows *who* is excluded, and which groups it struggles to recognise, can help target inclusion programmes at the people they currently miss. The project also asks:

1. Do engineered features help?
2. Do neural networks beat tree-based models on this kind of table [5], [6]?
3. Which people do the models miss, and are women among them?

## Key results

| Model | Cut-off | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Random forest (E3) | 0.537 | 0.836 | 0.447 | 0.700 | 0.546 | 0.591 | 0.867 |
| Neural network (E12) | 0.684 | 0.850 | 0.477 | 0.648 | 0.550 | 0.581 | 0.869 |
| Always predict "no" | – | 0.859 | 0.000 | 0.000 | 0.000 | 0.141 | 0.500 |

*Test set, 3,529 rows, scored once. Each model's cut-off was tuned on validation data (best F1), never on test data.*

- **The two approaches tie.** Neither family is clearly better. The forest trains in about 3 seconds and needs no scaling or tuning of epochs.
- **The data sets the ceiling, not the model.** 1,746 rows (7.4%) give identical answers but opposite labels, so no model can separate them.
- **Engineered features help only a little** (validation ROC-AUC 0.845 → 0.848, logistic regression).
- **Regularisation and the cut-off matter more than the algorithm.** Early stopping and dropout cut the neural network's overfitting gap from 0.049 to 0.016; moving the boosting cut-off from 0.5 to 0.647 raised F1 from 0.498 to 0.555.
- **Accuracy is misleading.** Always answering "no" has the highest accuracy and finds nobody.
- **The model is least reliable for Rwanda, rural people and women** (see below). It finds 63% of women who have an account but 76% of men, so the gap in the data carries into the model.

## Dataset

- **Source:** [Financial Inclusion in Africa](https://zindi.africa/competitions/financial-inclusion-in-africa) (Zindi) [3], downloaded from the [Kaggle copy](https://www.kaggle.com/datasets/dhiebtarak/financial-inclusion-in-africa) (`Train.csv`)
- **Size:** 23,524 survey rows, 13 columns, collected 2016–2018
- **Countries:** Rwanda 8,735 (2016), Tanzania 6,620 (2017), Kenya 6,068 (2018), Uganda 2,101 (2018)
- **Target:** `bank_account` (Yes / No). Only **14.1%** (3,312) answer Yes
- **Features (10):** country, location type, phone access, household size, age, gender, relationship to head, marital status, education, job type

**Data audit findings**

- No missing values.
- `uniqueid` and `year` were dropped: the ID repeats across countries (8,735 distinct values in 23,524 rows), and the year is fully determined by the country.
- 31.9% of rows (7,497) share their answers with another row; 484 of those answer patterns, covering 1,746 rows, have conflicting labels.
- Outliers by the IQR rule (241 ages, 381 household sizes; age up to 100, household size up to 21) are plausible and were kept. Standard scaling limits their effect.
- "Don't know" answers (8 marital status, 35 education, 126 job type) are rare and were kept as their own category.

## Method

### Engineered features

| Feature | Definition | Account rate (0 → 1) |
|---|---|---|
| `mobile_urban` | Has a phone **and** lives in a city | 9.9% → 25.2% |
| `is_working_age` | Age 25–60 | 8.9% → 16.6% |
| `is_formal_employed` | Government or formal private job | 11.1% → 60.4% |
| `is_head` | Head of household | 9.7% → 17.7% |
| `is_married` | Married / living together | 11.3% → 17.4% |
| `education_ord` | Education score 0–4 (keeps the order of levels) | 3.9% (none) → 51.1% (tertiary) |

### Preprocessing

- `StandardScaler` on numeric columns (age, household size, education score); `OneHotEncoder(handle_unknown="ignore")` on the 8 categorical columns; binary flags passed through.
- 39 model inputs with original columns only, 45 with engineered features.
- Scaling and encoding are fitted on training rows only, inside a scikit-learn `Pipeline`, so nothing leaks from validation or test data.

### Data split

- 70% train (16,465), 15% validation (3,530), 15% test (3,529)
- Stratified, so every part has 14.08% account holders
- Seed 42

### How models are judged

- **Main metric:** PR-AUC, because it focuses on the rare positive class [7]
- **Also reported:** precision, recall, F1, ROC-AUC, and the training-minus-validation ROC-AUC gap (a measure of overfitting)
- **Selection:** the best model per family is chosen on validation PR-AUC. Its cut-off is set on validation data (best F1). It is then scored once on the test set.
- **Imbalance:** handled with class weights (`balanced`; 0.58 for No, 3.55 for Yes), not synthetic samples

### Experiments

| Run | Model | Settings | Why |
|---|---|---|---|
| E1 | Logistic regression | C=1, balanced, original columns | Baseline |
| E2 | Logistic regression | E1 + 6 engineered features | Tests the features |
| E3 | Random forest | 300 trees, max depth 12, min leaf 5, balanced | Captures interactions between answers [4] |
| E4 | Histogram gradient boosting | learning rate 0.05, 200 rounds, balanced | Often strongest on tables [5] |
| E5 | Gradient boosting, tuned | Random search (10 candidates, 3-fold CV, PR-AUC): lr 0.03, 400 rounds, 15 leaves, min leaf 80, L2 5.0 | E3 and E4 overfit |
| E6 | E5 with tuned cut-off | Cut-off 0.647 instead of 0.5 | Balanced weights overpredict "Yes" |
| E8 | Neural network | Layers 64-32, 30 epochs, no regularisation | Neural baseline |
| E9 | Neural network | E8 + early stopping (val PR-AUC, patience 6) | Stops memorising |
| E10 | Neural network | E9 + dropout 0.3 | Units cannot rely on each other |
| E11 | Neural network | Layers 128-64-32, dropout 0.3, lr 0.0005 | Tests depth |
| E12 | Neural network | Layers 64-32, dropout 0.3, batch normalisation | Steadier training |

*There is no E7; the numbering skips from E6 to E8.*

All runs after E1 use the original + engineered features. E1–E5 also get 5-fold stratified cross-validation on the training data. All networks use ReLU layers, a sigmoid output, binary cross-entropy, the Adam optimiser (lr 0.001 unless stated), `tf.data` batches of 128, class weights, and at most 40 epochs (E9–E12) with the best weights restored.

### Validation results

| Run | F1 | PR-AUC | ROC-AUC | Gap | CV ROC-AUC | CV PR-AUC |
|---|---|---|---|---|---|---|
| E1 | 0.500 | 0.545 | 0.845 | 0.008 | 0.850 ± 0.010 | 0.563 ± 0.022 |
| E2 | 0.502 | 0.547 | 0.848 | 0.007 | 0.852 ± 0.010 | 0.566 ± 0.024 |
| E3 | 0.522 | **0.568** | 0.860 | 0.045 | 0.857 ± 0.008 | 0.576 ± 0.021 |
| E4 | 0.506 | 0.551 | 0.861 | 0.029 | 0.858 ± 0.007 | 0.578 ± 0.017 |
| E5 | 0.498 | 0.555 | 0.861 | 0.018 | 0.861 ± 0.009 | 0.582 ± 0.019 |
| E6 | 0.555 | 0.555 | 0.861 | 0.018 | – | – |
| E8 | 0.485 | 0.550 | 0.852 | 0.049 | – | – |
| E9 | 0.487 | 0.576 | 0.863 | 0.019 | – | – |
| E10 | 0.497 | 0.574 | 0.866 | 0.016 | – | – |
| E11 | 0.494 | 0.571 | 0.866 | 0.016 | – | – |
| E12 | 0.494 | **0.578** | 0.862 | 0.018 | – | – |

*Cut-off 0.5 except E6. Bold marks the model selected from each family. Gap = training ROC-AUC − validation ROC-AUC.*

The full table, with every setting, the split and the notes for each run, is saved to `results/experiment_results_table.csv`. Each neural network run has its own TensorBoard log in `logs/fit/E8` … `logs/fit/E12`, so the numbers above can be traced to the logged training curves.

## Who the model misses

Random forest (E3), test set, cut-off 0.537:

| Group | Rows | Account rate | Precision | Recall | False-positive rate |
|---|---|---|---|---|---|
| Kenya | 898 | 27.3% | 0.48 | 0.77 | **0.31** |
| Rwanda | 1,320 | 10.7% | 0.38 | **0.58** | 0.12 |
| Tanzania | 964 | 8.9% | 0.47 | 0.70 | 0.08 |
| Uganda | 347 | 7.2% | 0.41 | 0.68 | 0.08 |
| Female | 2,103 | 10.7% | 0.43 | **0.63** | 0.10 |
| Male | 1,426 | 19.0% | 0.46 | 0.76 | 0.21 |
| Rural | 2,170 | 11.1% | 0.39 | **0.60** | 0.12 |
| Urban | 1,359 | 18.8% | 0.49 | 0.79 | 0.19 |

- Women who have an account are found less often than men (recall 0.63 vs 0.76) [8]. Fewer women in the data have an account, so the model learns the male pattern better. For a mission focused on women, this is the most important error to fix before any real use.
- Rwanda has the lowest recall, even though it has the most data and a higher account rate than Tanzania or Uganda. The pooled model may not capture its patterns. Rwanda was surveyed in 2016, the other countries later.
- Kenya gets the most false alarms, because its higher account rate pushes the model to say "Yes" more often there.

**Use these models to study financial exclusion, not to decide who receives services.**

## Repository structure

```
financial_inclusion_summative/
├── Financial_Inclusion_(5).ipynb   # Full pipeline: audit → features → experiments → evaluation
├── requirements.txt
├── README.md
└── .gitignore
```

Only the notebook is stored on GitHub. Running it creates the folders below, and the last cell copies them to the [Google Drive folder](https://drive.google.com/drive/folders/1p3r0whgqyN77tWMuHmgAFyLNb0ys6vIV?usp=sharing):

```
Financial_Inclusion_Assignment/   (Google Drive)
├── financial_inclusion_dataset.zip     # Train.csv, Test.csv, VariableDefinitions.csv
├── tensorboard_logs.zip                # fit/E8 … fit/E12, one folder per network run
├── results/
│   ├── experiment_results_table.csv    # Every run (E1–E12)
│   ├── final_test_results.csv          # Test scores of the two selected models
│   └── subgroup_errors.csv             # Errors by country, gender and location
├── figures/
│   ├── dl_learning_curves.png          # Loss and ROC-AUC curves for E8, E10, E12
│   ├── traditional_learning_curve.png  # Random forest learning curve
│   ├── confusion_matrices.png
│   └── roc_pr_curves.png
└── models/
    ├── best_traditional_model.joblib       # E3, includes its own preprocessing
    ├── preprocessor_for_deep_model.joblib  # Needed to feed the network
    ├── best_deep_model.keras               # E12
    ├── best_deep_model.h5
    └── best_deep_model_savedmodel/
```

## How to run

The notebook was built for **Google Colab** and runs top to bottom in a few minutes on a CPU runtime.

1. Open the notebook with the **Open in Colab** badge above.
2. Upload your Kaggle API key (`kaggle.json`) so the first cell can download the data:
   ```
   !kaggle datasets download -d dhiebtarak/financial-inclusion-in-africa
   !unzip -o financial-inclusion-in-africa.zip
   ```
   Or download `financial_inclusion_dataset.zip` from the Drive folder and unzip it next to the notebook.
3. Run all cells in order. Outputs go to `results/`, `figures/`, `models/` and `logs/`.
4. The last cell mounts Google Drive and copies the outputs there. Skip it if you don't need it.

**Running locally:**

```bash
pip install -r requirements.txt jupyter
# Put Train.csv in the project folder, then:
jupyter notebook "Financial_Inclusion_(5).ipynb"
```

The notebook's first setup cell installs these pinned versions. Skip the Kaggle download cell if you already have `Train.csv`, and skip the Google Drive cell at the end.

**View training logs:**

```bash
unzip tensorboard_logs.zip -d logs
tensorboard --logdir logs/fit
```

**Load a saved model:**

```python
import joblib, tensorflow as tf

forest = joblib.load("models/best_traditional_model.joblib")       # takes the feature DataFrame directly
prep   = joblib.load("models/preprocessor_for_deep_model.joblib")  # apply before the network
net    = tf.keras.models.load_model("models/best_deep_model.keras")

# Both expect the 10 original columns plus the 6 engineered features (see Section 7 of the notebook).
p_forest = forest.predict_proba(X)[:, 1] >= 0.537
p_net    = net.predict(prep.transform(X)).ravel() >= 0.684
```

## Requirements

Python 3 with:

```
pandas==2.2.3
numpy==2.1.3
scikit-learn==1.6.1
tensorflow==2.21.0
matplotlib==3.10.0
seaborn==0.13.2
joblib==1.6.0
```

The Kaggle CLI is also needed for the download cell (pre-installed in Colab). All randomness is fixed with seed 42 (`PYTHONHASHSEED`, Python, NumPy, TensorFlow), and TensorFlow runs with deterministic operations.

## Limitations

- Duplicate rows can fall in both training and test sets, so scores may be slightly optimistic.
- No income, savings or distance-to-bank variables.
- Data is from 2016–2018, covers only four countries, and each country was surveyed in a different year.
- Group results rest on small numbers (Uganda's recall comes from 25 account holders) and can move by a few points.
- Neural network F1 varies slightly between runs, so small differences between networks should not be over-read.

## Next steps

- Split the data so identical answers stay together, to measure the effect of duplicates.
- Set a separate cut-off for each country, and check one per gender, to close the recall gap for women.
- Add income and distance-to-bank features.
- Combine the forest and the network into one ensemble.

## References

[1] A. Demirgüç-Kunt, L. Klapper, D. Singer, and S. Ansar, *The Global Findex Database 2021*. Washington, DC: World Bank, 2022.
[2] F. Allen, A. Demirgüç-Kunt, L. Klapper, and M. S. Martinez Peria, "The foundations of financial inclusion," *J. Financ. Intermediation*, vol. 27, pp. 1–30, 2016.
[3] Zindi, "Financial Inclusion in Africa," 2019. [Online]. Available: https://zindi.africa/competitions/financial-inclusion-in-africa
[4] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.
[5] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" in *Proc. NeurIPS*, 2022.
[6] R. Shwartz-Ziv and A. Armon, "Tabular data: Deep learning is not all you need," *Inf. Fusion*, vol. 81, pp. 84–90, 2022.
[7] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLoS ONE*, vol. 10, no. 3, e0118432, 2015.
[8] M. Hardt, E. Price, and N. Srebro, "Equality of opportunity in supervised learning," in *Proc. NeurIPS*, 2016.

The full reference list is in the report.
