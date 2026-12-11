# Predictive Modelling of Bank Term Deposit Subscription using Random Forest Classification

CMP6202 Artificial Intelligence and Machine Learning – Individual Coursework (2026–27)

## Overview

This project predicts whether a bank customer will subscribe to a term deposit, using only information available **before** a telemarketing call is made. Three supervised classification models are compared – Logistic Regression, Random Forest and Gradient Boosting (`HistGradientBoostingClassifier`) – against a baseline that always predicts "no".

The final model (a tuned Random Forest with an adjusted probability threshold) achieved a test PR-AUC of 0.444, about four times the baseline. Calling the top 20% of customers it ranks highest would reach 62% of all subscribers in the test set.

## Dataset

- **Name:** Bank Marketing (file used: `bank-additional.csv`, 4,119 rows, 20 features + target `y`)
- **Source:** UCI Machine Learning Repository – https://archive.ics.uci.edu/dataset/222/bank+marketing
- **DOI:** 10.24432/C5K306
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Citation:** Moro, S., Rita, P. and Cortez, P. (2014) *Bank Marketing* [Dataset]. UCI Machine Learning Repository.

The original UCI download (`bank+marketing.zip`) is included in this repository, unchanged.

## Repository contents

| File | Description |
|---|---|
| `bank_term_deposit_prediction.ipynb` | Complete, commented notebook: data loading, train/test split, EDA, pre-processing, modelling, tuning and evaluation |
| `bank+marketing.zip` | Original dataset download from UCI (contains `bank-additional.zip` → `bank-additional.csv`) |
| `requirements.txt` | Python packages used |
| `README.md` | This file |

## How to run the code

### Option 1 – Google Colab (recommended, used for this project)

1. Open https://colab.research.google.com and choose **File → Upload notebook**, then select `bank_term_deposit_prediction.ipynb`.
2. Click the **folder icon** in the left sidebar and upload `bank+marketing.zip` from this repository.
3. Choose **Runtime → Run all**.

The first cell unzips the data automatically. The full notebook takes around 5 minutes to run (the grid search cell is the slowest).

### Option 2 – Run locally

```bash
git clone https://github.com/<your-username>/bank-term-deposit-prediction.git
cd bank-term-deposit-prediction
pip install -r requirements.txt
jupyter notebook bank_term_deposit_prediction.ipynb
```

Then run all cells. The `!unzip` commands in the first cell need the `unzip` tool (available by default on macOS, Linux and Colab). On Windows, unzip `bank+marketing.zip` and then `bank-additional.zip` manually into the same folder as the notebook.

## Method summary

1. **Split:** stratified 80/20 train/test split (`random_state=42`) before any EDA, to prevent data leakage.
2. **EDA:** class balance, hidden missing values ("unknown", `pdays = 999`), previous campaign outcome, number of calls, economic indicators, correlations and a data-leakage check on `duration`.
3. **Pre-processing:** removed `duration` (only known after the call), removed `emp.var.rate` and `euribor3m` (near-duplicates of `nr.employed`), replaced `pdays` with a `prev_contacted` flag, one-hot encoded categorical features and standardised numerical features inside a scikit-learn `Pipeline`.
4. **Modelling:** 5-fold stratified cross-validation with PR-AUC as the main metric; class weighting for imbalance.
5. **Improvement:** grid search tuning, comparison of imbalance strategies (none / class weighting / SMOTE) and threshold selection.
6. **Evaluation:** final test-set results, confusion matrix, precision–recall curves, permutation importance and a cumulative gains chart.

## Reproducibility

All random processes use `random_state=42`, so re-running the notebook gives the same split and results.
