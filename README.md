# Exam score prediction (Kaggle Playground S6E1)

Machine learning project for the M1 Computer and Network Systems at Université Paris-Saclay, 2026. Team "Sharks": Taha Abdelkrim Douik and Mohamed Amine Menadi.

The task is a regression: predict a student's `exam_score` from study habits and context (sleep quality, exam difficulty, facility rating, internet access and others), on the [Kaggle Playground Series S6E1](https://www.kaggle.com/competitions/playground-series-s6e1) data.

## Approach

1. Exploratory analysis: target distribution, missing values, duplicates, correlations after a first label encoding.
2. Encoding: ordinal maps for ordered categories (sleep quality, difficulty, facility rating), one-hot encoding for the rest, train and test columns aligned. Features with no link to the score (`exam_difficulty`, `internet_access`, `id`, `age`) were dropped after checking.
3. Baselines with 5-fold cross-validation (RMSE): linear regression, random forest, XGBoost and a linear SVM (LinearSVR).
4. Final model: a stacking ensemble of XGBoost, LightGBM and CatBoost (2000 trees, low learning rate, regularization), with a Ridge regressor on top.

## Results (5-fold CV RMSE, from the notebook)

| Model | RMSE |
| --- | --- |
| Linear regression | 9.5102 (± 0.0119) |
| Random forest | 9.5408 (± 0.0074) |
| XGBoost | 9.4293 |

Gradient boosting gave the best single-model score, which led to the stacked ensemble used for the submission.

## How to run

The notebook `exam_score_prediction.ipynb` is a Kaggle notebook: open it on Kaggle with the competition data attached, or download the data and change `train_path` and `test_path`.

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost seaborn matplotlib
```

Stack: Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost.
