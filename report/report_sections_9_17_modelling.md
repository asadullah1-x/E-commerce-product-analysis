# Report: Modelling (Sections 9 to 17)

Notebook: `notebooks/01_scraping_cleaning_regression.ipynb`, Part 2 (Sections 9 to 17)
Result tables: `report/results/`
Random seed: 14

## 9. Feature Engineering and Rating Classes

The modelling starts from `books_with_missing.csv`, the working copy with 5% artificial missing values in `stock_count` and `category` (50 each). The targets have no missing values.

**Engineered features**

| Feature | How it was made | Why |
|---|---|---|
| `log_title_length`, `log_desc_length` | log1p of the lengths (Section 7) | reduces the right skew; log1p has no fitted parameters, so applying it before the split does not leak |
| `title_word_count` | number of words in the title | a simple size measure of the title |
| `is_series` | title contains `#<number>` | about 31% of books belong to a series |
| `has_subtitle` | title contains `:` | about 31% of books have a subtitle |

All new features have correlations below 0.04 with price and star rating.

**Rating classes (classification target)**

| Class | Stars | Books | Share |
|---|---|---|---|
| Low | 1–2 | 422 | 42.2% |
| Medium | 3 | 203 | 20.3% |
| High | 4–5 | 375 | 37.5% |

The classes are imbalanced (largest/smallest = 2.08), so macro-averaged metrics are used alongside accuracy.

**Inputs per task**
- Regression (target `price`): `star_rating`, `stock_count`, the two log lengths, `title_word_count`, `is_series`, `has_subtitle`, `category`.
- Classification (target `rating_class`): the same, with `price` in place of `star_rating`. The star rating and anything derived from it are excluded.
- Never used: `upc`, `product_url`, `collected_at` (identifiers), the raw title/description text, and the raw lengths. Duplicate price columns and the constant columns (`tax`, `num_reviews`, `product_type`, `in_stock`) were removed in Section 5.

## 10. Train-Test Split

One 80/20 split (800 / 200 books), stratified on the rating class with `random_state=14`, used for both tasks. The class shares in train and test differ by at most 0.3 percentage points. The price distributions are similar (median about £36 in both).

## 11. Preprocessing (training data only)

| Column type | Steps |
|---|---|
| Numeric | median imputation → StandardScaler (regression) or MinMaxScaler (classification) |
| `category` | mode imputation → categories with fewer than 10 training books grouped as "Other" → one-hot encoding |

- Learned from the training set: median `stock_count` = 7, mode `category` = "Default", 20 categories kept (112 training books moved to "Other").
- Missing values: 41 + 37 (train) and 9 + 13 (test) before imputation, 0 after.
- Each task has 28 model columns after encoding.
- Fitting on the training set only is confirmed by the test set's scaled values: test means are not exactly 0, and some MinMax test values exceed 1.
- All preprocessing sits inside scikit-learn pipelines, so it is refitted within every cross-validation fold.

## 12. Feature Selection

Forward selection and backward elimination were written as wrapper loops over the original 8 features. `category` was treated as one block of columns. Each candidate set was scored with 5-fold CV on the training set: Linear Regression with R² for regression, Logistic Regression with macro F1 for classification. A feature had to change the score by at least 0.001 to be added or kept.

| Task | All features | Forward | Backward | Chosen |
|---|---|---|---|---|
| Regression (CV R²) | −0.053 (8) | −0.004 (`star_rating`) | −0.004 (`star_rating`) | `star_rating` |
| Classification (CV macro F1) | 0.308 (8) | 0.331 (`category`, `price`) | 0.333 (`price`, `log_title_length`, `has_subtitle`, `category`) | backward set |

Both methods agree for regression. Even the single selected feature scores below zero, i.e. no better than predicting the mean. Because only one feature survived, the regression models were trained on both the selected set and all 8 features.

## 13. Regression Results (test set, 200 books)

| Feature set | Model | MAE (£) | MSE | RMSE (£) | R² | Train R² |
|---|---|---|---|---|---|---|
| — | Baseline (mean) | 10.88 | 166.68 | 12.91 | −0.010 | 0.000 |
| Selected (1) | Linear Regression | 10.89 | 166.96 | 12.92 | −0.012 | 0.001 |
| Selected (1) | Random Forest | 10.92 | 169.20 | 13.01 | −0.026 | 0.003 |
| Selected (1) | Gradient Boosting | 10.92 | 169.05 | 13.00 | −0.025 | 0.003 |
| All (8) | Linear Regression | 11.33 | 181.04 | 13.46 | −0.097 | 0.029 |
| All (8) | Random Forest | 11.46 | 192.63 | 13.88 | −0.168 | 0.846 |
| All (8) | Gradient Boosting | 11.18 | 180.68 | 13.44 | −0.095 | 0.308 |

No model beats the mean baseline. Adding features makes every model worse. The Random Forest on all features overfits heavily (train R² 0.846 vs test −0.168).

## 14. Classification Results (test set, 200 books)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | AUC (macro OvR) | Train F1 |
|---|---|---|---|---|---|---|
| Baseline (most frequent) | 0.420 | 0.140 | 0.333 | 0.197 | 0.500 | 0.198 |
| Logistic Regression | 0.390 | 0.253 | 0.319 | 0.273 | 0.515 | 0.356 |
| KNN (k=5) | 0.390 | 0.355 | 0.339 | 0.326 | 0.493 | 0.528 |
| Random Forest | 0.375 | 0.315 | 0.324 | 0.315 | 0.492 | 1.000 |

- One-vs-rest ROC curves lie on the diagonal (class AUCs 0.455–0.541).
- The Medium class is almost never predicted (recall 0.00–0.07; predicted for 2.5–11.5% of books against a true share of 20.5%).
- Accuracy is below the majority baseline for every model, which is why macro F1 is the main metric. With AUC ≈ 0.5, resampling or class weights would only shift errors between classes. The limiting factor is the absence of signal, not the imbalance.

## 15. Evaluation

**Best models (test set)**
- Regression: Linear Regression on `star_rating`, RMSE £12.92, R² −0.012. This is equal to the baseline.
- Classification: KNN (k=5), macro F1 0.326, but macro AUC 0.493.

**Overfitting and underfitting**

The selected-feature regressors underfit: train and test R² are both about 0. The all-feature Random Forest (R² gap 1.014), the all-feature Gradient Boosting (0.403) and the Random Forest classifier (F1 gap 0.685) overfit.

**5-fold cross-validation (training set)**
- Every regression model has a CV R² below 0. The all-feature Random Forest is the worst and least stable (−0.152 ± 0.071).
- Classification CV ranks Random Forest (0.351 ± 0.038) above Logistic Regression (0.333 ± 0.013) and KNN (0.312 ± 0.032). This is a different order from the test set, and the gaps are within one standard deviation, so the classifiers are effectively tied.

**Hyperparameter tuning (GridSearchCV, 5-fold CV on the training set)**

| Model | Best parameters | Before | After |
|---|---|---|---|
| Random Forest regressor (all features) | max_depth=3, min_samples_leaf=50, max_features='sqrt' | test RMSE 13.88, R² −0.168, train R² 0.846 | test RMSE 12.93, R² −0.013, train R² 0.016 |
| KNN classifier | k=3, distance weights, Manhattan | CV F1 0.312, test F1 0.326 | CV F1 0.395, test F1 0.308 |
| Random Forest classifier | defaults (no depth limit, sqrt, leaf 1) | test F1 0.315 | unchanged |

Tuning removed the regressor's overfitting but only brought it to baseline level. KNN's CV gain did not carry over to the test set, which is a sign of an optimistic selection on noisy data.

**Feature importance**

The tuned Random Forests rank the continuous features highest: `log_desc_length` for price, and `price` and `log_title_length` for rating. With R² ≈ 0 and AUC ≈ 0.5, this reflects the trees' preference for many-valued features rather than real predictive signal. Linear Regression coefficients for the numeric features are small (−£0.28 to +£1.48).

**Limitations**
1. Price, rating and stock on this practice site appear randomly generated.
2. Few informative columns remain after removing constant and duplicate fields.
3. 1,000 books, small categories, and a 200-book test set make model rankings unstable.
4. Class boundaries are a design choice, and Medium is under-represented.
5. `num_reviews` is 0 for every book, so the ratings are not based on real reviews.
6. The artificial missing values are completely random, which is easier than real missing data.

## 16a. Advanced Technique: TF-IDF Text Features

**Why:** the description is the only rich text field, but the models only used its length.

**What:** `TfidfVectorizer` (English stop words, min_df=5, max_df=0.5, 1,000 features, sublinear tf), fitted on the training descriptions only and placed inside the pipeline. The matrix is 800 × 1,000 with 3.67% non-zero cells.

**Effect** (same model with and without the TF-IDF columns, all 8 tabular features in both):

| Task | Metric | Tabular only | + TF-IDF |
|---|---|---|---|
| Price (RidgeCV) | CV R² | −0.0037 | −0.0037 |
| Price (RidgeCV) | Test R² | −0.0107 | −0.0107 |
| Rating (Logistic Regression) | CV macro F1 | 0.308 | 0.305 |
| Rating (Logistic Regression) | Test macro F1 | 0.279 | 0.247 |
| Rating (Logistic Regression) | Test macro AUC | 0.510 | 0.482 |

RidgeCV chose the strongest penalty available (alpha = 10,000), which effectively ignores the inputs. For the rating, the extra columns added noise and lowered the test scores. The highest-weighted words have no meaningful link to price or rating. Conclusion: the description words carry no information about the generated prices and ratings.

## 17. Model Training Log

The notebook prints and saves `report/results/model_training_log.txt` with:
- roll numbers, start/end time (UTC), Python and library versions, and the seed
- the input file path and its SHA-256
- split sizes, imputation values, class counts, and the feature sets
- the best models with their test metrics, the tuned parameters, and the TF-IDF settings

## Conclusion

Both prediction tasks are at chance level. No model beats the mean-price baseline for regression, and all classifiers have a macro AUC of about 0.5. This agrees with the EDA correlations and the hypothesis tests (Section 16b). The weak results are reported as they are, and no target-revealing fields were added to improve the scores.
