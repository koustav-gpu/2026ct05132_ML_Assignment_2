# Handwritten Digit Classification — UCI Optical Recognition of Handwritten Digits Dataset

## Problem Statement
Automatic recognition of handwritten digits (for example on forms, cheques or postal codes) is a classic pattern-recognition task in which the system must map a small grey-scale image to one of ten classes. The objective of this project is to build, train, save, and compare five supervised machine learning classification models—**Logistic Regression**, **Decision Tree Classifier**, **K-Nearest Neighbors (kNN)**, **Gaussian Naive Bayes**, and **Random Forest (Ensemble)**—to predict the digit (`target`: `0`–`9`) shown in an 8×8 image using its 64 pixel-intensity features.

---

## Dataset Description
- **Dataset:** Optical Recognition of Handwritten Digits (`sklearn.datasets.load_digits`, exported to `data/full_dataset.csv`)
- **Source:** UCI Machine Learning Repository (Optical Recognition of Handwritten Digits, test-set copy bundled with scikit-learn)
- **Why Selected:** Contains **1,797 rows** and **65 columns** (64 input features + 1 multi-class target), exceeding the assignment's minimum requirements of 1,000 instances and 12 features. It is a genuine 10-class problem, so it exercises multi-class AUC and macro-averaged metrics, and it clearly separates linear, distance-based, tree-based and probabilistic models.
- **Duplicate Handling:** Checked for duplicate rows prior to splitting — **0** duplicates found, so all **1,797** records were kept (`X_train`: 1,437 rows; `X_test`: 360 rows exported to `data/test_data.csv`). The code drops duplicates automatically if present.
- **Target Variable (`target`):** Integer digit label `0`–`9` (10 classes)
- **Feature Types:**
  - **Numerical features (64):** `pixel_0_0` … `pixel_7_7` — integer pixel intensities in the range 0–16 for an 8×8 image.
  - **Categorical features (0):** none.
- **Missing Values & Preprocessing:** Checked for missing values — **0** found in any column. A leak-free `ColumnTransformer` is nevertheless built inside each model `Pipeline` and fitted strictly on `X_train`, using `SimpleImputer(strategy="median")` (+ `StandardScaler()` for Logistic Regression and kNN only) for numerical features and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` for any categorical features (none here). Scaling is skipped for Decision Tree, Random Forest and Gaussian Naive Bayes. The split is a stratified 80:20 train-test split (`random_state=5132`).
- **Class Distribution:** Near-balanced — each digit has between **174** (class `8`) and **183** (class `3`) instances (≈9.7%–10.2% each; max/min ratio **1.05**). Stratified splitting keeps class shares in train and test within **0.2 percentage points** of each other. Because imbalance is negligible, macro averaging is used and no resampling or class weighting is required.

---

## GitHub Repository Link
- **Repository URL:** `https://github.com/koustav-gpu/2026ct05132_ML_Assignment_2.git`
- **Expected Structure:**
  ```text
  project-folder/
  ├── ML_Assignment_2.ipynb
  ├── requirements.txt
  ├── README.md
  ├── data/
  │   ├── full_dataset.csv
  │   └── test_data.csv
  ├── model/
  │   ├── logistic_regression.pkl
  │   ├── decision_tree.pkl
  │   ├── k_nearest_neighbors.pkl
  │   ├── naive_bayes.pkl
  │   └── random_forest.pkl
  └── results/
      ├── metrics_comparison.csv
      ├── metrics_bar_chart.png
      ├── metrics_heatmap.png
      ├── roc_comparison.png
      ├── confusion_matrices.png
      └── class_distribution.png
  ```

---

## Execution Instructions
1. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `ML_Assignment_2.ipynb` in Jupyter Notebook, JupyterLab, Google Colab or the BITS Virtual Lab (`SEED = 5132`; use **Restart & Run All**).
3. The notebook checks duplicates and missing values, creates the stratified 80:20 split, saves `data/test_data.csv`, trains and saves all five model pipelines (preprocessing included) into `model/`, prints the comparison table, and generates the evaluation charts in `results/`.

---

## Model Configurations & Evaluation Metrics Comparison Table
Configurations: Logistic Regression (`C=1.0`, `max_iter=2000`, scaled inputs) · Decision Tree (`max_depth=12`, `min_samples_leaf=2`) · kNN (`k=5`, distance-weighted, scaled inputs) · Gaussian Naive Bayes (`var_smoothing=1e-6`) · Random Forest (`n_estimators=300`). Multi-class AUC is one-vs-rest, macro-averaged; Precision, Recall and F1 are macro-averaged; MCC is the multi-class generalisation. All metrics are computed on the 360-row hold-out test set.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9611 | 0.9989 | 0.9620 | 0.9612 | 0.9612 | 0.9569 |
| Decision Tree | 0.8528 | 0.9340 | 0.8569 | 0.8523 | 0.8528 | 0.8368 |
| kNN | 0.9722 | 0.9939 | 0.9729 | 0.9721 | 0.9721 | 0.9692 |
| Naive Bayes | 0.8611 | 0.9633 | 0.8698 | 0.8613 | 0.8610 | 0.8468 |
| Random Forest (Ensemble) | 0.9694 | 0.9996 | 0.9700 | 0.9693 | 0.9694 | 0.9661 |

---

## Graph Representation (Visualizations)
- **Grouped Bar Chart (`results/metrics_bar_chart.png`):** Compares `Accuracy`, `AUC`, `Precision`, `Recall`, `F1`, and `MCC` across all five classification models (y-axis starts at 0.80 to make differences visible).
- **Metric Heatmap (`results/metrics_heatmap.png`):** All 30 metric values in one view.
- **ROC Curves (`results/roc_comparison.png`):** Micro-averaged one-vs-rest True Positive Rate against False Positive Rate with micro-AUC for each model relative to a random classifier baseline.
- **Confusion Matrices (`results/confusion_matrices.png`)** and **Class Distribution (`results/class_distribution.png`)** support the observations below.

![Metrics bar chart](results/metrics_bar_chart.png)
![ROC curves](results/roc_comparison.png)
![Metrics heatmap](results/metrics_heatmap.png)
![Confusion matrices](results/confusion_matrices.png)

---

## Observations on Model Performance

| ML Model Name | Observation about model performance |
| :--- | :--- |
| Logistic Regression | Achieves very strong ranking performance (**AUC = 0.9989**) with **Accuracy = 0.9611** and **MCC = 0.9569**, misclassifying only 14 of 360 test images. Once pixels are standardised the digit classes are close to linearly separable, so a simple linear model is highly competitive; its errors are isolated (e.g. 4 predicted as 9 and 9 predicted as 8, two images each). |
| Decision Tree | Weakest on most metrics (**Accuracy = 0.8528**, **AUC = 0.9340**, **MCC = 0.8368**), misclassifying 53 images. A single tree makes axis-aligned splits on individual pixels and so captures neighbouring-pixel patterns poorly; even with `max_depth=12` and `min_samples_leaf=2` it is high-variance, and its coarse leaf probabilities explain the lower AUC. Its largest error is 2 predicted as 3 (5 images). |
| kNN | Records the highest **Accuracy (0.9722)**, **Precision (0.9729)**, **Recall (0.9721)**, **F1 (0.9721)** and **MCC (0.9692)** with only 10 errors. Images of the same digit cluster tightly in the 64-dimensional pixel space, so distance-weighted voting with `k=5` works very well. Its AUC (**0.9939**) is slightly below Logistic Regression and Random Forest because vote fractions give coarser probability scores. |
| Naive Bayes | Shows low overall scores (**Accuracy = 0.8611**, **F1 = 0.8610**, **MCC = 0.8468**) though **AUC = 0.9633** is respectable. The conditional-independence and Gaussian assumptions are violated by strongly correlated neighbouring pixels and skewed pixel intensities, producing over-confident wrong predictions (largest errors: 2 predicted as 8 and 9 predicted as 3, 5 images each). |
| Random Forest (Ensemble) | Ranks first in **AUC (0.9996)** and is essentially tied with kNN on every other metric (**Accuracy = 0.9694**, **F1 = 0.9694**, **MCC = 0.9661**; 11 errors). Averaging 300 decorrelated trees removes the variance that hurts the single Decision Tree, a gain of about 11.7 accuracy points. |
| Overall Winner for your dataset? | **kNN** is the overall winner on the threshold-based metrics — highest **Accuracy (0.9722)**, **F1 (0.9721)** and **MCC (0.9692)** — with **Random Forest (Ensemble)** a near-tie that has the best **AUC (0.9996)**. The gap between kNN, Random Forest and Logistic Regression is only 1–4 test images, so their ranking is not statistically decisive; the gap to Decision Tree and Naive Bayes is clear. Results come from a single seeded split without hyper-parameter tuning. |
