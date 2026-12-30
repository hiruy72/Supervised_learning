# Supervised Learning From Scratch: Experiment Report

## 1. Task and dataset

The task is binary classification of the Breast Cancer Wisconsin dataset. It contains 569 examples, 30 numeric features, and two classes. Labels are remapped explicitly to `0 = benign` and `1 = malignant`; malignant is the positive class for all reported metrics and confusion matrices. The fixed seed is 42.

The split is 80% development and 20% held-out test. The development portion is evaluated with stratified five-fold cross-validation. Inputs, labels, random seed, split ratios, and minimum class counts are checked before splitting. Stratification preserves both labels in the held-out partition and in every cross-validation fold. The test set is used once, after cross-validation selects settings.

Preprocessing proceeds in four steps:

1. Load the bundled dataset and remap the dataset's native class IDs so malignant is `1`.
2. Validate that features are a finite, real-valued 2D matrix and labels are aligned, one-dimensional binary values with both classes present.
3. Stratify into 80% development and 20% held-out test subsets using seed 42. Invalid ratios and splits too small to include both classes fail with a clear error.
4. Inside each of five stratified folds, fit a population-standard-deviation scaler on that fold's training rows only. Constant training features use a scale of `1`, and fold-specific means/scales transform only that fold's validation rows. After setting selection, fit once on all development rows and transform the held-out test rows.

## 2. Methods

### KNN

For query point x:

\[
d(x,x_i)=\sqrt{\sum_j(x_j-x_{ij})^2}
\]

or

\[
d(x,x_i)=\sum_j |x_j-x_{ij}|
\]

The K nearest rows vote. A tie is resolved by the nearest neighbor in the candidate set.

### Linear classifier

The score is \(z=xw+b\). Seven activation functions are evaluated: step, linear, sigmoid, tanh, ReLU, leaky ReLU, and softsign. The class thresholds are 0.5 for sigmoid and ReLU, and 0.0 for step, linear, tanh, leaky ReLU, and softsign. Sigmoid, tanh, linear, ReLU, leaky ReLU, and softsign use NumPy MSE-style gradient descent; step uses a perceptron-style update.

## 3. Fair evaluation

- Fold-training-only scaling statistics
- Fixed 42 seed
- 80/20 stratified development/test split
- Stratified five-fold cross-validation used for K, distance, activation, learning rate, and epoch selection
- Held-out test used once
- Accuracy, precision, recall, F1, and confusion matrix

## 4. Results

Run `python supervised_learning.py --seed 42 --output-dir results` to populate tables. On seed 42, validation selected Euclidean KNN with K=1 (F1 0.9398) and a tanh linear classifier with learning rate 0.01 for 100 epochs (F1 0.9882). Held-out test results:

| Model | Accuracy | Malignant precision | Malignant recall | Malignant F1 | Benign precision | Benign recall | Benign F1 | Macro precision | Macro recall | Macro F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KNN | 0.9211 | 0.9024 | 0.8810 | 0.8916 | 0.9315 | 0.9444 | 0.9379 | 0.9170 | 0.9127 | 0.9147 | 68 | 4 | 5 | 37 |
| Linear | 0.9825 | 1.0000 | 0.9524 | 0.9756 | 0.9730 | 1.0000 | 0.9863 | 0.9865 | 0.9762 | 0.9810 | 72 | 0 | 2 | 40 |

### Seven-activation validation ranking

| Rank | Activation | Learning rate | Epochs | Accuracy | Precision | Recall | F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Tanh | 0.01 | 100 | 0.9912 | 1.0000 | 0.9767 | 0.9882 |
| 2 | Sigmoid | 0.01 | 1000 | 0.9825 | 1.0000 | 0.9535 | 0.9762 |
| 3 | ReLU | 0.01 | 500 | 0.9474 | 1.0000 | 0.8605 | 0.9250 |
| 4 | Leaky ReLU | 0.01 | 100 | 0.8947 | 0.7818 | 1.0000 | 0.8776 |
| 5 | Softsign | 0.01 | 100 | 0.8421 | 0.7049 | 1.0000 | 0.8269 |
| 6 | Linear | 0.01 | 100 | 0.6667 | 0.5309 | 1.0000 | 0.6935 |
| 7 | Step | 0.01 | 100 | 0.3772 | 0.3772 | 1.0000 | 0.5478 |

The linear model had the stronger test F1 in this split. KNN missed five malignant cases and incorrectly flagged four benign cases; the linear model missed two malignant cases and had no false positives.

The code writes:

- `results/knn_validation.csv`
- `results/linear_validation.csv`
- `results/test_metrics.csv`
- `results/dataset_split.csv`

## 5. Error analysis

The KNN false negatives and false positives (five and four) and linear false negatives (two) are recorded in the confusion matrices. The full run also records the original test sample IDs and raw mean radius/texture values for each mistake in `results/experiment.json`.

Concrete KNN false positives include sample IDs 411, 110, 209, and 449. Concrete KNN false negatives include IDs 278, 206, 74, 37, and 330. The linear classifier false negatives include IDs 206 and 74. Both models miss sample 206 (mean radius 15.12, mean texture 16.68) and sample 74 (mean radius 13.80, mean texture 15.79), while KNN additionally has local-neighbor sensitivity and the linear model remains restricted to one linear boundary. These values support the conclusion that feature overlap and local/linear decision geometry contribute to errors.

## 6. Limitations

- KNN: prediction cost grows with training-set size and requires an appropriate representation; local behavior can be sensitive to K and feature scaling.
- Linear classifier: assumes one linear boundary and may underfit nonlinear class separation.

## 20-minute presentation outline

1. Objective and dataset (2 min)
2. KNN mathematics and implementation (3 min)
3. KNN experiments and validation (3 min)
4. Linear-classifier mathematics and implementation (3 min)
5. Activation/learning experiments (3 min)
6. Held-out test comparison (3 min)
7. Error analysis and limitations (2 min)
8. Conclusion and final submitted-files slide (1 min)

## Final submitted-files slide

List exactly these files in the final presentation slide:

- `supervised_learning.py`
- `supervised_learning/data.py`
- `supervised_learning/models.py`
- `supervised_learning/metrics.py`
- `supervised_learning/experiment.py`
- `supervised_learning/__init__.py`
- `tests/test_supervised_learning.py`
- `README.md`
- `REPORT.md`
- `requirements.txt`
- `results/dataset_split.csv`
- `results/knn_validation.csv`
- `results/linear_validation.csv`
- `results/test_metrics.csv`
- `results/experiment.json`
- `frontend/index.html`
- `frontend/styles.css`
- `frontend/app.js`
- `frontend/preprocessing.html`
- `frontend/preprocessing.css`
- `frontend/preprocessing.js`
- `frontend/analysis.html`
- `frontend/analysis.css`
- `frontend/analysis.js`
