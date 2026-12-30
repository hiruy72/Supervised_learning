# Supervised Learning From Scratch — Complete Master Guide

One self-contained document covering **everything** about the project (excluding frontend code): what the project and data are about, every concept and comparison, exact mathematical derivations with worked numeric examples, the end-to-end flow, **line-by-line** explanation of every Python file with pros & cons vs. alternatives, complete results, how to run it, and what is currently missing or out of sync.

---

## Table of Contents

1. [What This Project Is About & Why It Exists](#1-what-this-project-is-about--why-it-exists)
2. [The Dataset: Breast Cancer Wisconsin (Diagnostic)](#2-the-dataset-breast-cancer-wisconsin-diagnostic)
3. [End-to-End Pipeline Flow](#3-end-to-end-pipeline-flow)
4. [Core ML Concepts & Comparisons](#4-core-ml-concepts--comparisons)
5. [Exact Math & Worked Numeric Examples](#5-exact-math--worked-numeric-examples)
6. [Line-by-Line Walkthrough of Every Python File](#6-line-by-line-walkthrough-of-every-python-file)
   - [6.1 `supervised_learning.py`](#61-supervised_learningpy)
   - [6.2 `supervised_learning/__init__.py`](#62-supervised_learning__init__py)
   - [6.3 `supervised_learning/data.py`](#63-supervised_learningdatapy)
   - [6.4 `supervised_learning/models.py`](#64-supervised_learningmodelspy)
   - [6.5 `supervised_learning/metrics.py`](#65-supervised_learningmetricspy)
   - [6.6 `supervised_learning/experiment.py`](#66-supervised_learningexperimentpy)
   - [6.7 `tests/test_supervised_learning.py`](#67-teststest_supervised_learningpy)
7. [Complete Experiment Results (`seed = 42`)](#7-complete-experiment-results-seed--42)
8. [How to Run Everything](#8-how-to-run-everything)
9. [Current Status: What Is Missing or Out of Sync](#9-current-status-what-is-missing-or-out-of-sync)

---

## 1. What This Project Is About & Why It Exists

- **Task:** Supervised **binary classification** — predict whether a breast tumor biopsy is **benign (`0`)** or **malignant (`1`)**.
- **Why "from scratch" in NumPy?** Calling `sklearn.neighbors.KNeighborsClassifier` or `LogisticRegression` hides how distance voting, tie-breaking, scaling, activation functions, derivatives, gradient descent, and classification metrics actually work. Here, both models, the scaler, and all metrics are written directly with NumPy. `scikit-learn` is used **only** to load the dataset and run the stratified split.
- **Why compare KNN and a Linear Classifier?** They represent the two foundational model families:
  - **KNN** — non-parametric, instance-based (*lazy*), local/flexible boundary, distance-driven.
  - **Linear Classifier** — parametric, model-based (*eager*), single flat hyperplane boundary, gradient-driven.
- **Why compare 7 activations?** To see how smoothness, boundedness, zero-centering, and gradient flow change optimization behavior across `step`, `linear`, `sigmoid`, `tanh`, `relu`, `leaky_relu`, and `softsign`.

---

## 2. The Dataset: Breast Cancer Wisconsin (Diagnostic)

Loaded via `sklearn.datasets.load_breast_cancer()`.

- **1 row** = 1 patient's tumor sample measured from a digitized microscope image of a **Fine Needle Aspirate (FNA)** of a breast mass.
- **569 total samples**, **30 real-valued numeric features**, **0 missing values**.
- **10 base physical properties of cell nuclei**, each recorded in 3 summary forms (`mean`, `error` = standard error, `worst` = mean of the 3 largest values):

| # | Base Property | Physical Meaning | Column Names |
|---:|---|---|---|
| 1 | Radius | Distance from center to perimeter | `mean radius`, `radius error`, `worst radius` |
| 2 | Texture | Std. dev. of grayscale intensities (roughness) | `mean texture`, `texture error`, `worst texture` |
| 3 | Perimeter | Total boundary length | `mean perimeter`, `perimeter error`, `worst perimeter` |
| 4 | Area | Surface area of nucleus | `mean area`, `area error`, `worst area` |
| 5 | Smoothness | Local variation in radius lengths | `mean smoothness`, `smoothness error`, `worst smoothness` |
| 6 | Compactness | $\text{perimeter}^2 / \text{area} - 1.0$ | `mean compactness`, `compactness error`, `worst compactness` |
| 7 | Concavity | Severity of inward contour indentations | `mean concavity`, `concavity error`, `worst concavity` |
| 8 | Concave points | Number of inward contour indentations | `mean concave points`, `concave points error`, `worst concave points` |
| 9 | Symmetry | Left-right symmetry | `mean symmetry`, `symmetry error`, `worst symmetry` |
| 10 | Fractal dimension | Boundary irregularity ("coastline approximation" − 1) | `mean fractal dimension`, `fractal dimension error`, `worst fractal dimension` |

### Class Encoding (Remapped Explicitly)
| Encoded Label | Class | Count | Share | Original `sklearn` ID |
|---:|---|---:|---:|---:|
| `0` | **benign** (negative) | 357 | 62.7% | `1` |
| `1` | **malignant** (positive) | 212 | 37.3% | `0` |

**Why remap?** `sklearn` natively uses `malignant = 0`. In healthcare, malignant is the condition to detect. Mapping `malignant = 1` ensures `TP`, `FN` (missed cancer), precision, recall, and F1 all measure **malignant detection**.

### Stratified Split Counts (`seed = 42`)
| Partition | Total | Benign (`0`) | Malignant (`1`) | Malignant % | Role |
|---|---:|---:|---:|---:|---|
| **Training** | 341 (60%) | 214 | 127 | 37.24% | Fit scaler, store in KNN, train Linear `w, b` |
| **Validation** | 114 (20%) | 71 | 43 | 37.72% | Compare 16 KNN + 63 Linear configs |
| **Test** | 114 (20%) | 72 | 42 | 36.84% | Final unbiased exam — evaluated **once** |

---

## 3. End-to-End Pipeline Flow

```text
load_dataset()  ──►  remap labels (malignant = 1, benign = 0)
                           │
                           ▼
     stratified_split(60% train / 20% val / 20% test, seed=42, return_indices=True)
                           │
                           ▼
     Save raw copies: X_train_raw, X_test_raw (for reporting physical units)
                           │
                           ▼
     StandardScalerNumPy().fit(X_train)     ←── FIT ON TRAINING ONLY
     transform(X_train), transform(X_val), transform(X_test)
                           │
            ┌──────────────┴──────────────┐
            ▼                             ▼
   KNN Grid Search               Linear Grid Search
   2 metrics × 8 K values        7 activations × 3 LRs × 3 epochs
   = 16 configs on X_val         = 63 configs on X_val
            │                             │
            └──── Select winner by ───────┘
                 (val F1, val acc)
                           │
                           ▼
     Evaluate BOTH winners ONCE on held-out X_test (114 rows)
                           │
                           ▼
     Compute 2-feature (mean radius, mean texture) illustrative boundary (48×48 grid)
     Collect misclassified test sample IDs & sort 30 linear weights by |w|
                           │
                           ▼
     Write 4 CSVs + results/experiment.json
```

---

## 4. Core ML Concepts & Comparisons

### 4.1 Basic Vocabulary
- **Feature ($X$):** An input measurement (one of the 30 columns).
- **Label ($y$):** The true known class (`0` or `1`).
- **Prediction ($\hat{y}$):** The model's guessed class.
- **Parameter:** Learned automatically from `X_train` (e.g., Linear weights `w` and bias `b`).
- **Hyperparameter:** Set before training and selected via `X_val` (`k`, `metric`, `activation`, `learning_rate`, `epochs`).
- **Data leakage:** Allowing `X_val` or `X_test` information to influence preprocessing or training (prevented by fitting the scaler only on `X_train`).
- **Overfitting (high variance):** Memorizing noise in training data (e.g., `K=1` reacts strongly to single noisy neighbors).
- **Underfitting (high bias):** Model too rigid or poorly trained to capture the pattern (e.g., `step` activation).

### 4.2 KNN vs. Single-Unit Linear Classifier
| Aspect | `NumPyKNN` | `NumPyLinearClassifier` |
|---|---|---|
| Family | Non-parametric, lazy learner | Parametric, eager learner |
| `fit()` cost | Instant (stores `X_train, y_train`) | Iterative (`epochs` passes) |
| `predict()` cost | $O(N_{\text{train}} \cdot d)$ per query | $O(d)$ per query (one dot product) |
| Memory at inference | Entire training set | 30 weights + 1 bias |
| Boundary shape | Local, flexible, jagged | One flat hyperplane ($Xw + b = 0$) |
| Scaling sensitivity | Very high | High |
| Test F1 on this dataset | `0.8916` | **`0.9756`** |

### 4.3 Key Design Choices: Pros & Cons vs. Alternatives

| Step | Choice Made | Pros | Cons | Rejected Alternative(s) & Trade-off |
|---|---|---|---|---|
| **Data validation** | Fail-fast exceptions on NaN/Inf/bad shapes | Catches corrupt data immediately; zero silent leakage | Caller must clean bad inputs | Silent mean imputation hides bugs & can leak stats |
| **Positive class** | Remap `malignant = 1` | Recall/FN/TP directly track cancer detection | Differs from raw `sklearn` IDs | Keeping `malignant = 0` inverts medical meaning |
| **Split strategy** | 60/20/20 stratified (`seed=42`) | Unbiased test set; preserves ~37% ratio; reproducible | Single-split variance | 80/20 lacks validation set; K-fold CV is 5–10× more complex |
| **Scaling** | Z-score (`ddof=0`), train-only | Zero-centered; outlier-tolerant; matches `sklearn` | Still shifted by extreme outliers | Min-Max crushed by single outliers; RobustScaler adds complexity |
| **Constant features** | `scale = 1.0` when `std == 0` | Prevents `0/0 = NaN` | None | Raw division crashes with `NaN`/`inf` |
| **KNN distance** | Both Euclidean ($L_2$) and Manhattan ($L_1$) | Compares straight-line vs. outlier-resistant norms | 2× validation runs | Euclidean-only misses norm comparison |
| **KNN tie rule** | Nearest candidate (`kind="stable"`) | Deterministic & respects proximity | Arbitrary only if exact equal distance | Random tie-break hurts reproducibility |
| **Linear init** | `rng.normal(0, 0.01, d)`, `b = 0` | Breaks symmetry; avoids initial saturation | Slightly seed-dependent | Large init saturates `sigmoid`/`tanh`; zeros bad habit for MLPs |
| **Linear loss** | Full-batch MSE gradient descent | One uniform formula for all 6 differentiable activations | Slower gradient for saturated `sigmoid` | BCE is better for `sigmoid` only; invalid for unbounded/negative outputs |
| **`tanh` targets** | Map `{0, 1}` → `{-1, +1}` | Matches `tanh`'s `(-1, 1)` range; boundary centered at `0` | Special case in `fit()` | `{0, 1}` targets waste half of `tanh`'s range |
| **Model selection** | `max` by `(val_f1, val_accuracy)` | Balances catching cancer & avoiding false alarms | Ignores probability calibration | Accuracy alone hides missed malignant cases on imbalanced data |
| **2D boundary grid** | `48 × 48` (`2,304` points) | Smooth enough, compact JSON, fast | Illustrative 2-feature view only | `500 × 500` takes `250,000` KNN predictions & bloats JSON 100× |

### 4.4 Confusion Matrix & Metrics
Rows = **actual**, Columns = **predicted**:
- `TN` (`[0, 0]`): benign predicted benign
- `FP` (`[0, 1]`): benign falsely flagged malignant (*false alarm*)
- `FN` (`[1, 0]`): malignant missed as benign (*most dangerous error*)
- `TP` (`[1, 1]`): malignant caught

| Metric | Formula | What It Measures |
|---|---|---|
| **Accuracy** | $(TP+TN)/(TP+TN+FP+FN)$ | Overall fraction correct |
| **Precision** | $TP/(TP+FP)$ | Reliability of malignant predictions |
| **Recall** | $TP/(TP+FN)$ | Fraction of real malignant cases caught |
| **F1** | $2PR/(P+R)$ | Harmonic mean balancing Precision & Recall |
| **Macro P / R / F1** | $(\text{Benign} + \text{Malignant})/2$ | Equal 50/50 weight for both classes |

---

## 5. Exact Math & Worked Numeric Examples

### 5.1 Real Z-Score Example (`X_train[0]`, from `results/experiment.json`)
| Feature | Raw $x$ | Train Mean $\mu$ | Train Std $\sigma$ (`ddof=0`) | $(x - \mu)/\sigma$ |
|---|---:|---:|---:|---:|
| `mean radius` | `14.78` | `14.1078` | `3.4855` | **`+0.1928`** |
| `mean texture` | `23.94` | `19.5836` | `4.3495` | **`+1.0016`** |
| `mean perimeter` | `97.40` | `91.7243` | `23.9249` | **`+0.2372`** |

### 5.2 Worked KNN Tie-Break Example (`test_knn_tie_uses_nearest_neighbor_as_rule`)
Query $q = (1, 0)$, `K = 2`, Euclidean:
- $x_0 = (0, 0)$ label `0`: $d = \sqrt{(1-0)^2 + (0-0)^2} = 1.0$
- $x_1 = (2, 0)$ label `1`: $d = \sqrt{(1-2)^2 + (0-0)^2} = 1.0$
- $x_2 = (0, 2)$ label `0`: $d = \sqrt{(1-0)^2 + (0-2)^2} = 2.236$

`argsort(kind="stable")[:2]` picks `[0, 1]` → vote tie (`1` vs `1`) → `nearest_order[0]` picks index `0` → predicts **`0`**.

### 5.3 Linear Classifier Chain Rule (All 7 Activations)
For batch $X \in \mathbb{R}^{n \times d}$, weights $w \in \mathbb{R}^d$, bias $b \in \mathbb{R}$, target $t \in \mathbb{R}^n$:
$$z = Xw + b, \qquad \hat{a} = a(z), \qquad L = \frac{1}{n}\sum_{i=1}^n (\hat{a}_i - t_i)^2$$
$$\frac{\partial L}{\partial \hat{a}} = \frac{2}{n}(\hat{a} - t), \qquad \frac{\partial L}{\partial z} = \frac{\partial L}{\partial \hat{a}} \odot a'(z)$$
$$\nabla_w L = X^\top \frac{\partial L}{\partial z}, \qquad \nabla_b L = \sum_{i=1}^n \frac{\partial L}{\partial z_i}$$
$$w \leftarrow w - \eta \nabla_w L, \qquad b \leftarrow b - \eta \nabla_b L$$

| Activation | Formula $a(z)$ | Derivative $a'(z)$ | Target $t$ | Threshold |
|---|---|---|---|---:|
| `sigmoid` | $1 / (1 + e^{-\text{clip}(z,-500,500)})$ | $a(z)(1-a(z))$ | `{0, 1}` | `0.5` |
| `tanh` | $\tanh(z)$ | $1 - a(z)^2$ | `{-1, +1}` | `0.0` |
| `linear` | $z$ | $1$ | `{0, 1}` | `0.0` |
| `relu` | $\max(z, 0)$ | $1$ if $z \ge 0$ else $0$ | `{0, 1}` | `0.5` |
| `leaky_relu` | $z$ if $z \ge 0$ else $0.01z$ | $1$ if $z \ge 0$ else $0.01$ | `{0, 1}` | `0.0` |
| `softsign` | $z / (1 + |z|)$ | $1 / (1 + |z|)^2$ | `{0, 1}` | `0.0` |
| `step` | $1$ if $z \ge 0$ else $0$ | Perceptron rule (no gradient) | `{0, 1}` | `0.0` |

---

## 6. Line-by-Line Walkthrough of Every Python File

### 6.1 `supervised_learning.py`
- **L1:** `from supervised_learning.experiment import main` — imports CLI runner from package.
- **L4:** `if __name__ == "__main__":` — prevents `main()` from running if this file is imported.
- **L5:** `main()` — launches argument parsing and experiment execution.

### 6.2 `supervised_learning/__init__.py`
- **L1:** Package docstring; marks `supervised_learning/` as a regular Python package for clean imports and `pytest`.

### 6.3 `supervised_learning/data.py`
- **L1:** `import numpy as np`
- **L2:** `from sklearn.datasets import load_breast_cancer`
- **L3:** `from sklearn.model_selection import train_test_split`
- **L6:** `def _feature_matrix(X):`
- **L7–L10:** Converts `X` via `np.asarray(X)`; catches ragged/non-rectangular input and raises a clean `ValueError` preserving traceback (`from exc`).
- **L12–L13:** Rejects anything not 2D (`raw.ndim != 2`).
- **L14–L15:** Rejects empty arrays (`0` rows or `0` features).
- **L16–L17:** Rejects complex-valued arrays (`np.iscomplexobj`).
- **L18–L21:** Casts to `np.float64` with `copy=False` (zero extra RAM if already `float64`); wraps non-numeric failures in `ValueError`.
- **L22–L23:** Rejects `NaN`, `+inf`, `-inf` (`not np.isfinite(features).all()`).
- **L24:** Returns validated 2D `float64` matrix.
- **L27:** `def _binary_labels(y, sample_count):`
- **L28–L31:** Converts `y` to NumPy array or raises `ValueError`.
- **L32–L33:** Enforces 1D array (`labels.ndim != 1`).
- **L34–L35:** Enforces `len(labels) == sample_count`.
- **L36–L37:** Enforces all labels in `(0, 1)`.
- **L38–L39:** Requires at least one `0` and at least one `1`.
- **L40:** Returns compact `np.int8` labels (1 byte each).
- **L43–L49:** `StandardScalerNumPy.__init__` initializes `self.mean`, `self.scale`, `self.n_features_in` to `None`.
- **L51–L52:** `fit(self, X)` validates `X` via `_feature_matrix`.
- **L53–L55:** Inside `np.errstate(over="ignore", invalid="ignore")`, computes column mean and population std (`ddof=0`).
- **L56–L57:** Raises `ValueError` if float64 overflow produced non-finite mean/std.
- **L59:** Stores `self.mean = mean`.
- **L60:** `self.scale = np.where(scale == 0, 1.0, scale)` (constant feature guard).
- **L61:** Stores `self.n_features_in = features.shape[1]`.
- **L62:** Returns `self` for method chaining.
- **L64–L66:** `transform(self, X)` raises `RuntimeError` if not fitted yet.
- **L67:** Validates `X`.
- **L68–L72:** Raises `ValueError` if feature count does not match `self.n_features_in`.
- **L73–L74:** Computes `(features - self.mean) / self.scale` using saved training stats only.
- **L75–L76:** Raises `ValueError` if transformed output contains `NaN`/`inf`.
- **L77:** Returns scaled matrix.
- **L80–L83:** `stratified_split` validates `X` and `y`.
- **L84:** `source_indices = np.arange(len(features))` tracks original row IDs through shuffling.
- **L86–L89:** Validates `seed` is a non-`bool` integer in `[0, 2**32 - 1]`.
- **L91–L99:** Validates `train_size`, `val_size` are finite floats, `> 0`, summing to `< 1`.
- **L101–L103:** Ensures each class has `>= 3` samples.
- **L105–L111:** Computes exact `train_count`, `remainder_count`, `validation_fraction = val_size / (1.0 - train_size)`, `validation_count`, `test_count`; checks each split has `>= 2` rows.
- **L113–L128:** First stratified split: `train` (60%) vs `remainder` (40%), carrying `source_indices`.
- **L129–L143:** Second stratified split: `remainder` → `val` (20% total) vs `test` (20% total).
- **L144–L148:** Wraps sklearn stratification errors into a readable `ValueError`.
- **L150–L156:** Double-checks all 3 subsets contain both `{0, 1}`.
- **L158–L170:** Returns 9 items when `return_indices=True`, else the 6 arrays.
- **L173–L188:** `load_dataset()` loads `load_breast_cancer()`, looks up `"malignant"` and `"benign"` by name, validates schema, records `dataset.source_target_values`, remaps `malignant → 1`, `benign → 0`, updates `target_names = ["benign", "malignant"]`, returns `dataset`.

### 6.4 `supervised_learning/models.py`
- **L4–L11:** `NumPyKNN.__init__` validates `k >= 1` and `metric in ("euclidean", "manhattan")`.
- **L13–L20:** `fit()` stores `self.X` (`float`) and `self.y`; validates `k <= len(self.X)` and binary `{0, 1}` labels.
- **L22–L25:** `predict()` converts `X` to `float`, initializes `predictions = []`, loops over each query `row`.
- **L26–L29:** Computes Euclidean or Manhattan distance vector to all training rows (`axis=1`).
- **L30:** `nearest = np.argsort(distances, kind="stable")[: self.k]`.
- **L31–L32:** Extracts neighbor labels and counts votes with `np.bincount(..., minlength=2)`.
- **L33–L35:** Tie-break picks the label of the single closest candidate neighbor.
- **L36–L37:** Non-tie picks `int(np.argmax(counts))`.
- **L38:** Returns `np.asarray(predictions)`.
- **L41–L59:** `NumPyLinearClassifier.__init__` whitelists all 7 activations and stores `learning_rate`, `epochs`, `seed`.
- **L61–L74:** `_activate(score)` computes all 7 activations (clipping `sigmoid` to `[-500, 500]`).
- **L76–L91:** `_activate_derivative(score)` computes exact analytical derivative for each activation.
- **L93–L98:** `fit()` casts inputs, seeds `np.random.default_rng(self.seed)`, sets `w = rng.normal(0.0, 0.01, X.shape[1])` and `b = 0.0`.
- **L99:** Maps targets to `{-1, +1}` for `tanh`, else keeps `{0, 1}`.
- **L101–L109:** For `step`: sample-by-sample perceptron rule updating `w, b` whenever wrong.
- **L110–L116:** For the other 6: full-batch MSE gradient descent (`score` → `output` → `gradient_output` → `gradient_score` → update `w` and `b`).
- **L117:** Returns `self`.
- **L119–L120:** `decision_scores(X)` returns raw `X @ self.w + self.b`.
- **L122–L133:** `predict(X)` activates scores and thresholds at `0.5` (`sigmoid`, `relu`) or `0.0` (others), returning integer `{0, 1}`.

### 6.5 `supervised_learning/metrics.py`
- **L4–L14:** `confusion_matrix()` checks 1D and equal length, fills `2×2` integer matrix `[[TN, FP], [FN, TP]]`.
- **L17–L19:** Unpacks `tn, fp, fn, tp = matrix.ravel()`.
- **L20–L23:** Computes malignant `accuracy`, `precision`, `recall`, `f1` (zero-guarded).
- **L24–L30:** Computes benign `benign_precision`, `benign_recall`, `benign_f1` (zero-guarded).
- **L31–L33:** Computes unweighted `macro_precision`, `macro_recall`, `macro_f1`.
- **L34–L50:** Returns JSON-safe dict with Python `float`/`int` and `matrix.tolist()`.

### 6.6 `supervised_learning/experiment.py`
- **L13–L18:** `write_csv()` creates parent directory, writes UTF-8 CSV with `newline=""` (avoids blank rows on Windows).
- **L21–L37:** Loads data, runs stratified split with `return_indices=True`, saves `X_train_raw` and `X_test_raw` before scaling.
- **L38–L43:** Fits `StandardScalerNumPy` on `X_train` only, transforms all 3 sets.
- **L45–L61:** Evaluates 16 KNN configs on `X_val`, selects best by `(f1, accuracy)`, refits winner on `X_train`.
- **L63–L97:** Evaluates 63 Linear configs on `X_val`, selects best by `(f1, accuracy)`, refits winner on `X_train`.
- **L99–L102:** Evaluates both winners **once** on `X_test`.
- **L103–L165:** Builds `preprocessing` metadata (class mapping, split counts, row-0 scaling stats for all 30 features).
- **L166–L193:** Retrains illustrative 2-feature models on `("mean radius", "mean texture")` and evaluates a `48 × 48` grid padded by 8%.
- **L195–L212:** Records misclassified test cases with 1-based original `sample_id`, error type, actual/predicted labels, and raw radius/texture.
- **L214–L228:** Saves 2D test points and sorts all 30 linear weights descending by `abs(best_linear.w)`.
- **L229–L250:** Packs `analysis` (with `visualization_only: True` disclaimer) and `test_results`.
- **L252–L291:** Writes 4 CSVs + `results/experiment.json`, returns `experiment`.
- **L294–L307:** `main()` parses `--seed` (default `42`) and `--output-dir` (default `"results"`), runs experiment, prints summary.

### 6.7 `tests/test_supervised_learning.py` (22 Passed)
- **L10–L39 (3 tests):** Scaler zero-mean/constant-column, train-only fit (no leakage from `[[100.0]]`), rejects unfitted/NaN/mismatch/1D/overflow.
- **L42–L87 (7 tests):** Split sizes `[30, 10, 10]`, both classes per split, disjoint indices covering all rows, bad proportions (4 parametrized), length mismatch, label `2`, `< 3` class counts, negative seed, `inf`.
- **L90–L96 (1 test):** Verifies `benign=0`, `malignant=1` remapping against raw `sklearn`.
- **L99–L103 (1 test):** Verifies KNN `K=2` tie-break picks nearest neighbor (`0`).
- **L106–L112 (1 test):** Verifies `sigmoid` reaches `>= 75%` on 1D separable data.
- **L115–L130 (2 tests):** Verifies `tp=tn=fp=fn=1`, macro metrics `0.5`, and rejects mismatched lengths.
- **L133–L156 (7 tests):** Parametrized over all 7 activations verifying output shape and `{0, 1}` values (`threshold` param is currently unused in the test body).

---

## 7. Complete Experiment Results (`seed = 42`)

### 7.1 KNN Validation F1 (All 16 Configs)
| Metric | K=1 | K=3 | K=5 | K=7 | K=9 | K=11 | K=15 | K=21 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Euclidean F1** | **0.9398** | 0.9383 | 0.9383 | 0.9250 | 0.9114 | 0.9250 | 0.9250 | 0.9250 |
| **Manhattan F1** | 0.9398 | 0.9383 | 0.9250 | 0.9114 | 0.9114 | 0.9114 | 0.9250 | 0.9250 |

### 7.2 Linear Classifier — Best Config per Activation (Validation)
| Rank | Activation | Best LR | Best Epochs | Accuracy | Precision | Recall | F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **Tanh** | 0.01 | 100 | **0.9912** | **1.0000** | 0.9767 | **0.9882** |
| 2 | **Sigmoid** | 0.01 | 1000 | 0.9825 | **1.0000** | 0.9535 | 0.9762 |
| 3 | **ReLU** | 0.01 | 500 | 0.9474 | **1.0000** | 0.8605 | 0.9250 |
| 4 | **Leaky ReLU** | 0.01 | 100 | 0.8947 | 0.7818 | **1.0000** | 0.8776 |
| 5 | **Softsign** | 0.01 | 100 | 0.8421 | 0.7049 | **1.0000** | 0.8269 |
| 6 | **Linear** | 0.01 | 100 | 0.6667 | 0.5309 | **1.0000** | 0.6935 |
| 7 | **Step** | 0.01 | 100 | 0.3772 | 0.3772 | **1.0000** | 0.5478 |

### 7.3 Held-Out Test Set (Evaluated Once)
| Model | Accuracy | Malignant P / R / F1 | Benign P / R / F1 | Macro P / R / F1 | TN | FP | FN | TP |
|---|---:|---|---|---|---:|---:|---:|---:|
| **KNN (`euclidean, K=1`)** | 0.9211 | 0.9024 / 0.8810 / 0.8916 | 0.9315 / 0.9444 / 0.9379 | 0.9170 / 0.9127 / 0.9147 | 68 | 4 | 5 | 37 |
| **Linear (`tanh, 0.01, 100`)** | **0.9825** | **1.0000 / 0.9524 / 0.9756** | **0.9730 / 1.0000 / 0.9863** | **0.9865 / 0.9762 / 0.9810** | **72** | **0** | **2** | **40** |

### 7.4 Top 5 Linear Feature Weights (Standardized)
1. `worst perimeter`: `+0.1665`
2. `worst radius`: `+0.1571`
3. `worst area`: `+0.1535`
4. `worst texture`: `+0.1509`
5. `worst concave points`: `+0.1447`

### 7.5 Misclassified Test Samples
- **Shared False Negatives (both models missed):** Sample `#206` (`mean radius 15.12`, `mean texture 16.68`) and Sample `#74` (`13.80`, `15.79`).
- **KNN-only False Negatives:** `#278` (`18.81`, `19.98`), `#37` (`14.25`, `21.72`), `#330` (`16.26`, `21.88`).
- **KNN-only False Positives:** `#411` (`11.36`, `17.57`), `#110` (`11.34`, `21.26`), `#209` (`13.11`, `22.54`), `#449` (`14.53`, `19.34`).

---

## 8. How to Run Everything

```powershell
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Run the experiment (writes results/*.csv and results/experiment.json)
python supervised_learning.py --seed 42 --output-dir results

# 3. Run all 22 unit tests
python -m pytest -q

# 4. (Optional) View the browser dashboard
python -m http.server 8000
# Open http://localhost:8000/frontend/
```

---

## 9. Current Status: What Is Missing or Out of Sync

1. **GitHub publishing not done:** `git remote -v` is empty; still needs a private repo under `yohannes4321`, collaborator access, and push of `main`.
2. **Uncommitted changes:** `frontend/analysis.html`, `frontend/analysis.css`, and `frontend/analysis.js` have unstaged edits adding the 7-activation comparison section.
3. **Slide/report discrepancies:**
   - Slide 8 of `Supervised_Learning_From_Scratch.pptx` still says **"Fourteen focused tests pass"** instead of **22**.
   - `REPORT.md` lines 70–75 omit `results/experiment.json` from the "The code writes:" list.
   - `REPORT.md` lines 99–126 and Slide 9 omit `Supervised_Learning_From_Scratch.pptx` itself.
4. **Minor code/test gaps:**
   - No end-to-end test for `experiment.py` / `run_experiment()`.
   - Unused `threshold` parameter in `test_all_activation_outputs_have_binary_predictions`.
   - `models.py` and `metrics.py` have lighter input validation than `data.py` (no predict-before-fit check, no NaN/Inf check at predict time, no empty/`{0,1}` check in `metrics.py`).
   - No per-epoch training loss history stored.
