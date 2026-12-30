# Supervised Learning From Scratch

This project implements and compares NumPy-based K-Nearest Neighbors and a single-unit linear classifier on the scikit-learn Breast Cancer Wisconsin binary dataset. The implementation is split into data/preprocessing, models, metrics, and experiment modules. A small browser dashboard visualizes model-selection and held-out results.

The linear-classifier experiment compares all seven implemented activations: step, linear, sigmoid, tanh, ReLU, leaky ReLU, and softsign.

## Requirements

- Python 3.10+
- NumPy
- scikit-learn (dataset loading and train/validation/test split utility)
- pytest (tests only)

Install runtime dependencies with `python -m pip install -r requirements.txt`.

## Run

```powershell
python supervised_learning.py --seed 42 --output-dir results
python -m pytest -q
```

## Dashboard

First run the experiment above to create `results/experiment.json`. Then serve the project root:

```powershell
python -m http.server 8000
```

Open <http://localhost:8000/frontend/> in a browser. The dashboard shows validation results, selected settings, held-out metrics, and confusion matrices. Use the metric dropdown to change the comparison chart, hover over chart bars for exact scores, and use the left/right arrow keys when the chart is focused. Cards and table rows have hover states; entrance and chart animations respect the system reduced-motion preference. Visit <http://localhost:8000/frontend/preprocessing.html> for an interactive visual walkthrough of loading, label encoding, splitting, and scaling, or <http://localhost:8000/frontend/analysis.html> for error analysis, tuning charts, linear weights, and an explicitly illustrative two-feature boundary comparison. Keep the HTTP server running while viewing the dashboard.

## Dataset and split

The 569 examples are split into 80% development data and 20% held-out test data using a fixed seed of 42 and stratification. The development portion is evaluated with stratified five-fold cross-validation: each configuration is trained on four folds and validated on the remaining fold, and results are averaged across folds. Labels are encoded explicitly as `0 = benign`, `1 = malignant`, making malignant the positive class for precision, recall, F1, and the confusion matrices. Inside every fold, the scaler is fitted on that fold's training rows only and reused unchanged for that fold's validation rows. After model selection, the scaler is fitted on all development rows and the held-out test set is evaluated once. Invalid, non-finite, or shape-mismatched data is rejected rather than silently imputed.

## Files

- `supervised_learning.py`: backwards-compatible command-line entry point
- `supervised_learning/data.py`: dataset loading, split, and scaling
- `supervised_learning/models.py`: NumPy KNN and linear classifier
- `supervised_learning/metrics.py`: confusion matrix and classification metrics
- `supervised_learning/experiment.py`: experiment selection and result exports
- `frontend/`: static dashboard
- `tests/test_supervised_learning.py`: focused implementation tests
- `results/`: reproducible validation, held-out test records, and dashboard JSON
- `REPORT.md`: experiment report and 20-minute presentation outline
- `Supervised_Learning_From_Scratch.pptx`: 20-minute presentation deck

## GitHub submission status

The project is initialized and committed locally. External publishing was intentionally not performed. Before submission:

1. Create the private repository under the required owner: `yohannes4321`.
2. Add the trainer or maintainer as a repository collaborator.
3. Confirm private visibility and access.
4. Add the remote and push the `main` branch.
