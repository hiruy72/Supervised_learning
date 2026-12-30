import argparse
import csv
import json
from pathlib import Path

import numpy as np

from supervised_learning.data import (
    StandardScalerNumPy,
    load_dataset,
    stratified_folds,
    stratified_holdout_split,
)
from supervised_learning.metrics import classification_metrics
from supervised_learning.models import NumPyKNN, NumPyLinearClassifier


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(seed=42, output_dir="results"):
    data = load_dataset()
    (
        X_development,
        X_test,
        y_development,
        y_test,
        development_indices,
        test_indices,
    ) = stratified_holdout_split(
        data.data,
        data.target,
        seed=seed,
        test_size=0.20,
        return_indices=True,
    )
    X_development_raw = X_development.copy()
    X_test_raw = X_test.copy()
    folds = stratified_folds(
        X_development,
        y_development,
        seed=seed,
        n_splits=5,
    )

    knn_fold_metrics = {}
    for metric in ("euclidean", "manhattan"):
        for k in (1, 3, 5, 7, 9, 11, 15, 21):
            knn_fold_metrics[(metric, k)] = []

    for train_indices, validation_indices in folds:
        fold_scaler = StandardScalerNumPy().fit(
            X_development[train_indices]
        )
        X_fold_train = fold_scaler.transform(X_development[train_indices])
        X_fold_validation = fold_scaler.transform(
            X_development[validation_indices]
        )
        y_fold_train = y_development[train_indices]
        y_fold_validation = y_development[validation_indices]

        for (metric, k) in knn_fold_metrics:
            model = NumPyKNN(k=k, metric=metric).fit(
                X_fold_train,
                y_fold_train,
            )
            fold_metrics = classification_metrics(
                y_fold_validation,
                model.predict(X_fold_validation),
            )
            knn_fold_metrics[(metric, k)].append(fold_metrics)

    knn_rows = []
    for (metric, k), fold_results in knn_fold_metrics.items():
        knn_rows.append({
            "metric": metric,
            "k": k,
            "accuracy": round(
                float(np.mean([item["accuracy"] for item in fold_results])), 6
            ),
            "accuracy_std": round(
                float(np.std([item["accuracy"] for item in fold_results])), 6
            ),
            "precision": round(
                float(np.mean([item["precision"] for item in fold_results])), 6
            ),
            "precision_std": round(
                float(np.std([item["precision"] for item in fold_results])), 6
            ),
            "recall": round(
                float(np.mean([item["recall"] for item in fold_results])), 6
            ),
            "recall_std": round(
                float(np.std([item["recall"] for item in fold_results])), 6
            ),
            "f1": round(
                float(np.mean([item["f1"] for item in fold_results])), 6
            ),
            "f1_std": round(
                float(np.std([item["f1"] for item in fold_results])), 6
            ),
        })
    best_knn_row = max(knn_rows, key=lambda row: (row["f1"], row["accuracy"]))

    linear_fold_metrics = {}
    for activation in (
        "step",
        "linear",
        "sigmoid",
        "tanh",
        "relu",
        "leaky_relu",
        "softsign",
    ):
        for learning_rate in (0.01, 0.05, 0.10):
            for epochs in (100, 500, 1000):
                linear_fold_metrics[(activation, learning_rate, epochs)] = []

    for train_indices, validation_indices in folds:
        fold_scaler = StandardScalerNumPy().fit(
            X_development[train_indices]
        )
        X_fold_train = fold_scaler.transform(X_development[train_indices])
        X_fold_validation = fold_scaler.transform(
            X_development[validation_indices]
        )
        y_fold_train = y_development[train_indices]
        y_fold_validation = y_development[validation_indices]

        for (
            activation,
            learning_rate,
            epochs,
        ) in linear_fold_metrics:
            model = NumPyLinearClassifier(
                activation=activation,
                learning_rate=learning_rate,
                epochs=epochs,
                seed=seed,
            ).fit(X_fold_train, y_fold_train)
            fold_metrics = classification_metrics(
                y_fold_validation,
                model.predict(X_fold_validation),
            )
            linear_fold_metrics[
                (activation, learning_rate, epochs)
            ].append(fold_metrics)

    linear_rows = []
    for (
        activation,
        learning_rate,
        epochs,
    ), fold_results in linear_fold_metrics.items():
        linear_rows.append({
            "activation": activation,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "accuracy": round(
                float(np.mean([item["accuracy"] for item in fold_results])), 6
            ),
            "accuracy_std": round(
                float(np.std([item["accuracy"] for item in fold_results])), 6
            ),
            "precision": round(
                float(np.mean([item["precision"] for item in fold_results])), 6
            ),
            "precision_std": round(
                float(np.std([item["precision"] for item in fold_results])), 6
            ),
            "recall": round(
                float(np.mean([item["recall"] for item in fold_results])), 6
            ),
            "recall_std": round(
                float(np.std([item["recall"] for item in fold_results])), 6
            ),
            "f1": round(
                float(np.mean([item["f1"] for item in fold_results])), 6
            ),
            "f1_std": round(
                float(np.std([item["f1"] for item in fold_results])), 6
            ),
        })
    best_linear_row = max(linear_rows, key=lambda row: (row["f1"], row["accuracy"]))

    scaler = StandardScalerNumPy().fit(X_development)
    X_train = scaler.transform(X_development)
    X_test = scaler.transform(X_test)
    y_train = y_development

    best_knn = NumPyKNN(k=best_knn_row["k"], metric=best_knn_row["metric"]).fit(
        X_train, y_train
    )
    best_linear = NumPyLinearClassifier(
        activation=best_linear_row["activation"],
        learning_rate=best_linear_row["learning_rate"],
        epochs=best_linear_row["epochs"],
        seed=seed,
    ).fit(X_train, y_train)

    knn_test_predictions = best_knn.predict(X_test)
    linear_test_predictions = best_linear.predict(X_test)
    knn_test = classification_metrics(y_test, knn_test_predictions)
    linear_test = classification_metrics(y_test, linear_test_predictions)
    class_mapping = [
        {
            "class_name": class_name,
            "source_label": source_label,
            "encoded_label": int(class_name == "malignant"),
            "count": int(np.count_nonzero(data.target == int(class_name == "malignant"))),
        }
        for class_name, source_label in data.source_target_values.items()
    ]
    split = {
        "seed": seed,
        "dataset": "Breast Cancer Wisconsin",
        "samples": len(data.target),
        "features": data.data.shape[1],
        "cross_validation_folds": len(folds),
        "positive_class": str(data.target_names[1]),
        "negative_class": str(data.target_names[0]),
        "train_size": len(y_development),
        "validation_size": len(folds),
        "test_size": len(y_test),
        "train_positive_count": int(y_development.sum()),
        "validation_positive_count": int(np.mean([
            int(y_development[val_indices].sum()) for _, val_indices in folds
        ])),
        "test_positive_count": int(y_test.sum()),
    }
    split_counts = [
        {
            "name": name,
            "samples": len(labels),
            "benign": int(np.count_nonzero(labels == 0)),
            "malignant": int(np.count_nonzero(labels == 1)),
        }
        for name, labels in (
            ("Development", y_development),
            ("Test", y_test),
        )
    ]
    scaling_examples = [
        {
            "feature": str(data.feature_names[index]),
            "raw_value": float(X_development_raw[0, index]),
            "training_mean": float(scaler.mean[index]),
            "training_std": float(scaler.scale[index]),
            "standardized_value": float(X_train[0, index]),
        }
        for index in range(data.data.shape[1])
    ]
    preprocessing = {
        "rows": int(data.data.shape[0]),
        "features": int(data.data.shape[1]),
        "feature_matrix_shape": [int(data.data.shape[0]), int(data.data.shape[1])],
        "cross_validation_folds": len(folds),
        "class_mapping": class_mapping,
        "class_counts": {
            "benign": int(np.count_nonzero(data.target == 0)),
            "malignant": int(np.count_nonzero(data.target == 1)),
        },
        "split_counts": split_counts,
        "scaling": {
            "fit_on": "training",
            "standard_deviation": "population (ddof=0)",
            "constant_feature_scale": 1.0,
            "features": scaling_examples,
        },
    }
    feature_names = [str(name) for name in data.feature_names]
    view_feature_names = ("mean radius", "mean texture")
    view_feature_indices = [feature_names.index(name) for name in view_feature_names]
    X_train_view = X_train[:, view_feature_indices]
    X_test_view = X_test[:, view_feature_indices]
    knn_view = NumPyKNN(
        k=best_knn_row["k"], metric=best_knn_row["metric"]
    ).fit(X_train_view, y_train)
    linear_view = NumPyLinearClassifier(
        activation=best_linear_row["activation"],
        learning_rate=best_linear_row["learning_rate"],
        epochs=best_linear_row["epochs"],
        seed=seed,
    ).fit(X_train_view, y_train)

    view_points = np.concatenate((X_train_view, X_test_view), axis=0)
    view_min = view_points.min(axis=0)
    view_max = view_points.max(axis=0)
    view_padding = np.maximum((view_max - view_min) * 0.08, 0.1)
    x_axis = np.linspace(view_min[0] - view_padding[0], view_max[0] + view_padding[0], 48)
    y_axis = np.linspace(view_min[1] - view_padding[1], view_max[1] + view_padding[1], 48)
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    knn_boundary = knn_view.predict(grid).reshape(grid_x.shape).astype(int).tolist()
    linear_boundary = linear_view.predict(grid).reshape(grid_x.shape).astype(int).tolist()
    knn_view_test_predictions = knn_view.predict(X_test_view)
    linear_view_test_predictions = linear_view.predict(X_test_view)

    misclassified = []
    for position, actual in enumerate(y_test):
        for model_name, predictions in (
            ("KNN", knn_test_predictions),
            ("Linear", linear_test_predictions),
        ):
            predicted = int(predictions[position])
            actual = int(actual)
            if predicted != actual:
                misclassified.append({
                    "model": model_name,
                    "sample_id": int(test_indices[position]) + 1,
                    "error_type": "False negative" if actual == 1 else "False positive",
                    "actual": str(data.target_names[actual]),
                    "predicted": str(data.target_names[predicted]),
                    "mean_radius": float(X_test_raw[position, view_feature_indices[0]]),
                    "mean_texture": float(X_test_raw[position, view_feature_indices[1]]),
                })

    boundary_test_points = [
        {
            "sample_id": int(test_indices[position]) + 1,
            "x": float(X_test_view[position, 0]),
            "y": float(X_test_view[position, 1]),
            "actual": int(y_test[position]),
            "knn_predicted": int(knn_view_test_predictions[position]),
            "linear_predicted": int(linear_view_test_predictions[position]),
        }
        for position in range(len(y_test))
    ]
    linear_weights = [
        {"feature": feature_names[index], "weight": float(best_linear.w[index])}
        for index in np.argsort(np.abs(best_linear.w))[::-1]
    ]
    analysis = {
        "misclassified": misclassified,
        "linear_weights": linear_weights,
        "decision_boundary": {
            "features": list(view_feature_names),
            "x": x_axis.tolist(),
            "y": y_axis.tolist(),
            "knn_grid": knn_boundary,
            "linear_grid": linear_boundary,
            "test_points": boundary_test_points,
            "visualization_only": True,
            "description": (
                "These boundaries show two-feature models retrained on the training "
                "partition. They illustrate model geometry and are not the 30-feature "
                "models' decision boundaries or reported test results."
            ),
        },
    }
    test_results = [
        {"model": "KNN", "settings": best_knn_row, **knn_test},
        {"model": "Linear", "settings": best_linear_row, **linear_test},
    ]

    output = Path(output_dir)
    write_csv(output / "knn_validation.csv",
              [
                  "metric", "k",
                  "accuracy", "accuracy_std",
                  "precision", "precision_std",
                  "recall", "recall_std",
                  "f1", "f1_std",
              ], knn_rows)
    write_csv(output / "linear_validation.csv",
              [
                  "activation", "learning_rate", "epochs",
                  "accuracy", "accuracy_std",
                  "precision", "precision_std",
                  "recall", "recall_std",
                  "f1", "f1_std",
              ],
              linear_rows)
    write_csv(output / "dataset_split.csv", list(split.keys()), [split])
    test_rows = [
        {"model": item["model"], "settings": str(item["settings"]),
         **{metric: round(item[metric], 6) for metric in (
             "accuracy", "precision", "recall", "f1",
             "benign_precision", "benign_recall", "benign_f1",
             "macro_precision", "macro_recall", "macro_f1",
         )},
         **{key: item[key] for key in ("tn", "fp", "fn", "tp")}}
        for item in test_results
    ]
    write_csv(output / "test_metrics.csv",
              [
                  "model", "settings", "accuracy", "precision", "recall", "f1",
                  "benign_precision", "benign_recall", "benign_f1",
                  "macro_precision", "macro_recall", "macro_f1",
                  "tn", "fp", "fn", "tp",
              ],
              test_rows)

    experiment = {
        "dataset": split,
        "knn_validation": knn_rows,
        "linear_validation": linear_rows,
        "selected": {"knn": best_knn_row, "linear": best_linear_row},
        "test": test_results,
        "preprocessing": preprocessing,
        "analysis": analysis,
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "experiment.json").open("w", encoding="utf-8") as handle:
        json.dump(experiment, handle, indent=2)

    return experiment


def main():
    parser = argparse.ArgumentParser(description="Run NumPy classifier experiments.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    experiment = run_experiment(seed=args.seed, output_dir=args.output_dir)
    print("Best KNN:", experiment["selected"]["knn"])
    print("Best linear:", experiment["selected"]["linear"])
    for result in experiment["test"]:
        print(f"Held-out {result['model']}: {result}")


if __name__ == "__main__":
    main()
