import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from supervised_learning.data import (
    StandardScalerNumPy,
    load_dataset,
    stratified_folds,
    stratified_holdout_split,
    stratified_split,
)
from supervised_learning.metrics import classification_metrics
from supervised_learning.models import NumPyKNN, NumPyLinearClassifier


def test_standard_scaler_uses_supplied_statistics():
    X = np.array([[1.0, 2.0, 5.0], [3.0, 6.0, 5.0]])
    scaler = StandardScalerNumPy().fit(X)
    transformed = scaler.transform(X)
    assert np.allclose(transformed.mean(axis=0), 0.0)
    assert scaler.scale[2] == 1.0


def test_scaler_is_fit_only_on_training_rows():
    X_train = np.array([[0.0], [2.0]])
    X_validation = np.array([[100.0]])
    scaler = StandardScalerNumPy().fit(X_train)
    assert np.array_equal(scaler.mean, [1.0])
    assert np.array_equal(scaler.transform(X_validation), [[99.0]])


def test_scaler_rejects_invalid_inputs_and_feature_mismatch():
    scaler = StandardScalerNumPy()
    with pytest.raises(RuntimeError, match="fitted"):
        scaler.transform([[1.0]])
    with pytest.raises(ValueError, match="NaN or infinite"):
        scaler.fit([[1.0], [np.nan]])

    scaler.fit([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="features"):
        scaler.transform([[1.0]])
    with pytest.raises(ValueError, match="two-dimensional"):
        scaler.fit([1.0, 2.0])
    with pytest.raises(ValueError, match="finite scaling statistics"):
        scaler.fit([[1e308], [-1e308]])


def test_stratified_split_preserves_classes_and_partitions():
    X = np.arange(100, dtype=float).reshape(50, 2)
    y = np.array([0, 1] * 25)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(X, y, seed=7)
    assert [len(part) for part in (y_train, y_val, y_test)] == [30, 10, 10]
    assert all(np.unique(part).tolist() == [0, 1] for part in (y_train, y_val, y_test))
    assert len(np.unique(np.concatenate((X_train, X_val, X_test))[:, 0])) == len(X)


def test_stratified_split_can_return_original_row_indices():
    X = np.arange(100, dtype=float).reshape(50, 2)
    y = np.array([0, 1] * 25)
    *_, train_indices, val_indices, test_indices = stratified_split(
        X, y, seed=7, return_indices=True
    )
    partitions = [set(train_indices), set(val_indices), set(test_indices)]
    assert not partitions[0] & partitions[1]
    assert not partitions[0] & partitions[2]
    assert not partitions[1] & partitions[2]
    assert set.union(*partitions) == set(range(len(X)))


@pytest.mark.parametrize(
    ("train_size", "val_size"),
    [(0.0, 0.2), (0.6, 0.4), (float("nan"), 0.2), (0.6, -0.1)],
)
def test_stratified_split_rejects_invalid_proportions(train_size, val_size):
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = np.array([0, 1] * 10)
    with pytest.raises(ValueError, match="train_size and val_size"):
        stratified_split(X, y, train_size=train_size, val_size=val_size)


def test_stratified_split_rejects_bad_labels_and_small_classes():
    X = np.arange(20, dtype=float).reshape(10, 2)
    with pytest.raises(ValueError, match="same number of rows"):
        stratified_split(X, [0, 1])
    with pytest.raises(ValueError, match="only binary labels"):
        stratified_split(X, [0, 1] * 4 + [2, 2])
    with pytest.raises(ValueError, match="at least three"):
        stratified_split(X, [0] * 8 + [1] * 2)
    with pytest.raises(ValueError, match="seed"):
        stratified_split(X, [0, 1] * 5, seed=-1)
    X[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        stratified_split(X, [0, 1] * 5)


def test_dataset_encodes_malignant_as_positive_class():
    data = load_dataset()
    original = load_breast_cancer()
    malignant_index = np.flatnonzero(original.target_names == "malignant")[0]
    assert data.target_names.tolist() == ["benign", "malignant"]
    assert data.source_target_values == {"malignant": 0, "benign": 1}
    assert np.array_equal(data.target, (original.target == malignant_index).astype(np.int8))


def test_stratified_holdout_and_five_fold_partitions():
    data = load_dataset()
    X_development, X_test, y_development, y_test, _, test_indices = (
        stratified_holdout_split(
            data.data,
            data.target,
            seed=42,
            test_size=0.20,
            return_indices=True,
        )
    )

    assert X_development.shape == (455, 30)
    assert X_test.shape == (114, 30)
    assert len(y_development) == 455
    assert len(y_test) == 114
    assert np.unique(y_development).tolist() == [0, 1]
    assert np.unique(y_test).tolist() == [0, 1]
    assert len(np.unique(test_indices)) == len(test_indices)

    folds = stratified_folds(
        X_development,
        y_development,
        seed=42,
        n_splits=5,
    )
    assert len(folds) == 5

    validation_positions = np.concatenate([
        validation_indices for _, validation_indices in folds
    ])
    assert len(validation_positions) == len(X_development)
    assert len(np.unique(validation_positions)) == len(X_development)


def test_knn_tie_uses_nearest_neighbor_as_rule():
    X = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    y = np.array([0, 1, 0])
    model = NumPyKNN(k=2, metric="euclidean").fit(X, y)
    assert model.predict(np.array([[1.0, 0.0]]))[0] == 0


def test_linear_classifier_handles_separable_data():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    model = NumPyLinearClassifier(
        activation="sigmoid", learning_rate=0.1, epochs=1000, seed=1
    ).fit(X, y)
    assert np.mean(model.predict(X) == y) >= 0.75


def test_metrics_are_reported():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 0, 1])
    metrics = classification_metrics(y, pred)
    assert metrics["tp"] == 1
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["macro_precision"] == pytest.approx(0.5)
    assert metrics["macro_recall"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx(0.5)


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="same number"):
        classification_metrics(np.array([0, 1]), np.array([0]))


@pytest.mark.parametrize(
    ("activation", "threshold"),
    [
        ("step", 0),
        ("linear", 0),
        ("sigmoid", 0.5),
        ("tanh", 0),
        ("relu", 0.5),
        ("leaky_relu", 0),
        ("softsign", 0),
    ],
)
def test_all_activation_outputs_have_binary_predictions(activation, threshold):
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    model = NumPyLinearClassifier(
        activation=activation,
        learning_rate=0.05,
        epochs=300,
        seed=1,
    ).fit(X, y)
    predictions = model.predict(X)
    assert predictions.shape == y.shape
    assert np.isin(predictions, (0, 1)).all()
