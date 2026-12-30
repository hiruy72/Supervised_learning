import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split


def _feature_matrix(X):
    try:
        raw = np.asarray(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a rectangular two-dimensional numeric array") from exc

    if raw.ndim != 2:
        raise ValueError("X must be a two-dimensional feature matrix")
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError("X must contain at least one row and one feature")
    if np.iscomplexobj(raw):
        raise ValueError("X must contain real-valued features")
    try:
        features = raw.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must contain numeric feature values") from exc
    if not np.isfinite(features).all():
        raise ValueError("X contains NaN or infinite feature values")
    return features


def _binary_labels(y, sample_count):
    try:
        labels = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a one-dimensional array of binary labels") from exc
    if labels.ndim != 1:
        raise ValueError("y must be a one-dimensional array of binary labels")
    if len(labels) != sample_count:
        raise ValueError(f"X and y must have the same number of rows ({sample_count})")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("y must contain only binary labels encoded as 0 and 1")
    if not np.any(labels == 0) or not np.any(labels == 1):
        raise ValueError("y must contain at least one example from each class")
    return labels.astype(np.int8, copy=False)


class StandardScalerNumPy:
    """Standardize features with population statistics learned from fit data."""

    def __init__(self):
        self.mean = None
        self.scale = None
        self.n_features_in = None

    def fit(self, X):
        features = _feature_matrix(X)
        with np.errstate(over="ignore", invalid="ignore"):
            mean = features.mean(axis=0)
            scale = features.std(axis=0, ddof=0)
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("X is too large to compute finite scaling statistics")

        self.mean = mean
        self.scale = np.where(scale == 0, 1.0, scale)
        self.n_features_in = features.shape[1]
        return self

    def transform(self, X):
        if self.mean is None or self.scale is None or self.n_features_in is None:
            raise RuntimeError("StandardScalerNumPy must be fitted before transform")
        features = _feature_matrix(X)
        if features.shape[1] != self.n_features_in:
            raise ValueError(
                f"X has {features.shape[1]} features; scaler was fitted with "
                f"{self.n_features_in}"
            )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            transformed = (features - self.mean) / self.scale
        if not np.isfinite(transformed).all():
            raise ValueError("Scaling produced NaN or infinite values")
        return transformed


def stratified_split(X, y, seed=42, train_size=0.60, val_size=0.20, return_indices=False):
    """Split binary data, optionally returning each row's original index."""
    features = _feature_matrix(X)
    labels = _binary_labels(y, len(features))
    source_indices = np.arange(len(features))

    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")

    try:
        train_size = float(train_size)
        val_size = float(val_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("train_size and val_size must be numeric proportions") from exc
    if not np.isfinite((train_size, val_size)).all():
        raise ValueError("train_size and val_size must be finite")
    if train_size <= 0 or val_size <= 0 or train_size + val_size >= 1:
        raise ValueError("train_size and val_size must be positive and sum to less than 1")

    class_counts = np.bincount(labels, minlength=2)
    if np.min(class_counts) < 3:
        raise ValueError("Each class needs at least three examples for a stratified 3-way split")

    train_count = int(np.floor(len(labels) * train_size))
    remainder_count = len(labels) - train_count
    validation_fraction = val_size / (1.0 - train_size)
    validation_count = int(np.floor(remainder_count * validation_fraction))
    test_count = remainder_count - validation_count
    if min(train_count, validation_count, test_count) < 2:
        raise ValueError("Each split must be large enough to contain both classes")

    try:
        (
            X_train,
            X_remainder,
            y_train,
            y_remainder,
            _train_indices,
            remainder_indices,
        ) = train_test_split(
            features,
            labels,
            source_indices,
            train_size=train_size,
            random_state=int(seed),
            stratify=labels,
        )
        (
            X_val,
            X_test,
            y_val,
            y_test,
            val_indices,
            test_indices,
        ) = train_test_split(
            X_remainder,
            y_remainder,
            remainder_indices,
            train_size=validation_fraction,
            random_state=int(seed),
            stratify=y_remainder,
        )
    except ValueError as exc:
        raise ValueError(
            "These class counts and split proportions cannot produce stratified "
            "train, validation, and test sets containing both classes"
        ) from exc

    for name, subset in (
        ("training", y_train),
        ("validation", y_val),
        ("test", y_test),
    ):
        if np.unique(subset).size != 2:
            raise ValueError(f"The {name} split does not contain both classes")

    if return_indices:
        return (
            X_train,
            X_val,
            X_test,
            y_train,
            y_val,
            y_test,
            _train_indices,
            val_indices,
            test_indices,
        )
    return X_train, X_val, X_test, y_train, y_val, y_test


def stratified_holdout_split(X, y, seed=42, test_size=0.20, return_indices=False):
    """Create a stratified development/test split for cross-validation."""
    features = _feature_matrix(X)
    labels = _binary_labels(y, len(features))
    source_indices = np.arange(len(features))

    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")

    try:
        test_size = float(test_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("test_size must be a numeric proportion") from exc
    if not np.isfinite(test_size) or test_size <= 0 or test_size >= 1:
        raise ValueError("test_size must be a finite proportion strictly between 0 and 1")

    try:
        (
            X_development,
            X_test,
            y_development,
            y_test,
            development_indices,
            test_indices,
        ) = train_test_split(
            features,
            labels,
            source_indices,
            test_size=test_size,
            random_state=int(seed),
            stratify=labels,
        )
    except ValueError as exc:
        raise ValueError(
            "These class counts and test_size cannot produce stratified "
            "development and test sets containing both classes"
        ) from exc

    if np.unique(y_development).size != 2 or np.unique(y_test).size != 2:
        raise ValueError("Both the development and test splits must contain both classes")

    if return_indices:
        return (
            X_development,
            X_test,
            y_development,
            y_test,
            development_indices,
            test_indices,
        )
    return X_development, X_test, y_development, y_test


def stratified_folds(X, y, seed=42, n_splits=5):
    """Return reproducible stratified K-fold row indices."""
    features = _feature_matrix(X)
    labels = _binary_labels(y, len(features))

    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    if isinstance(n_splits, (bool, np.bool_)) or not isinstance(n_splits, (int, np.integer)):
        raise ValueError("n_splits must be an integer")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    splitter = StratifiedKFold(
        n_splits=int(n_splits),
        shuffle=True,
        random_state=int(seed),
    )
    return list(splitter.split(features, labels))


def load_dataset():
    """Load the bundled dataset with malignant encoded as the positive class (1)."""
    dataset = load_breast_cancer()
    class_names = np.asarray(dataset.target_names)
    malignant_indices = np.flatnonzero(class_names == "malignant")
    benign_indices = np.flatnonzero(class_names == "benign")
    if len(malignant_indices) != 1 or len(benign_indices) != 1 or len(class_names) != 2:
        raise RuntimeError("Unexpected class schema in the Breast Cancer dataset")

    dataset.source_target_values = {
        str(class_name): int(source_value)
        for source_value, class_name in enumerate(class_names)
    }
    dataset.target = (dataset.target == malignant_indices[0]).astype(np.int8)
    dataset.target_names = np.asarray(["benign", "malignant"])
    return dataset
