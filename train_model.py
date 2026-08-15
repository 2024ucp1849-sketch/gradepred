import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


DATASET_PATH = Path(__file__).resolve().parent / "finalfinaldata.csv"
MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

NUMERIC_COLS = [
    "JEE Percentile",
    "Daily Non-Academic Screen Time (Hours)",
    "Daily Study Hours (Outside Classes)",
    "Daily Study Hours During Exam Period",
    "relative diff",
    "relative allignment",
    "relative ec",
    "predicted_sgpa",
]

CAT_COLS = [
    "Typical Seating Position in Class",
    "Class Participation and Interaction",
    "Typical Study Behavior of Peer Group",
    "attendance",
    "intrest",
    "teacher",
]

GRADE_CLASSES = [0, 4, 5, 6, 7, 8, 9, 10]
TARGET_COUNTS = {0: 10, 4: 40, 5: 75, 6: 110, 7: 150, 8: 110, 9: 75, 10: 40}
INT_INTEGER_COLUMNS = [
    "Daily Non-Academic Screen Time (Hours)",
    "Daily Study Hours (Outside Classes)",
    "Daily Study Hours During Exam Period",
    "relative ec",
]


def make_model_specs():
    return {
        "rf": RandomForestClassifier(
            n_estimators=600,
            max_depth=None,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "et": ExtraTreesClassifier(
            n_estimators=600,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "dt": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        ),
        "gb": GradientBoostingClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            min_samples_leaf=3,
            random_state=42,
        ),
    }


def compute_synthetic_samples(class_df, numeric_cols, cat_cols, target_count, target_class, rng):
    synthetic_rows = []
    if class_df.empty:
        return synthetic_rows

    numeric_values = class_df[numeric_cols].to_numpy(dtype=float)
    class_min = numeric_values.min(axis=0)
    class_max = numeric_values.max(axis=0)

    for _ in range(target_count):
        base_idx = rng.integers(0, len(class_df))
        base_row = class_df.iloc[base_idx]
        base_values = base_row[numeric_cols].to_numpy(dtype=float)

        if len(class_df) > 1:
            distances = np.linalg.norm(numeric_values - base_values, axis=1)
            nearest_index = np.argsort(distances)
            nearest_index = nearest_index[nearest_index != base_idx]
            if len(nearest_index) > 0:
                neighbor_idx = nearest_index[rng.integers(0, min(len(nearest_index), 5))]
                neighbor_values = class_df.iloc[neighbor_idx][numeric_cols].to_numpy(dtype=float)
                delta = rng.random() * (neighbor_values - base_values)
                synthetic_numeric = base_values + delta
            else:
                synthetic_numeric = base_values.copy()
        else:
            synthetic_numeric = base_values.copy()

        synthetic_numeric = np.clip(synthetic_numeric, class_min, class_max)
        synthetic_row = {}
        for col in numeric_cols:
            synthetic_row[col] = float(synthetic_numeric[numeric_cols.index(col)])
        for col in cat_cols:
            synthetic_row[col] = class_df[col].sample(1, random_state=rng.integers(0, 10_000)).iloc[0]
        synthetic_row["grade_encoded"] = int(target_class)
        synthetic_rows.append(synthetic_row)

    return synthetic_rows


def bell_curve_smote(df, numeric_cols, cat_cols, target_counts):
    balanced_parts = []
    rng = np.random.default_rng(42)
    for target_class, target_count in target_counts.items():
        class_df = df[df["grade_encoded"] == target_class].copy()
        class_count = len(class_df)
        if class_count < target_count:
            to_generate = target_count - class_count
            synthetic_rows = compute_synthetic_samples(class_df, numeric_cols, cat_cols, to_generate, target_class, rng)
            synthetic_df = pd.DataFrame(synthetic_rows)
            if not synthetic_df.empty:
                class_df = pd.concat([class_df, synthetic_df], ignore_index=True)
        elif class_count > target_count:
            class_df = class_df.sample(n=target_count, random_state=42)

        balanced_parts.append(class_df)

    balanced = pd.concat(balanced_parts, ignore_index=True)
    for col in INT_INTEGER_COLUMNS:
        balanced[col] = balanced[col].round().astype(int)
    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    return balanced


def compute_model_metrics(y_true, y_pred):
    exact = accuracy_score(y_true, y_pred)
    within1 = float(np.mean(np.abs(y_true - y_pred) <= 1))
    return exact, within1


def build_oof_predictions(df, model_specs, numeric_cols, cat_cols, target_col):
    X_numeric = df[numeric_cols].to_numpy(dtype=float)
    X_cat = df[cat_cols].to_numpy()
    y = df[target_col].to_numpy(dtype=int)
    grade_labels = sorted(np.unique(y).tolist())

    oof_proba = {name: np.zeros((len(df), len(grade_labels))) for name in model_specs}
    oof_preds = {name: np.zeros(len(df), dtype=int) for name in model_specs}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, base_model in model_specs.items():
        for train_idx, valid_idx in skf.split(X_numeric, y):
            train_num = X_numeric[train_idx]
            valid_num = X_numeric[valid_idx]
            train_cat = X_cat[train_idx]
            valid_cat = X_cat[valid_idx]
            y_train = y[train_idx]

            ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            X_train_ohe = ohe.fit_transform(train_cat)
            X_valid_ohe = ohe.transform(valid_cat)
            X_train = np.hstack([train_num, X_train_ohe])
            X_valid = np.hstack([valid_num, X_valid_ohe])

            imputer = SimpleImputer(strategy="median")
            X_train = imputer.fit_transform(X_train)
            X_valid = imputer.transform(X_valid)

            model = clone(base_model)
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_valid)
            mapped_proba = np.zeros((len(valid_idx), len(grade_labels)))
            class_order = {label: idx for idx, label in enumerate(model.classes_)}
            for slot, label in enumerate(grade_labels):
                if label in class_order:
                    mapped_proba[:, slot] = proba[:, class_order[label]]
            oof_proba[name][valid_idx] = mapped_proba
            oof_preds[name][valid_idx] = model.predict(X_valid)

    return y, oof_proba, oof_preds, grade_labels


def fit_and_store_models():
    df = pd.read_csv(DATASET_PATH)
    df["grade_encoded"] = df["grade_encoded"].astype(int)
    df["JEE Percentile"] = pd.to_numeric(df["JEE Percentile"], errors="coerce")
    df[NUMERIC_COLS] = df[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")

    balanced_df = bell_curve_smote(df, NUMERIC_COLS, CAT_COLS, TARGET_COUNTS)
    balanced_df = balanced_df.reset_index(drop=True)

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_numeric = balanced_df[NUMERIC_COLS].to_numpy(dtype=float)
    X_cat = balanced_df[CAT_COLS].to_numpy()
    X_cat_ohe = ohe.fit_transform(X_cat)
    X = np.hstack([X_numeric, X_cat_ohe])
    y = balanced_df["grade_encoded"].astype(int).to_numpy()

    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X)

    model_specs = make_model_specs()
    model_store = {}
    for name, model in model_specs.items():
        model.fit(X, y)
        model_store[name] = model

    y_cv, oof_proba, oof_preds, grade_labels = build_oof_predictions(
        balanced_df, model_specs, NUMERIC_COLS, CAT_COLS, "grade_encoded"
    )

    exact_accs = {}
    within1_accs = {}
    for name in model_specs:
        pred = oof_preds[name]
        exact, within1 = compute_model_metrics(y_cv, pred)
        exact_accs[name] = float(exact)
        within1_accs[name] = float(within1)

    ensemble_weights = {}
    total_accuracy = sum(exact_accs.values())
    for name, exact in exact_accs.items():
        ensemble_weights[name] = float(exact / total_accuracy) if total_accuracy else 0.0

    weighted_probs = np.zeros((len(y_cv), len(grade_labels)))
    for name, prob in oof_proba.items():
        weighted_probs += prob * ensemble_weights[name]
    ensemble_pred = np.argmax(weighted_probs, axis=1)
    ensemble_exact, ensemble_within1 = compute_model_metrics(y_cv, ensemble_pred)

    cm = confusion_matrix(y_cv, ensemble_pred, labels=grade_labels)
    per_class_accuracy = {}
    for idx, class_id in enumerate(grade_labels):
        total_actual = cm[idx].sum()
        per_class_accuracy[int(class_id)] = float(cm[idx, idx] / total_actual) if total_actual else 0.0

    stats = {
        "numeric_cols": NUMERIC_COLS,
        "cat_cols": CAT_COLS,
        "ohe_feature_names": list(ohe.get_feature_names_out(CAT_COLS)),
        "total_features": int(X.shape[1]),
        "grade_classes": GRADE_CLASSES,
        "ensemble_weights": {key: float(value) for key, value in ensemble_weights.items()},
        "predicted_sgpa_mean": float(df["predicted_sgpa"].mean()),
        "dataset_rows": int(len(df)),
        "cv_exact": float(ensemble_exact),
        "cv_within1": float(ensemble_within1),
        "per_class_accuracy": {int(key): float(value) for key, value in per_class_accuracy.items()},
        "model_exact_accs": {key: float(value) for key, value in exact_accs.items()},
    }

    for name, model in model_store.items():
        with (MODELS_DIR / f"{name}_model.pkl").open("wb") as handle:
            pickle.dump(model, handle)

    with (MODELS_DIR / "ohe.pkl").open("wb") as handle:
        pickle.dump(ohe, handle)
    with (MODELS_DIR / "imputer.pkl").open("wb") as handle:
        pickle.dump(imputer, handle)
    with (MODELS_DIR / "model_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)

    print("Training complete.")
    print(json.dumps({
        "dataset_rows": len(df),
        "balanced_rows": len(balanced_df),
        "ensemble_weights": stats["ensemble_weights"],
        "cv_exact": stats["cv_exact"],
    }, indent=2))


if __name__ == "__main__":
    fit_and_store_models()
