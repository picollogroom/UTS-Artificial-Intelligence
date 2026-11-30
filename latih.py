"""Train, compare, evaluate once on holdout, and save the selected model pipeline."""
from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from fitur import prepare_features, load_titanic_data, FEATURE_COLUMNS



def main():
    data = load_titanic_data()
    print("Dataset source:", data.attrs.get("dataset_source", "unknown"))
    # Dataset audit
    print("Shape:", data.shape)
    print("Missing values:\n", data.isna().sum())
    print("Duplicates:", data.duplicated().sum())
    print("Target distribution:\n", data["survived"].value_counts())

    X = prepare_features(data)
    y = data["survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    categorical = FEATURE_COLUMNS
    preprocessing = ColumnTransformer([
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                           ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", min_samples_leaf=2)
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    fitted = {}
    for name, classifier in candidates.items():
        pipeline = Pipeline([("preprocess", preprocessing), ("model", classifier)])
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
        results[name] = {"cv_macro_f1_mean": float(scores.mean()), "cv_macro_f1_std": float(scores.std())}
        fitted[name] = pipeline
        print(f"{name} CV Macro-F1: {scores.mean():.4f} (+/- {scores.std():.4f})")
    selected = max(results, key=lambda name: results[name]["cv_macro_f1_mean"])
    best = fitted[selected]
    best.fit(X_train, y_train)
    # Test set is evaluated once after CV-based selection.
    pred = best.predict(X_test)
    metrics = {
        "selected_model": selected,
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "test_f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "cv_results": results,
        "classification_report": classification_report(y_test, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=["No", "Yes"]).tolist(),
        "confusion_matrix_labels": ["No", "Yes"]
    }
    project_dir = Path(__file__).resolve().parent
    models_dir = project_dir / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump({"pipeline": best, "feature_columns": FEATURE_COLUMNS, "target_labels": ["No", "Yes"], "metrics": metrics}, models_dir / "titanic_survival.joblib")
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nTest metrics (single evaluation):")
    for key in ["test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"]:
        print(f"{key}: {metrics[key]:.4f}")
    print(metrics["classification_report"])
    print(f"Model saved: {models_dir / 'titanic_survival.joblib'}")

if __name__ == "__main__":
    main()
