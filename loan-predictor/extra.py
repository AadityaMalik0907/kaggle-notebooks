# make_submission.py
# Builds a quick ML pipeline and outputs final_submission.csv matching sample format.

import argparse
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
import warnings

def load_data(train_path: str, test_path: str, sample_path: str):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_path)

    # Basic checks
    if "loan_status" not in train.columns:
        raise ValueError("Target column 'loan_status' not found in train.csv")
    if "id" not in train.columns or "id" not in test.columns or "id" not in sample.columns:
        raise ValueError("Column 'id' must exist in train, test, and sample_submission")

    return train, test, sample

def build_preprocessor(df: pd.DataFrame):
    # Identify feature columns automatically
    target_col = "loan_status"
    id_col = "id"
    feature_cols = [c for c in df.columns if c not in (target_col, id_col)]

    cat_cols = [c for c in feature_cols if df[c].dtype == "object"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # Preprocessors
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
        # No scaling needed for tree models; LR can handle post-OHE without scaling here
    ])

    # For scikit-learn >=1.2, preferred arg is sparse_output=False; for older, use sparse=False.
    # We'll set both defensively and silence warnings.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=False))
        ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop"
    )

    return preprocessor, feature_cols

def get_models(random_state: int = 42):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, n_jobs=None if hasattr(LogisticRegression(), "n_jobs") else None),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=random_state
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=None,
            max_iter=300,
            random_state=random_state
        )
    }
    return models

def cv_select_model(X, y, preprocessor, random_state=42):
    models = get_models(random_state)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    results = []
    for name, model in models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
        # Use ROC-AUC for probabilistic ranking quality
        scores = cross_val_score(pipe, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
        results.append((name, scores.mean(), scores.std()))
        print(f"[CV] {name}: ROC-AUC mean={scores.mean():.4f} ± {scores.std():.4f}")

    # Pick best by mean ROC-AUC
    results.sort(key=lambda t: t[1], reverse=True)
    best_name = results[0][0]
    print(f"[Select] Best model: {best_name} (ROC-AUC {results[0][1]:.4f})")
    return best_name, models[best_name]

def fit_full_and_predict(train, test, sample, best_model_name, best_model, preprocessor, feature_cols):
    X = train[feature_cols]
    y = train["loan_status"].astype(float)  # ensure numeric

    # Fit on all data
    pipe = Pipeline(steps=[("prep", preprocessor), ("model", best_model)])
    pipe.fit(X, y)

    # Predict probabilities for class 1
    X_test = test[feature_cols]
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(X_test)[:, 1]
    else:
        # For models without predict_proba (unlikely here), use decision_function scaled to [0,1]
        if hasattr(pipe, "decision_function"):
            df_scores = pipe.decision_function(X_test)
            # Min-max to [0,1] as a fallback
            mn, mx = df_scores.min(), df_scores.max()
            probs = (df_scores - mn) / (mx - mn + 1e-9)
        else:
            # Final fallback: use predictions as probabilities
            probs = pipe.predict(X_test).astype(float)

    # Build submission
    # Keep the order/ids from sample_submission if it matches test ids; otherwise, use test order.
    sub = sample.copy()
    # Align by id just in case
    pred_df = pd.DataFrame({"id": test["id"].values, "loan_status": probs})
    sub = sub.drop(columns=["loan_status"], errors="ignore").merge(pred_df, on="id", how="left")

    # Safety: if any ids didn't merge (NaN), fall back to test order
    if sub["loan_status"].isna().any():
        print("[Warn] Some IDs from sample did not match test. Falling back to test order.")
        sub = pred_df.copy()

    return sub

def main():
    parser = argparse.ArgumentParser(description="Train ML model and create final_submission.csv")
    parser.add_argument("--train", type=str, default="train.csv", help="Path to train.csv")
    parser.add_argument("--test", type=str, default="test.csv", help="Path to test.csv")
    parser.add_argument("--sample", type=str, default="sample_submission.csv", help="Path to sample_submission.csv")
    parser.add_argument("--out", type=str, default="final_submission.csv", help="Output submission path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print("[Step] Loading data…")
    train, test, sample = load_data(args.train, args.test, args.sample)

    print("[Step] Building preprocessor…")
    preprocessor, feature_cols = build_preprocessor(train)

    print("[Step] Model selection via CV…")
    best_name, best_model = cv_select_model(train[feature_cols], train["loan_status"], preprocessor, random_state=args.seed)

    print(f"[Step] Fitting '{best_name}' on full training data and predicting test…")
    submission = fit_full_and_predict(train, test, sample, best_name, best_model, preprocessor, feature_cols)

    # Clip to [0,1] just in case
    submission["loan_status"] = submission["loan_status"].clip(0.0, 1.0)

    print(f"[Step] Writing output to {args.out}")
    submission.to_csv(args.out, index=False)

    print("[Done] Saved:", args.out)

if __name__ == "__main__":
    # Silence some benign warnings to keep console clean
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
