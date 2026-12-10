from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent

def train():
    df = pd.read_csv(ROOT / "Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df["AvgChargePerMonth"] = df["TotalCharges"] / (df["tenure"] + 1)
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    numeric = ["tenure", "MonthlyCharges", "TotalCharges", "AvgChargePerMonth"]
    categorical = [c for c in X.columns if c not in numeric]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical)
        ])),
        ("smote", SMOTE(random_state=42)),
        ("classifier", XGBClassifier(random_state=42, eval_metric="logloss",
            learning_rate=0.01, max_depth=5, n_estimators=300, subsample=1.0, n_jobs=2))
    ])
    model.fit(X_train, y_train)
    path = ROOT / "churn_model_pipeline.pkl"
    temp = ROOT / "churn_model_pipeline.tmp"
    joblib.dump(model, temp, compress=3)
    loaded = joblib.load(temp)
    pred = loaded.predict(X_test)
    proba = loaded.predict_proba(X_test)[:, 1]
    import numpy as np
    np.testing.assert_allclose(proba, model.predict_proba(X_test)[:, 1])
    metrics = dict(accuracy=accuracy_score(y_test,pred), precision=precision_score(y_test,pred),
                   recall=recall_score(y_test,pred), f1=f1_score(y_test,pred), roc_auc=roc_auc_score(y_test,proba),
                   test_rows=len(y_test))
    temp.replace(path)
    (ROOT / "retrained_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("Saved and verified:", path)

if __name__ == "__main__":
    train()
