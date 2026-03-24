import pandas as pd
import numpy as np
import pickle
import json
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

# Load dataset
data = pd.read_excel("data/High_Accuracy_Sport_Injury_Dataset.xlsx")
print(f"Dataset loaded: {data.shape[0]} rows, {data.shape[1]} columns")

# Feature Engineering
data["Training_Load"] = data["Training_Frequency"] * data["Training_Duration"] * data["Training_Intensity"]
data["Recovery_Ratio"] = data["Recovery_Time"] / (data["Training_Duration"] + 1)
data["Sleep_Stress_Ratio"] = data["Sleep_Hours"] / (data["Stress_Level"] + 1)
data["BMI_Category"] = pd.cut(data["BMI"], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3]).astype(int)
data["Risk_Index"] = data["Stress_Level"] * data["Training_Intensity"] / (data["Sleep_Hours"] + 1)

print("Feature engineering done — added 5 new features")

FEATURE_COLS = [
    "Age", "Gender", "Height_cm", "Weight_kg", "BMI",
    "Training_Frequency", "Training_Duration", "Warmup_Time",
    "Sleep_Hours", "Flexibility_Score", "Muscle_Asymmetry",
    "Recovery_Time", "Injury_History", "Stress_Level", "Training_Intensity",
    "Training_Load", "Recovery_Ratio", "Sleep_Stress_Ratio",
    "BMI_Category", "Risk_Index"
]
TARGET_COL = "Injury_Risk"

X = data[FEATURE_COLS]
y = data[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

candidates = {
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=20, class_weight="balanced",
        min_samples_split=2, min_samples_leaf=1, random_state=42
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="logloss",
        random_state=42
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        class_weight="balanced", random_state=42
    ),
    "LogisticRegression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
}

results = {}
trained_models = {}

print("\nModel Comparison")
for name, clf in candidates.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    acc = round(accuracy_score(y_test, y_pred), 4)
    roc_auc = round(roc_auc_score(y_test, y_prob), 4)
    f1 = round(f1_score(y_test, y_pred), 4)
    cv = cross_val_score(clf, X_train, y_train, cv=5, scoring="roc_auc")
    results[name] = {
        "accuracy": acc,
        "roc_auc": roc_auc,
        "f1": f1,
        "cv_mean": round(cv.mean(), 4),
        "cv_std": round(cv.std(), 4)
    }
    trained_models[name] = clf
    print(f"{name:<22} Acc={acc}  ROC-AUC={roc_auc}  F1={f1}  CV={cv.mean():.4f}±{cv.std():.4f}")

with open("model_results.json", "w") as f:
    json.dump(results, f, indent=2)

best_name = max(results, key=lambda k: results[k]["roc_auc"])
best_model = trained_models[best_name]
print(f"\nBest model: {best_name} (ROC-AUC={results[best_name]['roc_auc']})")

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print(f"F1 Score  : {f1_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=["Low Risk", "High Risk"]))

print("Computing SHAP values...")
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)

if isinstance(shap_values, list):
    sv = shap_values[1]
else:
    sv = shap_values
if sv.ndim == 3:
    sv = sv[:, :, 1]

mean_abs_shap = pd.Series(np.abs(sv).mean(axis=0), index=FEATURE_COLS)
shap_importance = mean_abs_shap.sort_values(ascending=False).round(4).to_dict()

with open("shap_importance.json", "w") as f:
    json.dump(shap_importance, f, indent=2)

with open("injury_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("feature_cols.json", "w") as f:
    json.dump(FEATURE_COLS, f)

print(f"\nDone! Best model {best_name} saved as injury_model.pkl")
print(f"Features: {len(FEATURE_COLS)} (including {len(FEATURE_COLS)-15} engineered)")