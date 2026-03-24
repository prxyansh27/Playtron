import pandas as pd
import numpy as np
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

data = pd.read_excel("data/High_Accuracy_Sport_Injury_Dataset.xlsx")
print(f"Dataset loaded: {data.shape[0]} rows")

data["Training_Load"] = data["Training_Frequency"] * data["Training_Duration"] * data["Training_Intensity"]
data["Recovery_Ratio"] = data["Recovery_Time"] / (data["Training_Duration"] + 1)
data["Sleep_Stress_Ratio"] = data["Sleep_Hours"] / (data["Stress_Level"] + 1)
data["Risk_Index"] = data["Stress_Level"] * data["Training_Intensity"] / (data["Sleep_Hours"] + 1)

def assign_injury_type(row):
    if row["Injury_Risk"] == 0:
        return "No Injury"

    lower_body = (row["Muscle_Asymmetry"] / 14.5) + (row["BMI"] / 34) + (row["Training_Load"] / 7200)
    upper_body = (row["Flexibility_Score"] / 95) + (row["Muscle_Asymmetry"] / 14.5)
    spine_core = (row["Stress_Level"] / 10) + ((9.5 - row["Sleep_Hours"]) / 9.5) + (row["Recovery_Time"] / 119)

    scores = {
        "Lower Body Injury": lower_body + np.random.uniform(0, 0.2),
        "Upper Body Injury": upper_body + np.random.uniform(0, 0.2),
        "Spine & Core Injury": spine_core + np.random.uniform(0, 0.2),
    }
    return max(scores, key=scores.get)

np.random.seed(42)
data["Injury_Type"] = data.apply(assign_injury_type, axis=1)

print("\nInjury Type Distribution:")
for k, v in sorted(data["Injury_Type"].value_counts().items()):
    print(f"  {k}: {v}")

FEATURE_COLS = [
    "Age", "Gender", "Height_cm", "Weight_kg", "BMI",
    "Training_Frequency", "Training_Duration", "Warmup_Time",
    "Sleep_Hours", "Flexibility_Score", "Muscle_Asymmetry",
    "Recovery_Time", "Injury_History", "Stress_Level", "Training_Intensity",
    "Training_Load", "Recovery_Ratio", "Sleep_Stress_Ratio", "Risk_Index"
]

X = data[FEATURE_COLS]
y = data["Injury_Type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

smote = SMOTE(random_state=42, k_neighbors=2)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print(f"\nAfter SMOTE — Train: {len(X_train_bal)} | Test: {len(X_test)}")

clf = RandomForestClassifier(
    n_estimators=300, max_depth=20,
    class_weight="balanced", random_state=42
)
clf.fit(X_train_bal, y_train_bal)
y_pred = clf.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

labels = {str(i): label for i, label in enumerate(clf.classes_)}
print("\nClass labels:", labels)

with open("injury_type_model.pkl", "wb") as f:
    pickle.dump(clf, f)

with open("injury_type_labels.json", "w") as f:
    json.dump(labels, f)

with open("injury_type_classes.json", "w") as f:
    json.dump(list(clf.classes_), f)

print("\nDone! injury_type_model.pkl saved!")