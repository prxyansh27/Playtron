import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

data = pd.read_excel("data/High_Accuracy_Sport_Injury_Dataset.xlsx")

FEATURE_COLS = [
    "Age", "Gender", "Height_cm", "Weight_kg", "BMI",
    "Training_Frequency", "Training_Duration", "Warmup_Time",
    "Sleep_Hours", "Flexibility_Score", "Muscle_Asymmetry",
    "Recovery_Time", "Injury_History", "Stress_Level", "Training_Intensity"
]

X = data[FEATURE_COLS]
y = data["Injury_Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=200, max_depth=20,
    class_weight="balanced", random_state=42
)
clf.fit(X_train, y_train)

with open("injury_model.pkl", "wb") as f:
    pickle.dump(clf, f)

print("Done! Model saved with 15 features")