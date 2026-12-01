"""Re-run the notebook's final test from data/skin_lesion_features.csv.

Uses the same 80/20 split (stratified, random_state=42) and the tuned
hyperparameters the notebook's grid searches picked. No images are needed.
It also counts how many test images show a lesion that is also in the
training set (HAM10000 has several photos of some lesions).

    python extra_checks/reproduce_test_results.py

With scikit-learn 1.6.1 all three models match the notebook exactly. Newer
versions build slightly different Random Forest and Gradient Boosting models
from the same seed (the SVM still matches).

Writes extra_checks/results/reproduced_test_results.json.
"""
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

df = pd.read_csv(DATA / "skin_lesion_features.csv")
meta = pd.read_csv(DATA / "HAM10000_metadata.csv").set_index("image_id")

X = df.drop(columns=["img_id", "target_label"])
y = df["target_label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Hyperparameters found by the notebook's GridSearchCV runs
models = {
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(probability=True, class_weight="balanced",
                           random_state=42, C=100, gamma=0.01))]),
    "Random Forest": Pipeline([
        ("classifier", RandomForestClassifier(class_weight="balanced", random_state=42,
                                              n_estimators=50, max_depth=10,
                                              min_samples_split=2))]),
    "Gradient Boosting": Pipeline([
        ("classifier", GradientBoostingClassifier(random_state=42, learning_rate=0.2,
                                                  max_depth=5, n_estimators=150))]),
}

results = {}
for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    results[name] = {
        "accuracy": accuracy_score(y_test, pred),
        "malignant_precision": precision_score(y_test, pred),
        "malignant_recall": recall_score(y_test, pred),
        "malignant_f1": f1_score(y_test, pred),
        "auc": roc_auc_score(y_test, prob),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "seconds": round(time.time() - start, 1),
    }
    r = results[name]
    print(f"{name:18s} AUC {r['auc']:.4f}  recall {r['malignant_recall']:.3f}  "
          f"precision {r['malignant_precision']:.3f}  F1 {r['malignant_f1']:.3f}  "
          f"accuracy {r['accuracy']:.3f}")

# Lesion overlap between the two sets
lesion = df["img_id"].map(meta["lesion_id"])
train_lesions = set(lesion.loc[X_train.index])
shared = lesion.loc[X_test.index].isin(train_lesions)
results["lesion_overlap"] = {
    "test_images": int(len(shared)),
    "test_images_whose_lesion_is_also_in_train": int(shared.sum()),
    "share": float(shared.mean()),
    "unique_lesions_in_features": int(lesion.nunique()),
}
print(f"\n{int(shared.sum())} of {len(shared)} test images ({shared.mean():.1%}) "
      "show a lesion that also has a photo in the training set.")

out = HERE / "results" / "reproduced_test_results.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(results, indent=2))
print(f"Saved {out.relative_to(HERE.parent)}")
