"""Compare two ways of splitting the data, with the notebook's tuned models.

HAM10000 has 10,015 photos of 7,470 lesions, so some lesions have more than
one photo. The notebook splits by photo, which lets photos of the same lesion
land in both the training and test sets. This script runs 5-fold
cross-validation twice with the same models:

  1. split by photo   (StratifiedKFold, like the notebook)
  2. split by lesion  (StratifiedGroupKFold on lesion_id: every photo of a
                       lesion stays on one side)

The gap between the two shows how much the shared lesions raise the scores.
The hyperparameters are fixed to the values the notebook's grid searches
picked; they are not re-tuned in each fold.

    python extra_checks/split_check.py

The saved results were made with scikit-learn 1.6.1, the version that
reproduces the notebook. Other versions can form different lesion folds.

Writes extra_checks/results/split_check_results.json and
images/split_check.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

df = pd.read_csv(ROOT / "data" / "skin_lesion_features.csv")
meta = pd.read_csv(ROOT / "data" / "HAM10000_metadata.csv").set_index("image_id")
groups = df["img_id"].map(meta["lesion_id"]).to_numpy()
X = df.drop(columns=["img_id", "target_label"])
y = df["target_label"].to_numpy()


def make_models():
    return {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(probability=True, class_weight="balanced",
                               random_state=42, C=100, gamma=0.01))]),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", random_state=42,
            n_estimators=50, max_depth=10, min_samples_split=2),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42, learning_rate=0.2, max_depth=5, n_estimators=150),
    }


splits = {
    "by_photo": StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y),
    "by_lesion": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, groups),
}
metrics = ["auc", "malignant_recall", "malignant_precision", "malignant_f1", "accuracy"]
raw = {s: {m: {k: [] for k in metrics} for m in make_models()} for s in splits}
overlap = {s: [] for s in splits}

for split_name, folds in splits.items():
    for fold, (tr, te) in enumerate(folds):
        shared = np.isin(groups[te], groups[tr])
        overlap[split_name].append(float(shared.mean()))
        for name, model in make_models().items():
            model.fit(X.iloc[tr], y[tr])
            pred = model.predict(X.iloc[te])
            prob = model.predict_proba(X.iloc[te])[:, 1]
            r = raw[split_name][name]
            r["auc"].append(roc_auc_score(y[te], prob))
            r["malignant_recall"].append(recall_score(y[te], pred))
            r["malignant_precision"].append(precision_score(y[te], pred))
            r["malignant_f1"].append(f1_score(y[te], pred))
            r["accuracy"].append(accuracy_score(y[te], pred))
        print(f"{split_name} fold {fold}: {len(te)} test photos, "
              f"{shared.mean():.1%} share a lesion with training", flush=True)

summary = {
    s: {
        "test_photos_sharing_a_lesion_with_training": float(np.mean(overlap[s])),
        "models": {m: {k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                       for k, v in d.items()} for m, d in raw[s].items()},
    }
    for s in splits
}

print()
for s in splits:
    print(s)
    for m, d in summary[s]["models"].items():
        print(f"  {m:18s} " + "  ".join(f"{k} {v['mean']:.3f}±{v['std']:.3f}" for k, v in d.items()))

(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "split_check_results.json").write_text(json.dumps(summary, indent=2))

# ---- chart: AUC and malignant recall, split by photo vs split by lesion ----
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"by_photo": "#257de0", "by_lesion": "#f47230"}
LABELS = {"by_photo": "Split by photo (like the notebook)",
          "by_lesion": "Split by lesion (no lesion in both sets)"}
model_names = list(make_models())
x = np.arange(len(model_names))
width = 0.36

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, key, title in [(axes[0], "auc", "ROC AUC"),
                       (axes[1], "malignant_recall", "Malignant recall")]:
    for i, s in enumerate(splits):
        means = [summary[s]["models"][m][key]["mean"] for m in model_names]
        stds = [summary[s]["models"][m][key]["std"] for m in model_names]
        pos = x + (i - 0.5) * (width + 0.02)
        ax.bar(pos, means, width, color=COLORS[s], label=LABELS[s], zorder=2)
        ax.errorbar(pos, means, yerr=stds, fmt="none", ecolor=INK_2, elinewidth=1,
                    capsize=3, zorder=3)
        for p, v, sd in zip(pos, means, stds):
            ax.text(p, v + sd + 0.015, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9, color=INK)
    ax.set_title(title, fontsize=12, color=INK, loc="left")
    ax.set_xticks(x, model_names, color=INK)
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(axis="y", colors=INK_2, length=0)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
           fontsize=10, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.005, "5-fold cross-validation, same tuned models. "
         "Bars: mean of 5 folds; lines: ± 1 std.",
         ha="center", fontsize=9, color=INK_2)
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
fig.savefig(ROOT / "images" / "split_check.png", dpi=150, facecolor="white")
print("Saved extra_checks/results/split_check_results.json and images/split_check.png")
