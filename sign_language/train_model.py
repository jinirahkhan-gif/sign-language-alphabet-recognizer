"""
Step 2 - train the classifier on the data you recorded.

Run:
    python train_model.py

Evaluation is done on recordings the model never saw during training: for
each letter, the LAST recording (one key press) is held out as the test set.
Splitting random frames would be misleading, because neighbouring frames of
one recording are almost identical and would inflate the accuracy.
"""

import csv
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

from common import DATA_FILE, FEATURES_PER_HAND, MODEL_FILE


def load():
    X, y, bursts = [], [], []
    with open(DATA_FILE, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            y.append(row[0])
            bursts.append(int(row[1]))
            X.append([float(v) for v in row[2:]])
    return np.array(X, dtype=np.float32), np.array(y), np.array(bursts)


def split(y, bursts):
    test = np.zeros(len(y), dtype=bool)
    single = []
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        ids = sorted(set(bursts[idx]))
        if len(ids) >= 2:
            test[idx[bursts[idx] == ids[-1]]] = True
        else:
            cut = int(len(idx) * 0.8)
            test[idx[cut:]] = True
            single.append(label)
    return ~test, test, single


def main():
    if not DATA_FILE.exists():
        raise SystemExit("No data yet. Run collect_data.py first.")
    X, y, bursts = load()
    classes = sorted(set(y))
    if len(classes) < 2:
        raise SystemExit("Record at least 2 different letters first.")
    print(f"{len(y)} samples, {len(classes)} labels: {' '.join(classes)}")

    train, test, single = split(y, bursts)
    clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    clf.fit(X[train], y[train])
    pred = clf.predict(X[test])

    print(f"\nTest accuracy on unseen recordings: "
          f"{accuracy_score(y[test], pred) * 100:.2f}%  "
          f"({test.sum()} test samples)")
    print(classification_report(y[test], pred, zero_division=0))

    cm = confusion_matrix(y[test], pred, labels=clf.classes_)
    pairs = Counter()
    for i, a in enumerate(clf.classes_):
        for j, b in enumerate(clf.classes_):
            if i != j and cm[i, j]:
                pairs[(a, b)] = cm[i, j]
    if pairs:
        print("Most confused (true -> predicted):")
        for (a, b), n in pairs.most_common(5):
            print(f"  {a} -> {b}: {n} samples")

    if single:
        print("\nWARNING: these labels have only ONE recording, so their test "
              "frames come from the same take as their training frames and "
              f"the accuracy is optimistic: {' '.join(single)}")
        print("Record each of them at least 2 more times for an honest result.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(clf.classes_)), clf.classes_)
        ax.set_yticks(range(len(clf.classes_)), clf.classes_)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion matrix (unseen recordings)")
        out = MODEL_FILE.parent / "confusion_matrix.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"\nSaved {out.name}")
    except Exception:
        pass

    final = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    final.fit(X, y)
    joblib.dump({"model": final, "hands": X.shape[1] // FEATURES_PER_HAND},
                MODEL_FILE)
    print(f"Final model (trained on all data) saved to {MODEL_FILE.name}")


if __name__ == "__main__":
    main()
