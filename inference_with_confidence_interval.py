import os, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, accuracy_score, balanced_accuracy_score, roc_auc_score
)
from tensorflow import keras
from statsmodels.stats.proportion import proportion_confint  #for Wilson & Jeffreys


model1 = 'Fold 1/.keras'
npz1   = 'Fold 1/.npz'

model2 = "Fold 2/.keras"
npz2   = "Fold 2/.npz"

model3 = "Fold 3/.keras"
npz3   = "Fold 3/.npz"

model4 = "Fold 4/.keras"
npz4   = "Fold 4/.npz"

model5 = "Fold 5/.keras"
npz5   = "Fold 5/.npz"

model6 = "Fold 6/.keras"
npz6   = "Fold 6/.npz"

CSV_1 = "csv"
CSV_2 = ".csv"
LABELS = ["neoplastic", "infective"]

def collect_pairs():
    raw = [(model1, npz1), (model2, npz2), (model3, npz3),
           (model4, npz4), (model5, npz5), (model6, npz6)]
    pairs = []
    for m, n in raw:
        m = (m or "").strip(); n = (n or "").strip()
        if not m and not n:
            continue
        if not (m and n):
            raise ValueError("pointer missing")
        if not os.path.exists(m):
            raise FileNotFoundError("model not found")
        if not os.path.exists(n):
            raise FileNotFoundError("preproc not found")
        pairs.append((m, n))
    if not pairs:
        raise RuntimeError("no pair found")
    return pairs


def load_preproc(npz_path):
    npz = np.load(npz_path, allow_pickle=True)
    for k in ("feature_names", "scaler_mean", "scaler_scale"):
        if k not in npz:
            raise KeyError("missing k")
    feat_names = npz["feature_names"].tolist()
    mean = npz["scaler_mean"].astype(float)
    scale = npz["scaler_scale"].astype(float)
    if not (len(feat_names) == len(mean) == len(scale)):
        raise ValueError("inconsistent lengths in preproc file")
    return feat_names, mean, scale


def prepare_matrix(df, feat_names, mean, scale):
    missing = [f for f in feat_names if f not in df.columns]
    if missing:
        prev = ", ".join(missing[:8]) + ("..." if len(missing) > 8 else "")
        raise ValueError("missing features in csv")
    X = df[feat_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    X = (X - mean) / scale
    return X


def ensemble_probs_for_csv(csv_path, pairs):
    df = pd.read_csv(csv_path)
    if "Label" not in df.columns:
        raise ValueError("canot find label")
    y_true = df["Label"].astype(int).values

    prob_list, used = [], []
    for model_path, preproc_path in pairs:
        feat_names, mean, scale = load_preproc(preproc_path)
        X = prepare_matrix(df, feat_names, mean, scale)
        model = keras.models.load_model(model_path)
        y_prob = model.predict(X, verbose=0)

        if y_prob.ndim == 1:
            y_prob = np.stack([1.0 - y_prob, y_prob], axis=1)
        elif y_prob.shape[1] == 1:
            y_prob = np.hstack([1.0 - y_prob, y_prob])

        prob_list.append(y_prob)
        used.append((model_path, preproc_path, len(feat_names)))

    y_prob_ens = np.mean(prob_list, axis=0) if len(prob_list) > 1 else prob_list[0]
    return y_true, y_prob_ens, used


def metrics_and_cm(y_true, y_prob_ens):

    y_pred = np.argmax(y_prob_ens, axis=1)
    acc  = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob_ens[:, 1])
    except Exception:
        auc = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return acc, bacc, auc, cm, y_pred


def accuracy_cis_wilson_jeffreys(y_true, y_pred, alpha=0.05):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    correct = np.sum(y_true == y_pred)
    n = len(y_true)
    acc = correct / n

    #Wilson CI
    wilson_lo, wilson_hi = proportion_confint(
        count=correct,
        nobs=n,
        alpha=alpha,
        method="wilson"
    )

    #Jeffreys CI
    jeff_lo, jeff_hi = proportion_confint(
        count=correct,
        nobs=n,
        alpha=alpha,
        method="jeffreys"
    )

    return acc, (wilson_lo, wilson_hi), (jeff_lo, jeff_hi)


def plot_cm_on_axes(ax, cm, labels, title):
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)

    thr = cm.max()/2 if cm.max() > 0 else 0.5
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color=("white" if cm[i, j] > thr else "black")
            )
    
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


pairs = collect_pairs()

y_true_1, yprob_1, used_1 = ensemble_probs_for_csv(CSV_1, pairs)
acc1, bacc1, auc1, cm1, ypred_1 = metrics_and_cm(y_true_1, yprob_1)
acc1_val, (acc1_wil_lo, acc1_wil_hi), (acc1_jeff_lo, acc1_jeff_hi) = accuracy_cis_wilson_jeffreys(
    y_true_1, ypred_1
)

y_true_2, yprob_2, used_2 = ensemble_probs_for_csv(CSV_2, pairs)
acc2, bacc2, auc2, cm2, ypred_2 = metrics_and_cm(y_true_2, yprob_2)
acc2_val, (acc2_wil_lo, acc2_wil_hi), (acc2_jeff_lo, acc2_jeff_hi) = accuracy_cis_wilson_jeffreys(
    y_true_2, ypred_2
)


print("Original dataset")
print(CSV_1)
print(f"samples:                   {len(y_true_1)}")
print(f"accuracy:                  {acc1_val:.3f}")
print(f"  Wilson 95% CI:           [{acc1_wil_lo:.3f}, {acc1_wil_hi:.3f}]")
print(f"  Jeffreys 95% CI:         [{acc1_jeff_lo:.3f}, {acc1_jeff_hi:.3f}]")
print(f"balanced accuracy:         {bacc1:.3f}")
print(f"AUC:                       {auc1:.3f}")
print()

print("New dataset")
print(CSV_2)
print(f"samples:                   {len(y_true_2)}")
print(f"accuracy:                  {acc2_val:.3f}")
print(f"  Wilson 95% CI:           [{acc2_wil_lo:.3f}, {acc2_wil_hi:.3f}]")
print(f"  Jeffreys 95% CI:         [{acc2_jeff_lo:.3f}, {acc2_jeff_hi:.3f}]")
print(f"balanced accuracy:         {bacc2:.3f}")
print(f"AUC:                       {auc2:.3f}")


fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_cm_on_axes(axes[0], cm1, LABELS, "Original dataset")
plot_cm_on_axes(axes[1], cm2, LABELS, "New dataset")
plt.tight_layout()
plt.show()