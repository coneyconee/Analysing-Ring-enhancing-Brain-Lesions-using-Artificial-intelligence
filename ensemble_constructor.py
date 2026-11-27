import os, json, itertools, random
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
from tensorflow import keras

ARTIFACTS_ROOT = ""
ALL_TRIALS_CSV = ".csv"

TEST_SETS = [
    ("rebl",  ".csv"),
    ("rebl2", ".csv"),
]

SAVE_TO = ".csv"

THRESH_VAL_ACC   = 0.5
THRESH_TEST_ACC  = 0.8
THRESH_TRAIN_ACC = 0.7


RANDOM_SEED            = 1337
MAX_TRIALS_PER_FOLD    = None
TRIAL_SELECTION_METRIC = "val_acc"

ACC_COL_1 = "acc_rebl"
ACC_COL_2 = "acc_rebl2"

ACC1_TARGET = 0.1
ACC2_TARGET = 0.1

MATCH_MODE     = "ge"      #or eq
ROUND_DECIMALS = 5
MIN_BACC1      = None
MIN_BACC2      = None
SORT_BY        = ["n_models", ACC_COL_1, ACC_COL_2]
SORT_ASC       = [True, False, False]


LABELS = ["Noninfective", "Infective"]  #only use for CM labels

def cleanup(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    badcols = [c for c in df.columns if c.startswith("diagnostics_")] + ["Name"]
    df = df.drop(columns=[c for c in badcols if c in df.columns], errors="ignore")
    X = df.drop(columns=["Label"])
    y = df["Label"].astype(int).values
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return X, y


def predict_probs(model_path: str, feat_names: List[str], mean: np.ndarray, scale: np.ndarray,
                  X_test_df: pd.DataFrame) -> np.ndarray:
    missing = [f for f in feat_names if f not in X_test_df.columns]
    if missing:
        prev = ", ".join(missing[:8]) + ("..." if len(missing) > 8 else "")
        raise RuntimeError(f"Missing features in test set: {prev}")

    X = X_test_df[feat_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    X = (X - mean) / scale

    model = keras.models.load_model(model_path)
    y_prob = model.predict(X, verbose=0)
    if y_prob.ndim == 1:
        y_prob = np.stack([1.0 - y_prob, y_prob], axis=1)
    elif y_prob.shape[1] == 1:
        y_prob = np.hstack([1.0 - y_prob, y_prob])
    return y_prob


def metrics_from_probs(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = np.argmax(y_prob, axis=1)
    acc  = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    try:
        auc  = roc_auc_score(y_true, y_prob[:, 1])
    except Exception:
        auc = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (np.nan, np.nan, np.nan, np.nan)
    return dict(acc=acc, bacc=bacc, auc=auc,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def compact_members(s: str) -> str:
    try:
        arr = json.loads(s)
        return "; ".join([f"f{m['fold']}-t{m['trial_id']}" for m in arr])
    except Exception:
        return s
    
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

#sanity chk
for p in [ALL_TRIALS_CSV] + [t[1] for t in TEST_SETS]:
    if not os.path.exists(p):
        raise SystemExit(f"missing file {p}")

#load trials summary
trials_df = pd.read_csv(ALL_TRIALS_CSV)

#load test sets
test_tables = []
for name, path in TEST_SETS:
    df = pd.read_csv(path)
    if "Label" not in df.columns:
        raise SystemExit("must have Label col in test CSV")
    X_t, y_t = cleanup(df)
    test_tables.append((name, X_t, y_t))

#check required columns in all_trials.csv
for col in ["val_acc", "test_acc", "train_acc", "fold", "trial_id"]:
    if col not in trials_df.columns:
        raise SystemExit(f"missing column {col} in {ALL_TRIALS_CSV}")

#filter trials by threshold
filtered_df = trials_df[
    (trials_df["val_acc"]   >= THRESH_VAL_ACC) &
    (trials_df["test_acc"]  >= THRESH_TEST_ACC) &
    (trials_df["train_acc"] >= THRESH_TRAIN_ACC)
].copy()

print(f"filtrate {len(filtered_df)}/{len(trials_df)} trials")

if len(filtered_df) == 0:
    raise SystemExit("no trials passed thresholds")

#build lists of surviving trials and model files (per fold)
trials_by_fold: Dict[int, List[dict]] = {}
for _, r in filtered_df.iterrows():
    fold = int(r["fold"])
    tid  = int(r["trial_id"])
    fold_dir   = os.path.join(ARTIFACTS_ROOT, f"fold_{fold}")
    model_path = os.path.join(fold_dir, f"trial{tid:04d}_best.keras")
    npz_path   = os.path.join(fold_dir, f"trial{tid:04d}_preproc.npz")

    if not os.path.exists(model_path):
        continue
    if not os.path.exists(npz_path):
        raise SystemExit(f"missing preproc npz for trial {tid} in fold {fold}: {npz_path}")

    trials_by_fold.setdefault(fold, []).append({
        "fold": fold,
        "trial_id": tid,
        "row": r,
        "model_path": model_path,
        "npz_path": npz_path,
    })

if not trials_by_fold:
    raise SystemExit("no surviving trial models after path checks")

folds_sorted = sorted(trials_by_fold.keys())
print("no. folds with surviving models:", folds_sorted)

if MAX_TRIALS_PER_FOLD is not None:
    for f in folds_sorted:
        entries = trials_by_fold[f]
        entries.sort(
            key=lambda e: float(e["row"].get(TRIAL_SELECTION_METRIC, -1)),
            reverse=True
        )
        trials_by_fold[f] = entries[:MAX_TRIALS_PER_FOLD]

#load .npz for surviving trials
preproc_cache: Dict[Tuple[int, int], Tuple[List[str], np.ndarray, np.ndarray]] = {}
for f in folds_sorted:
    for e in trials_by_fold[f]:
        key = (e["fold"], e["trial_id"])
        npz = np.load(e["npz_path"], allow_pickle=True)
        feat_names = npz["feature_names"].tolist()
        mean = npz["scaler_mean"].astype(float)
        scale = npz["scaler_scale"].astype(float)
        preproc_cache[key] = (feat_names, mean, scale)

#precompute probabilities on each test set (per trial)
prob_cache: Dict[str, Dict[Tuple[int, int], np.ndarray]] = {
    name: {} for name, _, _ in test_tables
}
for name, X_test, _y_true in test_tables:
    for f in folds_sorted:
        for e in trials_by_fold[f]:
            key = (e["fold"], e["trial_id"])
            feat_names, mean, scale = preproc_cache[key]
            prob_cache[name][key] = predict_probs(
                e["model_path"], feat_names, mean, scale, X_test
            )

#to log metrics
def fill_metrics_row(base_row: dict, keys: List[Tuple[int, int]]):
    row = dict(base_row)
    for name, _X, y_true in test_tables:
        probs_list = [prob_cache[name][k] for k in keys]
        y_prob = np.mean(probs_list, axis=0) if len(probs_list) > 1 else probs_list[0]
        m = metrics_from_probs(y_true, y_prob)
        row[f"acc_{name}"]  = m["acc"]
        row[f"bacc_{name}"] = m["bacc"]
        row[f"auc_{name}"]  = m["auc"]
        row[f"tp_{name}"]   = m["tp"]
        row[f"fp_{name}"]   = m["fp"]
        row[f"tn_{name}"]   = m["tn"]
        row[f"fn_{name}"]   = m["fn"]
    return row

#enum all kfold combinations and keep only hits
lists_per_fold = [trials_by_fold[f] for f in folds_sorted]
total_combos = 1
for lst in lists_per_fold:
    total_combos *= len(lst)
print(f"Total k-fold ensemble combinations: {total_combos}")

hits_rows: List[dict] = []

for combo in itertools.product(*lists_per_fold):
    keys = [(c["fold"], c["trial_id"]) for c in combo]
    base = {
        "kind": f"ensemble_k{len(combo)}",
        "n_models": len(combo),
        "members": json.dumps([{"fold": c["fold"], "trial_id": c["trial_id"]} for c in combo]),
        "folds": json.dumps(folds_sorted),
        "paths": json.dumps([c["model_path"] for c in combo]),
    }
    row = fill_metrics_row(base, keys)

    #apply acc and balanced acc filters
    acc1 = row.get(ACC_COL_1, None)
    acc2 = row.get(ACC_COL_2, None)

    if acc1 is None or acc2 is None:
        continue

    if MATCH_MODE == "ge":
        ok = (acc1 >= ACC1_TARGET) & (acc2 >= ACC2_TARGET)
    elif MATCH_MODE == "eq":
        a1 = round(acc1, ROUND_DECIMALS)
        a2 = round(acc2, ROUND_DECIMALS)
        ok = (a1 == round(ACC1_TARGET, ROUND_DECIMALS)) and \
                (a2 == round(ACC2_TARGET, ROUND_DECIMALS))
    else:
        raise SystemExit(f"Unknown MATCH_MODE: {MATCH_MODE}")

    bacc1_col = "bacc_rebl"
    bacc2_col = "bacc_rebl2"
    if ok and MIN_BACC1 is not None and bacc1_col in row:
        ok = ok and (row[bacc1_col] >= float(MIN_BACC1))
    if ok and MIN_BACC2 is not None and bacc2_col in row:
        ok = ok and (row[bacc2_col] >= float(MIN_BACC2))

    if ok:
        hits_rows.append(row)

#aort, print, save .csv
print(f"\nmatches for {ACC_COL_1} "
        f"{'>=' if MATCH_MODE == 'ge' else '≈'} {ACC1_TARGET}"
        f" and {ACC_COL_2} "
        f"{'>=' if MATCH_MODE == 'ge' else '≈'} {ACC2_TARGET} ===")

if not hits_rows:
    print("null")
    if MATCH_MODE == "eq":
        pass
    return

hits = pd.DataFrame(hits_rows)

#sorting
sort_cols = [c for c in SORT_BY if c in hits.columns]
sort_asc  = [SORT_ASC[SORT_BY.index(c)] for c in sort_cols]
if sort_cols:
    hits = hits.sort_values(sort_cols, ascending=sort_asc)

#print
bacc1_col = "bacc_rebl"
bacc2_col = "bacc_rebl2"
display_cols = [
    "kind", "n_models", "members", "folds",
    ACC_COL_1, bacc1_col, ACC_COL_2, bacc2_col,
    "auc_rebl", "auc_rebl2", "paths"
]
display_cols = [c for c in display_cols if c in hits.columns]

hits_print = hits.copy()
if "members" in hits_print.columns:
    hits_print["members"] = hits_print["members"].apply(compact_members)

print(hits_print[display_cols].to_string(index=False))

#save csv
if SAVE_TO:
    os.makedirs(os.path.dirname(SAVE_TO), exist_ok=True)
    hits.to_csv(SAVE_TO, index=False)
    print(f"\nsaved {len(hits)} rows > {SAVE_TO}")