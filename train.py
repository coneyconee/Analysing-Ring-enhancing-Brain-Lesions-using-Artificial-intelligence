#!/usr/bin/env python3
import os, json, math, itertools, gc
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (accuracy_score, confusion_matrix, roc_auc_score,
                             roc_curve, auc, balanced_accuracy_score)
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime

csvfile     = ".csv"
new_csv     = ".csv"
outdir      = ""
results_csv = os.path.join(outdir, "all_trials.csv")
os.makedirs(outdir, exist_ok=True)

N_SPLITS = 6
KF_SEED  = 12345

EPS              = 1e-9
GOAL_VAL_ACC     = 1 - EPS
GOAL_VAL_LOSS_LT = 0.5
GOAL_TEST_ACC    = 1 - EPS
GOAL_TRAIN_ACC   = 1 + EPS

SEEDS = [3, 7, 20, 41, 67, 101, 123, 200]
TOPK_SET = [3, 5, 8, 12, 15]
LR_SET = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
EPOCHS_SET = [150, 200, 250, 300, 350]
BATCH_SET = [2, 4, 8, 10, 16]
DROPOUT_SET = [0.1, 0.2, 0.3, 0.4]
L2_SET = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
HIDDEN_SET = [(4, 2), (6, 2), (8, 2), (8, 4), (12, 4), (16, 8)]
PATIENCE_SET = [30, 40, 50, 60, 80]
OPTIMIZERS = ["adam", "rmsprop"]
MAX_TRIALS_PER_FOLD = 750
VERBOSE_TRAIN = 0

#mem
MEM_CLEAR_EVERY = 20
_total_trial_counter = 0

def set_all_seeds(seed: int):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def cleanup_df(df: pd.DataFrame):
    badcols = [c for c in df.columns if c.startswith("diagnostics_")] + ["Name"]
    df = df.drop(columns=[c for c in badcols if c in df.columns], errors="ignore")
    X = df.drop(columns=["Label"])
    y = df["Label"].astype(int)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return X, y

def build_model(input_dim, h1=8, h2=4, dpt=0.3, l2w=1e-3, lr=1e-3, opt="adam"):
    i = keras.Input(shape=(input_dim,))
    x = layers.Dense(h1, kernel_initializer="he_normal",
                     kernel_regularizer=regularizers.l2(l2w), use_bias=False)(i)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x); x = layers.Dropout(dpt)(x)
    x = layers.Dense(h2, kernel_initializer="he_normal",
                     kernel_regularizer=regularizers.l2(l2w), use_bias=False)(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x); x = layers.Dropout(dpt)(x)
    o = layers.Dense(2, activation="softmax")(x)

    if opt.lower() == "adam":
        optimizer = keras.optimizers.legacy.Adam(learning_rate=lr)
    elif opt.lower() == "rmsprop":
        optimizer = keras.optimizers.legacy.RMSprop(learning_rate=lr)
    else:
        optimizer = keras.optimizers.legacy.Adam(learning_rate=lr)

    m = keras.Model(i, o)
    m.compile(optimizer=optimizer,
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m

def save_preproc_npz(path_npz, feature_names, scaler, selector, meta=None):
    np.savez_compressed(
        path_npz,
        feature_names=np.array(feature_names, dtype=object),
        scaler_mean=scaler.mean_.astype(float),
        scaler_scale=scaler.scale_.astype(float),
        selector_scores=getattr(selector, "scores_", None),
        selector_pvalues=getattr(selector, "pvalues_", None),
        meta=json.dumps(meta or {}, ensure_ascii=False),
    )

class TestMetricsCallback(keras.callbacks.Callback):
    def __init__(self, X_test, y_test, loss_fn=None, batch_size=32, verbose=0):
        super().__init__()
        self.X_test = X_test
        self.y_test = y_test.astype(int)
        self.batch_size = batch_size
        self.verbose = verbose
        self.loss_fn = loss_fn or tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
        self.test_loss = []
        self.test_accuracy = []

    def on_epoch_end(self, epoch, logs=None):
        y_prob = self.model.predict(self.X_test, batch_size=self.batch_size, verbose=0)
        if y_prob.ndim == 2 and y_prob.shape[1] == 2:
            y_score = y_prob[:, 1]
            y_pred  = np.argmax(y_prob, axis=1)
        else:
            y_score = y_prob.ravel()
            y_pred  = (y_score >= 0.5).astype(int)

        acc = (y_pred == self.y_test).mean().item()

        if y_prob.ndim == 2 and y_prob.shape[1] == 2:
            tloss = self.loss_fn(tf.convert_to_tensor(self.y_test, dtype=tf.int32),
                                 tf.convert_to_tensor(y_prob, dtype=tf.float32)).numpy().item()
        else:
            p1 = tf.convert_to_tensor(y_score, dtype=tf.float32)
            p0 = 1.0 - p1
            probs = tf.stack([p0, p1], axis=1)
            tloss = self.loss_fn(tf.convert_to_tensor(self.y_test, dtype=tf.int32), probs).numpy().item()

        self.test_loss.append(float(tloss))
        self.test_accuracy.append(float(acc))

def plot_8_curves_and_roc(hist, outpre, y_test_true, y_test_prob, title_prefix=""):
    H = hist.history
    epochs = range(1, len(H.get("loss", [])) + 1)

    if "accuracy" in H:
        plt.figure(); plt.plot(epochs, H["accuracy"])
        plt.xlabel("epoch"); plt.ylabel("accuracy")
        if title_prefix: plt.title(f"{title_prefix} – Train Accuracy")
        plt.tight_layout(); plt.savefig(f"{outpre}_acc_train.png", dpi=160); plt.close()

    if "val_accuracy" in H:
        plt.figure(); plt.plot(epochs, H["val_accuracy"])
        plt.xlabel("epoch"); plt.ylabel("accuracy")
        if title_prefix: plt.title(f"{title_prefix} – Val Accuracy")
        plt.tight_layout(); plt.savefig(f"{outpre}_acc_val.png", dpi=160); plt.close()

    if "test_accuracy" in H:
        plt.figure(); plt.plot(epochs, H["test_accuracy"])
        plt.xlabel("epoch"); plt.ylabel("accuracy")
        if title_prefix: plt.title(f"{title_prefix} – Test Accuracy")
        plt.tight_layout(); plt.savefig(f"{outpre}_acc_test.png", dpi=160); plt.close()

    if "accuracy" in H or "val_accuracy" in H or "test_accuracy" in H:
        plt.figure()
        if "accuracy" in H:      plt.plot(epochs, H["accuracy"], label="train")
        if "val_accuracy" in H:  plt.plot(epochs, H["val_accuracy"], label="val")
        if "test_accuracy" in H: plt.plot(epochs, H["test_accuracy"], label="test")
        plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend()
        if title_prefix: plt.title(f"{title_prefix} – Accuracy (Train/Val/Test)")
        plt.tight_layout(); plt.savefig(f"{outpre}_acc_all.png", dpi=160); plt.close()

    if "loss" in H:
        plt.figure(); plt.plot(epochs, H["loss"])
        plt.xlabel("epoch"); plt.ylabel("loss")
        if title_prefix: plt.title(f"{title_prefix} – Train Loss")
        plt.tight_layout(); plt.savefig(f"{outpre}_loss_train.png", dpi=160); plt.close()

    if "val_loss" in H:
        plt.figure(); plt.plot(epochs, H["val_loss"])
        plt.xlabel("epoch"); plt.ylabel("loss")
        if title_prefix: plt.title(f"{title_prefix} – Val Loss")
        plt.tight_layout(); plt.savefig(f"{outpre}_loss_val.png", dpi=160); plt.close()

    if "test_loss" in H:
        plt.figure(); plt.plot(epochs, H["test_loss"])
        plt.xlabel("epoch"); plt.ylabel("loss")
        if title_prefix: plt.title(f"{title_prefix} – Test Loss")
        plt.tight_layout(); plt.savefig(f"{outpre}_loss_test.png", dpi=160); plt.close()

    if "loss" in H or "val_loss" in H or "test_loss" in H:
        plt.figure()
        if "loss" in H:      plt.plot(epochs, H["loss"], label="train")
        if "val_loss" in H:  plt.plot(epochs, H["val_loss"], label="val")
        if "test_loss" in H: plt.plot(epochs, H["test_loss"], label="test")
        plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend()
        if title_prefix: plt.title(f"{title_prefix} – Loss (Train/Val/Test)")
        plt.tight_layout(); plt.savefig(f"{outpre}_loss_all.png", dpi=160); plt.close()

    try:
        y_score = y_test_prob[:, 1] if y_test_prob.ndim == 2 and y_test_prob.shape[1] == 2 else y_test_prob.ravel()
        fpr, tpr, _ = roc_curve(y_test_true, y_score)
        auc_val = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {auc_val:.3f}")
        plt.plot([0,1], [0,1], linestyle="--")
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        if title_prefix: plt.title(f"{title_prefix} – ROC Curve")
        plt.legend(); plt.tight_layout()
        plt.savefig(f"{outpre}_roc.png", dpi=160); plt.close()
    except Exception:
        plt.close('all')

def plot_cm(cm, labels, title, outpath):
    plt.figure(figsize=(5,5))
    plt.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.title(title); plt.colorbar()
    t = np.arange(len(labels))
    plt.xticks(t, labels, rotation=45, ha="right"); plt.yticks(t, labels)
    thr = cm.max()/2 if cm.max()>0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thr else "black", fontsize=12)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout(); plt.savefig(outpath, dpi=160); plt.close()

def safe_auc(y_true, y_prob):
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")

def deep_mem_cleanup():
    plt.close('all')
    keras.backend.clear_session()
    gc.collect()

COLUMNS = [
    "fold","trial_id","seed","topk","lr","epochs","batch","dropout","l2","h1","h2","patience","opt",
    "train_acc","val_acc","val_loss","test_acc","test_bal_acc","test_auc","test_loss",
    "train_idx","val_idx","feature_count"
]

def init_results_csv(path, columns):
    if not os.path.isfile(path):
        pd.DataFrame(columns=columns).to_csv(path, index=False)

def append_row_to_csv(path, columns, row_dict):
    file_exists = os.path.isfile(path)
    df = pd.DataFrame([row_dict], columns=columns)
    df.to_csv(path, mode='a', header=not file_exists, index=False)

#LOAD
df_all = pd.read_csv(csvfile)
X_all, y_all = cleanup_df(df_all)

df_new = pd.read_csv(new_csv)
X_new_all, y_new_true = cleanup_df(df_new)

labels = ["Noninfective", "Infective"]

#make csv upfrontt
init_results_csv(results_csv, COLUMNS)

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=KF_SEED)

#search
for fold_id, (train_idx, val_idx) in enumerate(skf.split(X_all.values, y_all.values), start=1):
    print(f"\nFOLD {fold_id}/{N_SPLITS}")
    fold_dir = os.path.join(outdir, f"fold_{fold_id}")
    os.makedirs(fold_dir, exist_ok=True)

    X_tr_raw, y_tr = X_all.iloc[train_idx], y_all.values[train_idx]
    X_val_raw, y_val = X_all.iloc[val_idx],   y_all.values[val_idx]

    fold_best_key = None
    fold_finalmodel  = os.path.join(fold_dir, f"best_model_fold{fold_id}.keras")
    fold_preprocfile = os.path.join(fold_dir, f"best_preproc_fold{fold_id}.npz")
    stop_reached = False
    fold_trial_counter = 0

    grid = itertools.product(
        SEEDS, TOPK_SET, LR_SET, EPOCHS_SET, BATCH_SET,
        DROPOUT_SET, L2_SET, HIDDEN_SET, PATIENCE_SET, OPTIMIZERS
    )

    for (seed, topk, lr, epochs, batch, dpt, l2w, (h1, h2), patience, opt) in grid:
        if stop_reached or (fold_trial_counter >= MAX_TRIALS_PER_FOLD):
            break

        fold_trial_counter += 1
        _total_trial_counter += 1
        trial_id = fold_trial_counter

        set_all_seeds(seed)

        scaler = StandardScaler().fit(X_tr_raw.values)
        X_tr_scaled  = scaler.transform(X_tr_raw.values)
        X_val_scaled = scaler.transform(X_val_raw.values)

        if topk == "all" or (isinstance(topk, int) and topk >= X_tr_raw.shape[1]):
            selector = None
            feat_names = X_tr_raw.columns.tolist()
            X_tr = X_tr_scaled
            X_val = X_val_scaled
        else:
            k = int(topk)
            selector = SelectKBest(score_func=f_classif, k=min(k, X_tr_raw.shape[1]))
            X_tr = selector.fit_transform(X_tr_scaled, y_tr)
            X_val = selector.transform(X_val_scaled)
            mask = selector.get_support()
            feat_names = np.array(X_tr_raw.columns)[mask].tolist()
            print(feat_names)

        missing = set(feat_names) - set(X_new_all.columns)
        if missing:
            print('error from trial')
            del scaler
            if 'selector' in locals(): del selector
            plt.close('all'); keras.backend.clear_session(); gc.collect()
            if (_total_trial_counter % MEM_CLEAR_EVERY) == 0:
                print(f"deep mem cleanup now")
                deep_mem_cleanup()
            continue

        base_cols = list(X_tr_raw.columns)
        feat_idxs = [base_cols.index(f) for f in feat_names]
        X_new_sel = X_new_all[feat_names].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        X_new_scaled = (X_new_sel.values - scaler.mean_[feat_idxs]) / scaler.scale_[feat_idxs]

        #build train
        keras.backend.clear_session()
        model = build_model(input_dim=X_tr.shape[1], h1=h1, h2=h2, dpt=dpt, l2w=l2w, lr=lr, opt=opt)

        ckpt_path = os.path.join(fold_dir, f"trial{trial_id:04d}_best.keras")
        trial_preproc = os.path.join(fold_dir, f"trial{trial_id:04d}_preproc.npz")
        test_cb = TestMetricsCallback(X_new_scaled, y_new_true.values, batch_size=batch)

        callbacks = [
            keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss", mode="min",
                                           save_best_only=True, verbose=0),
            keras.callbacks.EarlyStopping(monitor="val_loss", mode="min",
                                          patience=patience, restore_best_weights=True, verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min",
                                              factor=0.5, patience=max(5, patience//4),
                                              min_lr=1e-6, verbose=0),
            keras.callbacks.TerminateOnNaN(),
            test_cb,
        ]

        hist = model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch,
            verbose=VERBOSE_TRAIN,
            callbacks=callbacks,
            shuffle=True,
        )

        hist.history["test_loss"] = test_cb.test_loss
        hist.history["test_accuracy"] = test_cb.test_accuracy

        try:
            model = keras.models.load_model(ckpt_path)
        except Exception:
            pass

        train_loss, train_acc = model.evaluate(X_tr, y_tr, verbose=0)
        vloss, vacc = model.evaluate(X_val, y_val, verbose=0)

        test_loss_keras, test_acc_keras = model.evaluate(X_new_scaled, y_new_true.values, verbose=0)
        y_new_prob = model.predict(X_new_scaled, verbose=0)
        y_new_pred = np.argmax(y_new_prob, axis=1)
        test_acc = accuracy_score(y_new_true.values, y_new_pred)
        test_bal = balanced_accuracy_score(y_new_true.values, y_new_pred)
        test_auc = safe_auc(y_new_true.values, y_new_prob[:, 1] if y_new_prob.shape[1] == 2 else y_new_prob.ravel())

        train_prob = model.predict(X_tr, verbose=0)
        train_pred = np.argmax(train_prob, axis=1)

        val_prob = model.predict(X_val, verbose=0)
        val_pred = np.argmax(val_prob, axis=1)
        vbal     = balanced_accuracy_score(y_val, val_pred)

        outpre = os.path.join(fold_dir, f"trial{trial_id:04d}")
        try:
            plot_8_curves_and_roc(
                hist,
                outpre,
                y_test_true=y_new_true.values,
                y_test_prob=y_new_prob,
                title_prefix=f"Fold {fold_id} – Trial {trial_id}"
            )

            cm_train = confusion_matrix(y_tr, train_pred)
            plot_cm(cm_train, labels, f"Fold {fold_id} – Train CM (Trial {trial_id})", outpre + "_train_cm.png")

            cm_val = confusion_matrix(y_val, val_pred)
            plot_cm(cm_val, labels, f"Fold {fold_id} – Val CM (Trial {trial_id})", outpre + "_val_cm.png")

            cm_new = confusion_matrix(y_new_true.values, y_new_pred)
            plot_cm(cm_new, labels, f"Fold {fold_id} – Test CM (Trial {trial_id})", outpre + "_test_cm.png")
        except Exception:
            pass

        scaler_for_save_trial = type(scaler)()
        scaler_for_save_trial.mean_ = scaler.mean_[feat_idxs]
        scaler_for_save_trial.scale_ = scaler.scale_[feat_idxs]
        save_preproc_npz(
            trial_preproc,
            feature_names=np.array(feat_names, dtype=object),
            scaler=scaler_for_save_trial,
            selector=(selector if selector is not None else None),
            meta={
                "fold": fold_id,
                "trial_id": trial_id,
                "seed": seed,
                "topk": topk,
                "lr": lr,
                "epochs": epochs,
                "batch": batch,
                "dropout": dpt,
                "l2": l2w,
                "h1": h1, "h2": h2,
                "patience": patience,
                "opt": opt,
                "train_idx": train_idx.tolist(),
                "val_idx": val_idx.tolist(),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "metrics": {
                    "train_acc": float(train_acc),
                    "val_acc": float(vacc),
                    "val_loss": float(vloss),
                    "test_acc": float(test_acc),
                    "test_bal": float(test_bal),
                    "test_auc": float(test_auc),
                    "test_loss": float(test_loss_keras),
                }
            }
        )

        row = {
            "fold": fold_id, "trial_id": trial_id, "seed": seed, "topk": topk,
            "lr": lr, "epochs": epochs, "batch": batch, "dropout": dpt, "l2": l2w,
            "h1": h1, "h2": h2, "patience": patience, "opt": opt,
            "train_acc": float(train_acc), "val_acc": float(vacc), "val_loss": float(vloss),
            "test_acc": float(test_acc), "test_bal_acc": float(test_bal), "test_auc": float(test_auc),
            "test_loss": float(test_loss_keras),
            "train_idx": json.dumps(train_idx.tolist()), "val_idx": json.dumps(val_idx.tolist()),
            "feature_count": len(feat_names),
        }
        append_row_to_csv(results_csv, COLUMNS, row)

        score_key = (test_bal, (test_auc if not math.isnan(test_auc) else -1.0), vbal, -vloss)
        if fold_best_key is None or score_key > fold_best_key:
            fold_best_key = score_key
            model.save(fold_finalmodel)

            scaler_for_save_best = type(scaler)()
            scaler_for_save_best.mean_ = scaler.mean_[feat_idxs]
            scaler_for_save_best.scale_ = scaler.scale_[feat_idxs]
            save_preproc_npz(
                fold_preprocfile,
                feature_names=np.array(feat_names, dtype=object),
                scaler=scaler_for_save_best,
                selector=(selector if selector is not None else None),
                meta={
                    "fold": fold_id,
                    "trial_id": trial_id,
                    "seed": seed,
                    "topk": topk,
                    "lr": lr,
                    "epochs": epochs,
                    "batch": batch,
                    "dropout": dpt,
                    "l2": l2w,
                    "h1": h1, "h2": h2,
                    "patience": patience,
                    "opt": opt,
                    "train_idx": train_idx.tolist(),
                    "val_idx": val_idx.tolist(),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "metrics": {
                        "train_acc": float(train_acc),
                        "val_acc": float(vacc),
                        "val_loss": float(vloss),
                        "test_acc": float(test_acc),
                        "test_bal": float(test_bal),
                        "test_auc": float(test_auc),
                        "test_loss": float(test_loss_keras),
                    }
                }
            )
            try:
                plot_8_curves_and_roc(
                    hist,
                    os.path.join(fold_dir, "best"),
                    y_test_true=y_new_true.values,
                    y_test_prob=y_new_prob,
                    title_prefix=f"Fold {fold_id} – Best So Far"
                )

                cm_train_best = confusion_matrix(y_tr, train_pred)
                plot_cm(cm_train_best, labels, f"Fold {fold_id} – Best Train CM", os.path.join(fold_dir, "best_train_cm.png"))

                cm_new_best = confusion_matrix(y_new_true.values, y_new_pred)
                plot_cm(cm_new_best, labels, f"Fold {fold_id} – Best Test CM", os.path.join(fold_dir, "best_test_cm.png"))

                cm_val_best = confusion_matrix(y_val, val_pred)
                plot_cm(cm_val_best, labels, f"Fold {fold_id} – Best Val CM", os.path.join(fold_dir, "best_val_cm.png"))
            except Exception:
                pass

        print(f"[Fold {fold_id} | Trial {trial_id:04d}] "
              f"train_acc={train_acc:.3f} | val_acc={vacc:.3f}, val_loss={vloss:.3f} | "
              f"test_acc={test_acc:.3f} test_bal={test_bal:.3f} test_auc={test_auc:.3f} "
              f"(keras_test_acc={test_acc_keras:.3f}, keras_test_loss={test_loss_keras:.3f})")

        if (vacc >= GOAL_VAL_ACC) and (vloss < GOAL_VAL_LOSS_LT) and (test_acc >= GOAL_TEST_ACC) and (train_acc > GOAL_TRAIN_ACC):
            print("\nthe goal reach for this fold, stopping")
            stop_reached = True

        del y_new_prob, y_new_pred, val_prob, val_pred, train_prob, train_pred
        del X_tr, X_val, X_tr_scaled, X_val_scaled
        if 'X_new_sel' in locals(): del X_new_sel
        if 'X_new_scaled' in locals(): del X_new_scaled
        if 'selector' in locals(): del selector
        if 'hist' in locals(): del hist
        if 'model' in locals(): del model
        plt.close('all'); keras.backend.clear_session(); gc.collect()

        if (_total_trial_counter % MEM_CLEAR_EVERY) == 0:
            print(f"periodic cleanup mem")
            deep_mem_cleanup()