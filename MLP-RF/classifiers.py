import json
import os

import joblib
import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

SEED = 42
EXCLUDE = {"pcap_id", "label", "filename"}

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_SCRIPT_DIR, "data")
_RESULTS_DIR = os.path.join(_SCRIPT_DIR, "results")
os.makedirs(_DATA_DIR, exist_ok=True)
os.makedirs(_RESULTS_DIR, exist_ok=True)

_DATA_CSV = os.path.join(_DATA_DIR, "network_data.csv")
_RESULTS_PNG = os.path.join(_RESULTS_DIR, "training_plots.png")
_SPLIT_TXT = os.path.join(_SCRIPT_DIR, "train_test_split.txt")
_MANIFEST_JSON = os.path.join(_SCRIPT_DIR, "model_manifest.json")
_MLP_PATH = os.path.join(_SCRIPT_DIR, "mlp.joblib")
_RF_PATH = os.path.join(_SCRIPT_DIR, "rf.joblib")
_MLP_SCALER_PATH = os.path.join(_SCRIPT_DIR, "mlp_scaler.joblib")


def main() -> None:
    df = pd.read_csv(_DATA_CSV)
    print(f"Sessions: {len(df)}  ({(df.label==1).sum()} AI / {(df.label==0).sum()} Normal)")

    feat_cols = [col for col in df.columns if col not in EXCLUDE]
    print(f"Features ({len(feat_cols)}): {feat_cols}\n")

    X = df[feat_cols].values
    y = df["label"].values
    filenames = df["filename"].astype(str).values

    X_sc = StandardScaler().fit_transform(X)

    def mlp_factory():
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.01,
            learning_rate="adaptive",
            max_iter=5000,
            random_state=SEED,
        )

    def rf_factory():
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print("=" * 50)
    print("5-FOLD CROSS VALIDATION")
    print("=" * 50)

    cv_mlp = cross_val_score(mlp_factory(), X_sc, y, cv=skf, scoring="accuracy")
    cv_rf = cross_val_score(rf_factory(), X, y, cv=skf, scoring="accuracy")
    cv_mlp_auc = cross_val_score(mlp_factory(), X_sc, y, cv=skf, scoring="roc_auc")
    cv_rf_auc = cross_val_score(rf_factory(), X, y, cv=skf, scoring="roc_auc")

    print(
        f"MLP : {cv_mlp.mean()*100:.1f}% ± {cv_mlp.std()*100:.1f}%  "
        f"folds: {' '.join(f'{v*100:.0f}' for v in cv_mlp)}"
    )
    print(
        f"RF  : {cv_rf.mean()*100:.1f}%  ± {cv_rf.std()*100:.1f}%  "
        f"folds: {' '.join(f'{v*100:.0f}' for v in cv_rf)}"
    )
    print(f"MLP AUC: {cv_mlp_auc.mean():.3f} ± {cv_mlp_auc.std():.3f}")
    print(f"RF  AUC: {cv_rf_auc.mean():.3f} ± {cv_rf_auc.std():.3f}\n")

    holdout = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, te_idx = next(holdout.split(X, y))

    train_names = filenames[tr_idx]
    test_names = filenames[te_idx]
    train_labels = y[tr_idx]
    test_labels = y[te_idx]

    with open(_SPLIT_TXT, "w", encoding="utf-8") as fp:
        fp.write(
            "# MLP-RF tabular models — stratified 70/30 holdout (classifiers.py).\n"
            f"# random_state={SEED}, test_size=0.30\n"
            f"# label: 0=Normal, 1=AI\n"
            f"# train_rows={len(tr_idx)} test_rows={len(te_idx)}\n\n"
        )
        fp.write("[TRAIN]\n")
        for name, lab in sorted(zip(train_names, train_labels), key=lambda t: t[0]):
            fp.write(f"{name}\t{int(lab)}\n")
        fp.write("\n[TEST]\n")
        for name, lab in sorted(zip(test_names, test_labels), key=lambda t: t[0]):
            fp.write(f"{name}\t{int(lab)}\n")
    print(f"Wrote split listing: {_SPLIT_TXT}")

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr_idx])
    X_te = scaler.transform(X[te_idx])
    y_tr, y_te = y[tr_idx], y[te_idx]

    print("=" * 50)
    print("HOLDOUT 70/30")
    print("=" * 50)

    mlp = mlp_factory()
    mlp.fit(X_tr, y_tr)
    yp_mlp = mlp.predict(X_te)
    yp_mlp_prob = mlp.predict_proba(X_te)[:, 1]
    acc_mlp = accuracy_score(y_te, yp_mlp) * 100
    auc_mlp = roc_auc_score(y_te, yp_mlp_prob)
    cm_mlp = confusion_matrix(y_te, yp_mlp)
    print(f"MLP: {acc_mlp:.1f}%  AUC: {auc_mlp:.3f}")
    print(classification_report(y_te, yp_mlp, target_names=["Normal", "AI"]))

    rf = rf_factory()
    rf.fit(X[tr_idx], y_tr)
    yp_rf = rf.predict(X[te_idx])
    yp_rf_prob = rf.predict_proba(X[te_idx])[:, 1]
    acc_rf = accuracy_score(y_te, yp_rf) * 100
    auc_rf = roc_auc_score(y_te, yp_rf_prob)
    cm_rf = confusion_matrix(y_te, yp_rf)
    print(f"RF : {acc_rf:.1f}%  AUC: {auc_rf:.3f}")
    print(classification_report(y_te, yp_rf, target_names=["Normal", "AI"]))

    joblib.dump(mlp, _MLP_PATH)
    joblib.dump(rf, _RF_PATH)
    joblib.dump(scaler, _MLP_SCALER_PATH)
    print(f"Saved {_MLP_PATH}\nSaved {_RF_PATH}\nSaved {_MLP_SCALER_PATH}")

    manifest = {
        "description": "Tabular MLP + RF on network_data.csv (final_paper_models/MLP-RF only).",
        "label_encoding": {"Normal": 0, "AI": 1},
        "positive_class_index": 1,
        "feature_columns": feat_cols,
        "random_state": SEED,
        "test_size": 0.30,
        "artifacts": {
            "network_data_csv": os.path.relpath(_DATA_CSV, _SCRIPT_DIR),
            "dominant_flows_csv": os.path.relpath(
                os.path.join(_DATA_DIR, "dominant_flows.csv"), _SCRIPT_DIR
            ),
            "mlp": os.path.basename(_MLP_PATH),
            "rf": os.path.basename(_RF_PATH),
            "mlp_scaler": os.path.basename(_MLP_SCALER_PATH),
            "train_test_split_txt": os.path.basename(_SPLIT_TXT),
            "results_plots_png": os.path.relpath(_RESULTS_PNG, _SCRIPT_DIR),
            "infer_script": "infer.py",
        },
        "inference": {
            "mlp": {
                "inputs": "raw feature vector in feature_columns order",
                "preprocess": "X_scaled = mlp_scaler.transform(X_raw.reshape(1, -1))",
                "outputs": "predict_proba[:, 1] is P(AI)",
            },
            "rf": {
                "inputs": "raw feature vector (same order), no scaler",
                "outputs": "predict_proba[:, 1] is P(AI)",
            },
        },
    }
    with open(_MANIFEST_JSON, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
    print(f"Wrote {_MANIFEST_JSON}")

    mlp_imp = np.abs(mlp.coefs_[0]).sum(axis=1)
    rf_imp = rf.feature_importances_

    ai_label = y_tr == 1
    normal_label = y_tr == 0

    print("\nFeature directions:")
    print(f"{'Feature':<30} {'AI mean':>10} {'Non-AI mean':>12} {'→ Predicts'}")
    print("-" * 65)
    for i, col in enumerate(feat_cols):
        ai_mean = X_tr[ai_label, i].mean()
        norm_mean = X_tr[normal_label, i].mean()
        direction = "AI" if ai_mean > norm_mean else "Non-AI"
        print(f"{col:<30} {ai_mean:>10.2f} {norm_mean:>10.2f}   → {direction}")

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle(
        f"LLM vs Normal Traffic  |  MLP CV: {cv_mlp.mean()*100:.1f}%  RF CV: {cv_rf.mean()*100:.1f}%",
        fontsize=13,
    )

    sns.heatmap(
        cm_mlp,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "AI"],
        yticklabels=["Normal", "AI"],
        ax=axes[0, 0],
    )
    axes[0, 0].set_title(f"MLP Holdout — {acc_mlp:.1f}%  AUC: {auc_mlp:.3f}")
    axes[0, 0].set_xlabel("Predicted")
    axes[0, 0].set_ylabel("True")

    sns.heatmap(
        cm_rf,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Normal", "AI"],
        yticklabels=["Normal", "AI"],
        ax=axes[0, 1],
    )
    axes[0, 1].set_title(f"RF Holdout — {acc_rf:.1f}%  AUC: {auc_rf:.3f}")
    axes[0, 1].set_xlabel("Predicted")
    axes[0, 1].set_ylabel("True")

    fo_mlp = np.argsort(mlp_imp)
    axes[1, 0].barh([feat_cols[i] for i in fo_mlp], mlp_imp[fo_mlp], color="steelblue")
    axes[1, 0].set_title("MLP Feature Importances")
    axes[1, 0].set_xlabel("Importance")
    axes[1, 0].tick_params(axis="y", labelsize=8)

    fo_rf = np.argsort(rf_imp)
    axes[1, 1].barh([feat_cols[i] for i in fo_rf], rf_imp[fo_rf], color="seagreen")
    axes[1, 1].set_title("RF Feature Importances")
    axes[1, 1].set_xlabel("Importance")
    axes[1, 1].tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    plt.savefig(_RESULTS_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {_RESULTS_PNG}")

    print(
        f"""
Sessions : {len(df)}  ({(df.label==1).sum()} AI / {(df.label==0).sum()} Normal)
Features : {len(feat_cols)}
MLP CV   : {cv_mlp.mean()*100:.1f}% ± {cv_mlp.std()*100:.1f}%  AUC: {cv_mlp_auc.mean():.3f}
RF  CV   : {cv_rf.mean()*100:.1f}% ± {cv_rf.std()*100:.1f}%  AUC: {cv_rf_auc.mean():.3f}
Holdout  : MLP {acc_mlp:.1f}% (AUC {auc_mlp:.3f})  RF {acc_rf:.1f}% (AUC {auc_rf:.3f})
"""
    )


if __name__ == "__main__":
    main()
