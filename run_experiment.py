"""Uplift + XAI experiment on Criteo Uplift v2.1 sample."""
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklift.metrics import qini_auc_score, qini_curve, uplift_auc_score, uplift_curve
from sklearn.tree import DecisionTreeRegressor, export_text
from sklift.models import ClassTransformation, TwoModels

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "criteo-uplift-v2.1.csv"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
SAMPLE_PATH = ROOT / "data" / "criteo_sample_150k.csv"
SAMPLE_PATH.parent.mkdir(exist_ok=True)
RESULTS_PATH = ROOT / "results" / "experiment_results.json"
RESULTS_PATH.parent.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET_N = 150_000
FEATURES = [f"f{i}" for i in range(12)]
LIME_SAMPLES = 5000
LIME_FEATURES = 6


def load_sample() -> pd.DataFrame:
    if SAMPLE_PATH.exists():
        df = pd.read_csv(SAMPLE_PATH)
        if len(df) >= TARGET_N * 0.9:
            print("Loaded cached sample", len(df))
            return df

    parts = []
    est_rows = 14_000_000
    for chunk in pd.read_csv(DATA_PATH, chunksize=300_000):
        n = int(len(chunk) * (TARGET_N / est_rows))
        n = max(1000, min(n, 8000, len(chunk)))
        parts.append(chunk.sample(n=n, random_state=RANDOM_STATE))
        if sum(len(p) for p in parts) >= TARGET_N:
            break

    df = pd.concat(parts, ignore_index=True)
    if len(df) > TARGET_N:
        df = df.sample(n=TARGET_N, random_state=RANDOM_STATE)
    df.to_csv(SAMPLE_PATH, index=False)
    print("Saved sample", len(df))
    return df


def actual_uplift(mask: np.ndarray, y: np.ndarray, w: np.ndarray) -> float | None:
    t = mask & (w == 1)
    c = mask & (w == 0)
    if t.sum() == 0 or c.sum() == 0:
        return None
    return float(y[t].mean() - y[c].mean())


def shap_values_1d(explainer, x_df: pd.DataFrame) -> np.ndarray:
    vals = explainer.shap_values(x_df.values)
    if isinstance(vals, list):
        return vals[1]
    return vals


def main():
    df = load_sample()
    df = df.rename(columns={"treatment": "W", "conversion": "Y"})
    X = df[FEATURES].values
    W = df["W"].values
    Y = df["Y"].values

    stats = {
        "n": int(len(df)),
        "treatment_rate": float(W.mean()),
        "conversion_rate": float(Y.mean()),
        "ate_conversion": float(Y[W == 1].mean() - Y[W == 0].mean()),
        "visit_rate": float(df["visit"].mean()),
    }

    X_train, X_test, W_train, W_test, Y_train, Y_test = train_test_split(
        X, W, Y, test_size=0.2, random_state=RANDOM_STATE, stratify=W
    )

    est_trmnt = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1,
        verbosity=0,
    )
    est_ctrl = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE + 1,
        eval_metric="logloss",
        n_jobs=-1,
        verbosity=0,
    )

    print("Training models...")
    m1 = TwoModels(estimator_trmnt=est_trmnt, estimator_ctrl=est_ctrl)
    m1.fit(X_train, Y_train, W_train)
    uplift_m1 = m1.predict(X_test)

    m2 = ClassTransformation(
        estimator=xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
            verbosity=0,
        )
    )
    m2.fit(X_train, Y_train, W_train)
    uplift_m2 = m2.predict(X_test)

    m3 = DecisionTreeRegressor(max_depth=5, min_samples_leaf=400, random_state=RANDOM_STATE)
    p_w = float(W_train.mean())
    y_star_train = Y_train * W_train / p_w - Y_train * (1 - W_train) / (1 - p_w)
    m3.fit(X_train, y_star_train)
    uplift_m3 = m3.predict(X_test)
    tree_rules = export_text(m3, feature_names=FEATURES, max_depth=3)

    baseline = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1,
        verbosity=0,
    )
    baseline.fit(X_train, Y_train)
    response_score = baseline.predict_proba(X_test)[:, 1]

    metrics = {}
    for name, scores in [
        ("M1_TLearner", uplift_m1),
        ("M2_ClassTransformation", uplift_m2),
        ("M3_UpliftTree", uplift_m3),
    ]:
        auuc = float(uplift_auc_score(Y_test, scores, W_test))
        qini = float(qini_auc_score(Y_test, scores, W_test))
        metrics[name] = {"AUUC": round(auuc, 4), "Qini": round(qini, 4)}
        print(name, metrics[name])

    metrics["Baseline_Response"] = {"AUC_ROC": round(float(roc_auc_score(Y_test, response_score)), 4)}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, curve_fn, score_fn, title in [
        (axes[0], uplift_curve, uplift_auc_score, "Uplift curve (AUUC)"),
        (axes[1], qini_curve, qini_auc_score, "Qini curve"),
    ]:
        for name, scores, color in [
            ("T-Learner", uplift_m1, "C0"),
            ("Class Transf.", uplift_m2, "C1"),
            ("Uplift tree", uplift_m3, "C2"),
        ]:
            xs, ys = curve_fn(Y_test, scores, W_test)
            val = score_fn(Y_test, scores, W_test)
            ax.plot(xs, ys, label=f"{name} ({val:.4f})", color=color)
        ax.set_title(title)
        ax.set_xlabel("Share of sample")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "uplift_qini_curves.png", dpi=150)
    plt.close()

    print("Computing SHAP...")
    X_test_df = pd.DataFrame(X_test, columns=FEATURES)
    shap_subset = X_test_df.sample(n=min(2000, len(X_test_df)), random_state=RANDOM_STATE)
    shap_idx = shap_subset.index.to_numpy()

    explainer_trmnt = shap.TreeExplainer(m1.estimator_trmnt)
    shap_trmnt = shap_values_1d(explainer_trmnt, shap_subset)
    explainer_ctrl = shap.TreeExplainer(m1.estimator_ctrl)
    shap_ctrl = shap_values_1d(explainer_ctrl, shap_subset)
    shap_uplift_m1 = shap_trmnt - shap_ctrl
    mean_abs_shap_m1 = np.abs(shap_uplift_m1).mean(axis=0)

    explainer_m2 = shap.TreeExplainer(m2.estimator)
    shap_m2 = shap_values_1d(explainer_m2, shap_subset)
    mean_abs_shap_m2 = np.abs(shap_m2).mean(axis=0)

    explainer_response = shap.TreeExplainer(baseline)
    shap_response = shap_values_1d(explainer_response, shap_subset)
    mean_abs_shap_response = np.abs(shap_response).mean(axis=0)

    fi_m3 = m3.feature_importances_

    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "M1_SHAP_uplift": mean_abs_shap_m1,
            "M2_SHAP": mean_abs_shap_m2,
            "M3_FI": fi_m3,
            "Response_SHAP": mean_abs_shap_response,
        }
    ).sort_values("M1_SHAP_uplift", ascending=False)

    spearman_m1_m3, p_m1_m3 = spearmanr(importance["M1_SHAP_uplift"], importance["M3_FI"])
    spearman_m1_m2, p_m1_m2 = spearmanr(importance["M1_SHAP_uplift"], importance["M2_SHAP"])
    spearman_uplift_response, p_uplift_response = spearmanr(
        importance["M1_SHAP_uplift"], importance["Response_SHAP"]
    )

    top_k = 10
    imp_top = importance.head(top_k)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp_top["feature"][::-1], imp_top["M1_SHAP_uplift"][::-1], color="steelblue")
    ax.set_xlabel("mean |SHAP| (T-Learner uplift)")
    ax.set_title("Global feature importance (M1, black-box uplift)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_global_m1.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp_top["feature"][::-1], imp_top["Response_SHAP"][::-1], color="coral")
    ax.set_xlabel("mean |SHAP| (response model)")
    ax.set_title("Global feature importance (response baseline, black-box)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_global_response.png", dpi=150)
    plt.close()

    top_feats = importance.head(top_k)["feature"].tolist()
    m1_vals = importance.set_index("feature").loc[top_feats, "M1_SHAP_uplift"].values
    m2_vals = importance.set_index("feature").loc[top_feats, "M2_SHAP"].values
    m3_vals = importance.set_index("feature").loc[top_feats, "M3_FI"].values
    resp_vals = importance.set_index("feature").loc[top_feats, "Response_SHAP"].values
    m1_n = m1_vals / m1_vals.max()
    m2_n = m2_vals / m2_vals.max()
    m3_n = m3_vals / m3_vals.max()
    resp_n = resp_vals / resp_vals.max()

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(top_k)
    w = 0.2
    ax.bar(x - 1.5 * w, m1_n, width=w, label="M1 uplift SHAP")
    ax.bar(x - 0.5 * w, m2_n, width=w, label="M2 SHAP")
    ax.bar(x + 0.5 * w, m3_n, width=w, label="M3 FI")
    ax.bar(x + 1.5 * w, resp_n, width=w, label="Response SHAP")
    ax.set_xticks(x)
    ax.set_xticklabels(top_feats, rotation=45, ha="right")
    ax.set_ylabel("Normalized importance")
    ax.set_title("Top-10 features: black-box vs interpretable tree")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "importance_compare.png", dpi=150)
    plt.close()

    # --- Decile analysis: uplift score vs factual uplift + SHAP profile ---
    print("Decile analysis...")
    decile_labels = pd.qcut(uplift_m1, 10, labels=False, duplicates="drop")
    shap_index_set = set(shap_subset.index)
    decile_rows = []
    for d in sorted(np.unique(decile_labels)):
        mask = decile_labels == d
        in_shap = [i for i in np.where(mask)[0] if i in shap_index_set]
        if in_shap:
            pos = [shap_subset.index.get_loc(i) for i in in_shap]
            sub_shap = np.abs(shap_uplift_m1[pos])
            top_feat_idx = int(sub_shap.mean(axis=0).argmax())
            top_feat = FEATURES[top_feat_idx]
            mean_top_shap = float(sub_shap.mean(axis=0).max())
        else:
            top_feat = ""
            mean_top_shap = None

        decile_rows.append(
            {
                "decile": int(d) + 1,
                "n": int(mask.sum()),
                "mean_predicted_uplift": float(uplift_m1[mask].mean()),
                "actual_uplift": actual_uplift(mask, Y_test, W_test),
                "dominant_shap_feature": top_feat,
                "mean_dominant_shap": mean_top_shap,
            }
        )
    decile_df = pd.DataFrame(decile_rows)
    decile_df.to_csv(ROOT / "results" / "decile_analysis.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()
    ax1.bar(decile_df["decile"], decile_df["actual_uplift"], alpha=0.6, color="steelblue", label="Actual uplift")
    ax2.plot(decile_df["decile"], decile_df["mean_predicted_uplift"], "o-", color="darkorange", label="Mean pred. uplift")
    ax1.set_xlabel("Decile by M1 uplift score (1=low)")
    ax1.set_ylabel("Actual uplift (Y|W=1) - (Y|W=0)")
    ax2.set_ylabel("Mean predicted uplift")
    ax1.set_title("Deciles: predicted vs actual uplift (M1)")
    ax1.grid(alpha=0.3)
    fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88), fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "decile_uplift_analysis.png", dpi=150)
    plt.close()

    decile_response = pd.qcut(response_score, 10, labels=False, duplicates="drop")
    top_u = decile_labels == decile_labels.max()
    top_r = decile_response == decile_response.max()

    seg = {
        "top_uplift_decile_n": int(top_u.sum()),
        "top_uplift_actual_uplift": actual_uplift(top_u, Y_test, W_test),
        "top_response_decile_n": int(top_r.sum()),
        "top_response_actual_uplift": actual_uplift(top_r, Y_test, W_test),
    }

    # --- Case study: top vs bottom uplift decile SHAP profiles ---
    print("Segment SHAP profiles...")
    bottom_u = decile_labels == decile_labels.min()
    top_u_mask = decile_labels == decile_labels.max()

    def mean_shap_profile(mask: np.ndarray, min_n: int = 30) -> dict | None:
        in_shap = [i for i in np.where(mask)[0] if i in shap_index_set]
        if len(in_shap) < min_n:
            return None
        pos = [shap_subset.index.get_loc(i) for i in in_shap]
        prof = np.abs(shap_uplift_m1[pos]).mean(axis=0)
        top3 = np.argsort(prof)[::-1][:3]
        return {
            "n": int(len(in_shap)),
            "top3_features": [FEATURES[i] for i in top3],
            "top3_values": [round(float(prof[i]), 4) for i in top3],
        }

    segment_profiles = {
        "bottom_uplift_decile": mean_shap_profile(bottom_u),
        "top_uplift_decile": mean_shap_profile(top_u_mask),
    }

    if segment_profiles["bottom_uplift_decile"] and segment_profiles["top_uplift_decile"]:
        lo = segment_profiles["bottom_uplift_decile"]
        hi = segment_profiles["top_uplift_decile"]
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(3)
        w = 0.35
        ax.bar(x - w / 2, lo["top3_values"], width=w, label="Bottom uplift decile")
        ax.bar(x + w / 2, hi["top3_values"], width=w, label="Top uplift decile")
        ax.set_xticks(x)
        ax.set_xticklabels(hi["top3_features"])
        ax.set_ylabel("mean |SHAP| uplift (M1)")
        ax.set_title("SHAP profiles: low vs high uplift decile (M1)")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "segment_shap_profiles.png", dpi=150)
        plt.close()

    # --- Partial dependence for top feature (f9) on M1 uplift ---
    print("Partial dependence...")
    top_feat = importance.iloc[0]["feature"]
    grid = np.linspace(X_test[:, FEATURES.index(top_feat)].min(), X_test[:, FEATURES.index(top_feat)].max(), 25)
    pd_vals = []
    for v in grid:
        X_tmp = X_test.copy()
        X_tmp[:, FEATURES.index(top_feat)] = v
        pd_vals.append(float(m1.predict(X_tmp).mean()))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(grid, pd_vals, "b-", linewidth=2)
    ax.set_xlabel(top_feat)
    ax.set_ylabel("Mean predicted uplift (M1)")
    ax.set_title(f"Partial dependence: {top_feat} on uplift score")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pd_uplift_top_feature.png", dpi=150)
    plt.close()

    # --- LIME on M1 uplift (local, model-agnostic check) ---
    print("LIME explanations...")
    lime_background = shap_subset.sample(n=min(LIME_SAMPLES, len(shap_subset)), random_state=RANDOM_STATE)

    def predict_uplift(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            return m1.predict(arr.reshape(1, -1))
        return m1.predict(arr)

    lime_explainer = LimeTabularExplainer(
        lime_background.values,
        feature_names=FEATURES,
        mode="regression",
        random_state=RANDOM_STATE,
    )
    local_idx = int(np.argmax(uplift_m1))
    lime_exp = lime_explainer.explain_instance(
        X_test[local_idx],
        predict_uplift,
        num_features=LIME_FEATURES,
    )
    lime_pairs = sorted(lime_exp.as_list(), key=lambda t: abs(t[1]), reverse=True)
    lime_top = [{"feature": f, "weight": round(v, 4)} for f, v in lime_pairs[:LIME_FEATURES]]

    fig = lime_exp.as_pyplot_figure()
    plt.title("LIME local explanation (M1 uplift, max score)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "lime_local_m1.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Waterfall SHAP uplift + response for same index ---
    local_idx = int(np.argmax(uplift_m1))
    if local_idx in shap_subset.index:
        shap_row = int(shap_subset.index.get_loc(local_idx))
    else:
        shap_row = 0

    try:
        base_t = explainer_trmnt.expected_value
        base_c = explainer_ctrl.expected_value
        if isinstance(base_t, list):
            base_t = base_t[1]
        if isinstance(base_c, list):
            base_c = base_c[1]
        exp = shap.Explanation(
            values=shap_uplift_m1[shap_row],
            base_values=base_t - base_c,
            data=shap_subset.iloc[shap_row].values,
            feature_names=FEATURES,
        )
        shap.plots.waterfall(exp, show=False, max_display=8)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "shap_waterfall_local.png", dpi=150, bbox_inches="tight")
        plt.close()
    except Exception as exc:
        print("Uplift waterfall skipped:", exc)

    try:
        exp_r = shap.Explanation(
            values=shap_response[shap_row],
            base_values=explainer_response.expected_value[1]
            if isinstance(explainer_response.expected_value, list)
            else explainer_response.expected_value,
            data=shap_subset.iloc[shap_row].values,
            feature_names=FEATURES,
        )
        shap.plots.waterfall(exp_r, show=False, max_display=8)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "shap_waterfall_response.png", dpi=150, bbox_inches="tight")
        plt.close()
    except Exception as exc:
        print("Response waterfall skipped:", exc)

    black_box_xai_map = [
        {
            "model": "M1 T-Learner (XGBoost x2)",
            "black_box": True,
            "xai_method": "TreeSHAP(tau_hat), LIME, PD",
            "purpose": "Объяснить uplift-скор чёрного ящика; обосновать таргетинг",
            "applied": True,
        },
        {
            "model": "M2 Class transformation (XGBoost)",
            "black_box": True,
            "xai_method": "TreeSHAP(P(Z=1|X))",
            "purpose": "Интерпретация скора преобразования класса",
            "applied": True,
        },
        {
            "model": "M3 Uplift-дерево",
            "black_box": False,
            "xai_method": "Правила листьев (внутренняя интерпретируемость)",
            "purpose": "Эталон сегментов; сверка с SHAP M1",
            "applied": True,
        },
        {
            "model": "Response baseline (XGBoost)",
            "black_box": True,
            "xai_method": "TreeSHAP(P(Y=1|X))",
            "purpose": "Показать ловушку: важность отклика ≠ uplift",
            "applied": True,
        },
    ]

    results = {
        "dataset": "Criteo Uplift v2.1",
        "sample_path": str(SAMPLE_PATH),
        "stats": stats,
        "metrics": metrics,
        "spearman": {
            "M1_vs_M2": {"rho": round(float(spearman_m1_m2), 4), "p": round(float(p_m1_m2), 6)},
            "M1_vs_M3": {"rho": round(float(spearman_m1_m3), 4), "p": round(float(p_m1_m3), 6)},
            "M1_uplift_vs_Response": {
                "rho": round(float(spearman_uplift_response), 4),
                "p": round(float(p_uplift_response), 6),
            },
        },
        "top_features_m1": importance.head(10)[["feature", "M1_SHAP_uplift"]]
        .rename(columns={"M1_SHAP_uplift": "M1_SHAP"})
        .round(6)
        .to_dict("records"),
        "top_features_response": importance.head(10)[["feature", "Response_SHAP"]]
        .round(6)
        .to_dict("records"),
        "segment_analysis": seg,
        "decile_analysis": decile_rows,
        "segment_shap_profiles": segment_profiles,
        "lime_local_max_uplift": lime_top,
        "pd_top_feature": top_feat,
        "black_box_xai_map": black_box_xai_map,
        "tree_rules_excerpt": tree_rules[:1200],
        "hypotheses": {
            "H1_M1_M3_spearman_positive": bool(spearman_m1_m3 > 0),
            "H2_top_uplift_vs_response_differ": seg["top_uplift_actual_uplift"]
            != seg["top_response_actual_uplift"],
            "H3_uplift_response_shap_differ": bool(spearman_uplift_response < 0.99),
        },
    }

    (ROOT / "results" / "uplift_tree_rules.txt").write_text(tree_rules, encoding="utf-8")
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    importance.to_csv(ROOT / "results" / "feature_importance.csv", index=False)
    print("Results saved to", RESULTS_PATH)
    print("Done. Results:", RESULTS_PATH)


if __name__ == "__main__":
    main()
