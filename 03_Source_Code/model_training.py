"""Machine learning training, evaluation, and clustering pipeline."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    r2_score, mean_absolute_error, root_mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, silhouette_score,
)

from data_preprocessing import (
    PROJECT_ROOT,
    CLEANED_DATASET_PATH,
    get_motive_columns,
    run_preprocessing,
    engineer_features,
    build_longitudinal_panel,
)

VIZ_DIR = PROJECT_ROOT / "04_Visualizations"
RESULTS_DIR = PROJECT_ROOT / "05_Model_Results"

REG_FEATURES = [
    "curr_Fraud", "curr_Extortion", "curr_Sexual Exploitation",
    "curr_Personal Revenge", "curr_Causing Disrepute", "curr_Others",
    "curr_Financial_Crime_Count", "curr_Harassment_Exploitation_Count",
    "curr_Motive_Diversity", "curr_Fraud_Share", "Period_t", "curr_Total",
]
CLS_FEATURES = [col for col in REG_FEATURES if col != "curr_Total"]


def run_ml_pipeline(structured_df: pd.DataFrame | None = None) -> dict:
    """Train regression, classification, and clustering models and save metrics & plots."""
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.dpi"] = 120

    if structured_df is None:
        if CLEANED_DATASET_PATH.exists():
            structured_df = pd.read_csv(CLEANED_DATASET_PATH)
        else:
            structured_df = run_preprocessing()

    motive_cols = get_motive_columns(structured_df)
    state_ut_df = structured_df[structured_df["Entity_Type"].isin(["State", "UT"])].copy()
    fe_df = engineer_features(state_ut_df, motive_cols)
    panel_df = build_longitudinal_panel(fe_df, motive_cols)

    train_mask = panel_df["Period_t"] < 3
    test_mask = panel_df["Period_t"] == 3

    X_reg_train, X_reg_test = panel_df.loc[train_mask, REG_FEATURES], panel_df.loc[test_mask, REG_FEATURES]
    y_reg_train, y_reg_test = panel_df.loc[train_mask, "next_Total"], panel_df.loc[test_mask, "next_Total"]

    reg_models = {
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Ridge Regression (alpha=10)": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    metric_rows = []
    reg_preds = {}

    for name, model in reg_models.items():
        model.fit(X_reg_train, y_reg_train)
        pred = model.predict(X_reg_test)
        reg_preds[name] = pred
        cv_r2 = cross_val_score(model, panel_df[REG_FEATURES], panel_df["next_Total"], cv=kf, scoring="r2")
        metric_rows.append({
            "Task": "Regression",
            "Model": name,
            "Primary_Score_Name": "Test_R2",
            "Primary_Score": round(float(r2_score(y_reg_test, pred)), 4),
            "Secondary_Metrics": (
                f"RMSE={root_mean_squared_error(y_reg_test, pred):.2f}; "
                f"MAE={mean_absolute_error(y_reg_test, pred):.2f}; "
                f"CV_R2={cv_r2.mean():.4f}+/-{cv_r2.std():.4f}"
            ),
        })

    # Classification (without curr_Total)
    X_cls_train, X_cls_test = panel_df.loc[train_mask, CLS_FEATURES], panel_df.loc[test_mask, CLS_FEATURES]
    y_cls_train, y_cls_test = panel_df.loc[train_mask, "next_High_Risk"], panel_df.loc[test_mask, "next_High_Risk"]

    cls_models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=42))]),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42),
    }

    cls_preds = {}
    cls_probs = {}
    for name, clf in cls_models.items():
        clf.fit(X_cls_train, y_cls_train)
        pred = clf.predict(X_cls_test)
        prob = clf.predict_proba(X_cls_test)[:, 1]
        cls_preds[name] = pred
        cls_probs[name] = prob
        metric_rows.append({
            "Task": "Classification",
            "Model": name,
            "Primary_Score_Name": "Test_Accuracy",
            "Primary_Score": round(float(accuracy_score(y_cls_test, pred)), 4),
            "Secondary_Metrics": (
                f"Precision={precision_score(y_cls_test, pred):.4f}; "
                f"Recall={recall_score(y_cls_test, pred):.4f}; "
                f"F1={f1_score(y_cls_test, pred):.4f}; "
                f"ROC_AUC={roc_auc_score(y_cls_test, prob):.4f}"
            ),
        })

    # Clustering on Period 4 Active States/UTs
    p4_active = fe_df[(fe_df["Period"] == 4) & (fe_df["Total"] > 0)].copy().reset_index(drop=True)
    cluster_cols = ["Fraud_Share", "Harassment_Share", "Others_Share", "Log_Total"]
    X_clust = StandardScaler().fit_transform(p4_active[cluster_cols])

    sil_scores = {}
    for k in range(2, 7):
        lbls = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(X_clust)
        sil_scores[k] = float(silhouette_score(X_clust, lbls))
    best_k = max(sil_scores, key=sil_scores.get)

    kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=42)
    p4_active["Cluster"] = kmeans.fit_predict(X_clust)
    metric_rows.append({
        "Task": "Clustering",
        "Model": f"K-Means (k={best_k})",
        "Primary_Score_Name": "Silhouette_Score",
        "Primary_Score": round(sil_scores[best_k], 4),
        "Secondary_Metrics": f"All_k_silhouettes={ {k: round(v, 4) for k, v in sil_scores.items()} }",
    })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_path = RESULTS_DIR / "evaluation_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Save text summary
    summary_lines = [
        "CYBERCRIME TREND ANALYSIS & PREDICTION - MODEL RESULTS SUMMARY",
        "=" * 64,
        f"Longitudinal Transitions: {len(panel_df)} (Train: {train_mask.sum()}, Test P3->P4: {test_mask.sum()})",
        "",
        "1. EVALUATION METRICS TABLE",
        metrics_df.to_string(index=False),
        "",
        "2. PERIOD 4 STATE/UT CLUSTER ASSIGNMENTS",
    ]
    for cid, grp in p4_active.groupby("Cluster"):
        ents = ", ".join(grp.sort_values("Total", ascending=False)["Entity_Clean"].tolist())
        summary_lines.append(
            f"Cluster {cid} (n={len(grp)}, mean Total={grp['Total'].mean():.1f}, "
            f"mean Fraud_Share={grp['Fraud_Share'].mean():.3f}): {ents}"
        )

    results_txt_path = RESULTS_DIR / "model_results.txt"
    results_txt_path.write_text("\n".join(summary_lines), encoding="utf-8")

    # Save Evaluation Plots in 04_Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    rf_pred = reg_preds["Random Forest Regressor"]
    lr_pred = reg_preds["Linear Regression"]
    axes[0].scatter(y_reg_test, rf_pred, label=f"Random Forest (R2={r2_score(y_reg_test, rf_pred):.3f})", color="#1f77b4", s=70)
    axes[0].scatter(y_reg_test, lr_pred, label=f"Linear Reg (R2={r2_score(y_reg_test, lr_pred):.3f})", color="#d62728", marker="x", s=65)
    max_val = max(y_reg_test.max(), rf_pred.max()) * 1.05
    axes[0].plot([0, max_val], [0, max_val], "k--", lw=1.2, label="Ideal (y=x)")
    axes[0].set_title("Regression: Actual vs Predicted (P3 -> P4)", fontweight="bold")
    axes[0].set_xlabel("Actual Period 4 Total")
    axes[0].set_ylabel("Predicted Period 4 Total")
    axes[0].legend()

    imp = pd.Series(reg_models["Random Forest Regressor"].feature_importances_, index=REG_FEATURES).sort_values()
    imp.plot(kind="barh", ax=axes[1], color="#2ca02c")
    axes[1].set_title("Random Forest Feature Importances", fontweight="bold")
    axes[1].set_xlabel("Relative Importance")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "regression_evaluation.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    cm = confusion_matrix(y_cls_test, cls_preds["Random Forest Classifier"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Low/Mod (<200)", "High (>=200)"],
                yticklabels=["Low/Mod (<200)", "High (>=200)"])
    axes[0].set_title("Confusion Matrix (RF Classifier)", fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    for name, prob in cls_probs.items():
        fpr, tpr, _ = roc_curve(y_cls_test, prob)
        axes[1].plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc_score(y_cls_test, prob):.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_title("ROC Curve - High-Risk Classification", fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=8.5)

    coords = PCA(n_components=2, random_state=42).fit_transform(X_clust)
    p4_active["PCA1"] = coords[:, 0]
    p4_active["PCA2"] = coords[:, 1]
    sns.scatterplot(data=p4_active, x="PCA1", y="PCA2", hue="Cluster", palette="tab10", s=85, ax=axes[2])
    for _, r in p4_active.nlargest(6, "Total").iterrows():
        axes[2].text(r["PCA1"] + 0.08, r["PCA2"] + 0.05, r["Entity_Clean"], fontsize=8)
    axes[2].set_title(f"K-Means Clusters (k={best_k}, Sil={sil_scores[best_k]:.3f})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "classification_clustering_evaluation.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved summary -> {results_txt_path}")
    return {"metrics": metrics_df, "panel": panel_df, "clusters": p4_active}


if __name__ == "__main__":
    run_ml_pipeline()
