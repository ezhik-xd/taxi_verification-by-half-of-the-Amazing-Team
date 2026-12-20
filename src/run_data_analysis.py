
#Этап 5 (Data Analyst): важность признаков и SHAP для лучшей модели
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier

try:
    from .common import (
        RANDOM_STATE,
        add_features,
        clean_data,
        load_raw_data,
        resolve_data_path,
        split_data,
    )
except ImportError:
    from common import (
        RANDOM_STATE,
        add_features,
        clean_data,
        load_raw_data,
        resolve_data_path,
        split_data,
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    figures_dir = root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "ml_engineer_summary.json"
    best_model_name = "Random Forest"
    model_rel_path = "models/best_model.joblib"
    if summary_path.is_file():
        st4 = json.loads(summary_path.read_text(encoding="utf-8")).get("stage_4_ensembles", {})
        best_model_name = st4.get("best_model", best_model_name)
        model_rel_path = st4.get("best_model_path", model_rel_path)

    best_model_path = root / model_rel_path
    if not best_model_path.is_file():
        raise FileNotFoundError(f"Не найдена сохранённая модель: {best_model_path}")

    pipe = joblib.load(best_model_path)
    preprocessor = pipe.named_steps["preprocessor"]
    estimator = pipe.named_steps["model"]

    if not isinstance(estimator, RandomForestClassifier):
        raise TypeError(
            f"Ожидался RandomForestClassifier для TreeExplainer, получено: {type(estimator).__name__}"
        )

    df = add_features(clean_data(load_raw_data(resolve_data_path(root))))
    _, X_test, _, _ = split_data(df, random_state=RANDOM_STATE)

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    importances = np.asarray(estimator.feature_importances_, dtype=float)

    fi_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False, ignore_index=True)
    )
    fi_df.to_csv(results_dir / "rf_feature_importance.csv", index=False)

    top_n = min(15, len(fi_df))
    top_fi = fi_df.head(top_n).iloc[::-1]

    plt.figure(figsize=(9.5, 6))
    ax = sns.barplot(data=top_fi, x="importance", y="feature", hue="feature", palette="viridis", legend=False)
    ax.bar_label(ax.containers[0], fmt="%.4f", padding=3, fontsize=8)
    plt.title(f"Топ-{top_n} признаков по важности — {best_model_name}")
    plt.xlabel("Важность (feature_importances_)")
    plt.ylabel("Признак")
    plt.tight_layout()
    plt.savefig(figures_dir / "09_rf_feature_importance_top15.png", dpi=160, bbox_inches="tight")
    plt.close()

    X_test_prepared = np.asarray(preprocessor.transform(X_test), dtype=float)
    sample_size = min(1000, len(X_test_prepared))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_test_prepared), size=sample_size, replace=False)
    X_shap = X_test_prepared[idx]

    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_shap)

    if isinstance(shap_values, list):
        shap_class1 = np.asarray(shap_values[1])
    else:
        arr = np.asarray(shap_values)
        shap_class1 = arr[:, :, 1] if arr.ndim == 3 else arr

    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(
        shap_class1,
        features=X_shap,
        feature_names=feature_names,
        show=False,
        max_display=15,
    )
    plt.title(f"SHAP summary plot (класс 1: поездка состоялась) — {best_model_name}")
    plt.tight_layout()
    plt.savefig(figures_dir / "10_rf_shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()

    shap_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.abs(shap_class1).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    )
    shap_df.to_csv(results_dir / "rf_shap_importance.csv", index=False)
    print(fi_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
