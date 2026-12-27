"""Lapisan Penerangan Model Berasaskan SHAP (Explainability Layer)."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd


def load_global_shap_summary(artifact_dir: str) -> Dict[str, Any]:
    """Memuatkan fail shap_global_summary.joblib yang telah diprakira."""
    path = os.path.join(artifact_dir, "shap_global_summary.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fail shap_global_summary.joblib tidak ditemui di {path}")
    return joblib.load(path)


def create_shap_explainer(model: Any, metadata: Dict[str, Any], artifact_dir: str) -> Any:
    """Membina objek penerang SHAP (TreeExplainer atau LinearExplainer)."""
    import shap

    explainer_type = metadata.get("shap_config", {}).get("explainer_type", "TreeExplainer")
    if explainer_type == "LinearExplainer":
        bg_path = os.path.join(artifact_dir, "shap_background.csv")
        if not os.path.exists(bg_path):
            raise FileNotFoundError(f"Fail shap_background.csv diperlukan untuk LinearExplainer di {bg_path}")
        bg_df = pd.read_csv(bg_path)
        return shap.LinearExplainer(model, bg_df)
    return shap.TreeExplainer(model)


def _normalize_local_shap(
    shap_values: Any,
    n_features: int,
    n_classes: int,
    target_class_idx: int,
) -> np.ndarray:
    """Mengekstrak vektor 1D SHAP bagi satu rekod dan kelas sasaran."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[target_class_idx])[0].ravel()

    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        if arr.shape[0] == 1 and arr.shape[1] == n_features and arr.shape[2] == n_classes:
            return arr[0, :, target_class_idx].ravel()
        if arr.shape[0] == n_classes and arr.shape[1] == 1 and arr.shape[2] == n_features:
            return arr[target_class_idx, 0, :].ravel()
    if arr.ndim == 2:
        if arr.shape == (1, n_features):
            return arr[0].ravel()
        if arr.shape == (n_features, n_classes):
            return arr[:, target_class_idx].ravel()
    raise ValueError(f"Bentuk tatasusunan SHAP tidak disokong: {arr.shape}")


def compute_local_shap(
    explainer: Any,
    prepared_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    predicted_class_idx: int,
    metadata: Dict[str, Any],
    top_k: int = 10,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Menjana penerangan SHAP setempat dan merekodkan masa penjanaan secara berasingan.
    Jika berlaku ralat, memulangkan (None, mesej_ralat) supaya hasil diagnosis tetap dikekalkan.
    """
    try:
        n_features = len(metadata["feature_order"])
        n_classes = len(metadata["label_mapping"])

        t0 = time.perf_counter()
        raw_shap = explainer.shap_values(prepared_df)
        shap_time_s = time.perf_counter() - t0

        local_vals = _normalize_local_shap(raw_shap, n_features, n_classes, predicted_class_idx)

        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(np.asarray(base_val).ravel()[predicted_class_idx])
        else:
            base_val = float(base_val)

        contrib_df = pd.DataFrame(
            {
                "Ciri": metadata["feature_order"],
                "Nilai_Input": [float(raw_df[c].iloc[0]) for c in metadata["feature_order"]],
                "Nilai_SHAP": local_vals,
                "Abs_SHAP": np.abs(local_vals),
            }
        ).sort_values(by="Abs_SHAP", ascending=False)

        return (
            {
                "top_contributions": contrib_df.head(top_k).reset_index(drop=True),
                "all_shap_values": local_vals,
                "base_value": base_val,
                "shap_time_s": shap_time_s,
                "output_scale": metadata.get("shap_config", {}).get("output_scale", "output model"),
                "explainer_type": metadata.get("shap_config", {}).get("explainer_type", "TreeExplainer"),
            },
            None,
        )
    except Exception as exc:
        return None, f"Penjanaan penerangan SHAP gagal: {exc}"
