"""Lapisan Pemprosesan Data dan Diagnosis Model (Inference Layer)."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd


def load_component_artifacts(artifact_dir: str) -> Tuple[Any, Dict[str, Any], Optional[Any]]:
    """Memuatkan model.joblib, metadata.json dan scaler.joblib (jika diperlukan)."""
    meta_path = os.path.join(artifact_dir, "metadata.json")
    model_path = os.path.join(artifact_dir, "model.joblib")
    scaler_path = os.path.join(artifact_dir, "scaler.joblib")

    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Fail metadata.json tidak ditemui di {meta_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Fail model.joblib tidak ditemui di {model_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model = joblib.load(model_path)

    scaler = None
    if metadata.get("requires_scaling", False):
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Fail scaler.joblib diperlukan tetapi tidak ditemui di {scaler_path}")
        scaler = joblib.load(scaler_path)

    return model, metadata, scaler


def prepare_features_for_model(
    raw_features_df: pd.DataFrame,
    metadata: Dict[str, Any],
    scaler: Optional[Any] = None,
) -> pd.DataFrame:
    """Menyusun 102 ciri mengikut feature_order dan menggunakan scaler.joblib bagi Logistic Regression."""
    feature_order = metadata["feature_order"]
    ordered_df = raw_features_df[feature_order].astype(float).copy()

    if metadata.get("requires_scaling", False) and scaler is not None:
        scaled_arr = scaler.transform(ordered_df)
        return pd.DataFrame(scaled_arr, columns=feature_order, index=ordered_df.index)
    return ordered_df


def run_diagnosis(
    model: Any,
    metadata: Dict[str, Any],
    prepared_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Menjalankan inferens model dan merekodkan masa inferens secara berasingan."""
    t0 = time.perf_counter()
    pred_idx = int(model.predict(prepared_df)[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        proba_arr = model.predict_proba(prepared_df)[0]
        probabilities = [float(p) for p in proba_arr]
    inference_time_s = time.perf_counter() - t0

    label_info = metadata["label_mapping"].get(str(pred_idx), {})
    original_label = label_info.get("original_label", pred_idx)
    condition_ms = label_info.get("description_ms", f"Kelas {pred_idx}")

    prob_dict = {}
    if probabilities is not None:
        for idx, prob in enumerate(probabilities):
            info = metadata["label_mapping"].get(str(idx), {})
            lbl = info.get("original_label", idx)
            desc = info.get("description_ms", f"Kelas {idx}")
            prob_dict[f"{lbl} — {desc}"] = prob

    return {
        "component_name": metadata["component_name"],
        "component_display_ms": metadata.get("component_display_ms", metadata["component_name"]),
        "selected_algorithm": metadata["selected_algorithm"],
        "predicted_class_index": pred_idx,
        "original_label": original_label,
        "condition_description_ms": condition_ms,
        "probabilities": prob_dict,
        "max_probability": max(probabilities) if probabilities else None,
        "inference_time_s": inference_time_s,
    }
