"""Pemetaan nama teknikal 102 ciri sensor UCI kepada label kejuruteraan mesra pengguna (Bahasa Melayu)."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd

SENSOR_INFO = {
    "PS1": ("Tekanan Saluran 1", "bar"),
    "PS2": ("Tekanan Saluran 2", "bar"),
    "PS3": ("Tekanan Saluran 3", "bar"),
    "PS4": ("Tekanan Saluran 4", "bar"),
    "PS5": ("Tekanan Saluran 5", "bar"),
    "PS6": ("Tekanan Saluran 6", "bar"),
    "EPS1": ("Kuasa Motor", "W"),
    "FS1": ("Aliran Isipadu 1", "L/min"),
    "FS2": ("Aliran Isipadu 2", "L/min"),
    "TS1": ("Suhu Saluran 1", "°C"),
    "TS2": ("Suhu Saluran 2", "°C"),
    "TS3": ("Suhu Saluran 3", "°C"),
    "TS4": ("Suhu Saluran 4", "°C"),
    "VS1": ("Getaran", "mm/s"),
    "CE": ("Kecekapan Penyejukan", "%"),
    "CP": ("Kuasa Penyejukan", "kW"),
    "SE": ("Faktor Kecekapan", "%"),
}

STAT_LABELS = {
    "mean": "Purata",
    "median": "Median",
    "min": "Min",
    "max": "Maks",
    "std": "Sisihan Piawai",
    "rms": "RMS",
}


def parse_feature_name(feature_name: str) -> Tuple[str, str, str]:
    """Memecahkan nama ciri seperti 'FS1_median' kepada (nama_sensor_ms, nama_stat_ms, unit)."""
    parts = feature_name.split("_", 1)
    if len(parts) == 2 and parts[0] in SENSOR_INFO:
        sensor_ms, unit = SENSOR_INFO[parts[0]]
        stat_ms = STAT_LABELS.get(parts[1], parts[1])
        return sensor_ms, stat_ms, unit
    return feature_name, "", ""


def format_chart_label(feature_name: str) -> str:
    """Label ringkas dan jelas untuk paksi-Y graf SHAP, cth: 'Aliran Isipadu 1 · Median (FS1_median)'."""
    sensor_ms, stat_ms, _ = parse_feature_name(feature_name)
    if stat_ms:
        return f"{sensor_ms} · {stat_ms} ({feature_name})"
    return feature_name


def format_value_with_unit(feature_name: str, value: float) -> str:
    """Memformat nilai bacaan ciri berserta unit fizikalnya."""
    _, _, unit = parse_feature_name(feature_name)
    val_str = f"{value:.2f}"
    return f"{val_str} {unit}".strip()


def build_local_shap_summary_ms(
    top_contributions: pd.DataFrame,
    condition_description_ms: str,
) -> str:
    """Menjana ringkasan Bahasa Melayu mudah faham bagi 3 ciri paling berpengaruh pada rekod semasa."""
    if top_contributions is None or top_contributions.empty:
        return "Tiada maklumat sumbangan ciri setempat untuk diringkaskan."

    top3 = top_contributions.head(3)
    pos_items: List[str] = []
    neg_items: List[str] = []

    for _, row in top3.iterrows():
        feat = str(row["Ciri"])
        val = float(row["Nilai_Input"])
        shap_val = float(row["Nilai_SHAP"])
        sensor_ms, stat_ms, _ = parse_feature_name(feat)
        val_txt = format_value_with_unit(feat, val)
        desc = f"**{sensor_ms} ({stat_ms}, `{feat}` = {val_txt})**"
        if shap_val >= 0:
            pos_items.append(desc)
        else:
            neg_items.append(desc)

    parts: List[str] = []
    if pos_items:
        joined = ", ".join(pos_items[:-1]) + (f" dan {pos_items[-1]}" if len(pos_items) > 1 else pos_items[0])
        parts.append(
            f"Bagi rekod kitaran ini, ramalan **{condition_description_ms}** paling kuat disokong oleh {joined}."
        )
    if neg_items:
        joined = ", ".join(neg_items[:-1]) + (f" dan {neg_items[-1]}" if len(neg_items) > 1 else neg_items[0])
        parts.append(f"Sebaliknya, {joined} sedikit menolak skor daripada kelas ini.")

    parts.append(
        "Nilai ini menunjukkan bagaimana model menilai bacaan sensor bagi rekod ini, bukan pengesahan punca fizikal kerosakan."
    )
    return " ".join(parts)


def build_global_shap_summary_ms(
    global_summary_df: pd.DataFrame,
    component_display_ms: str,
) -> str:
    """Menjana ringkasan Bahasa Melayu mudah faham bagi 3 ciri paling dominan secara global."""
    if global_summary_df is None or global_summary_df.empty:
        return "Tiada maklumat kepentingan ciri global untuk diringkaskan."

    top3 = global_summary_df.head(3)
    items: List[str] = []
    for _, row in top3.iterrows():
        feat = str(row["feature"])
        sensor_ms, stat_ms, _ = parse_feature_name(feat)
        items.append(f"**{sensor_ms} ({stat_ms}, `{feat}`)**")

    joined = ", ".join(items[:-1]) + (f" dan {items[-1]}" if len(items) > 1 else items[0])
    return (
        f"Secara keseluruhan merentas semua kitaran latihan bagi komponen **{component_display_ms}**, "
        f"model paling kerap merujuk kepada {joined} untuk membezakan tahap keadaan komponen."
    )


def extract_key_sensor_snapshot(raw_features_df: pd.DataFrame) -> pd.DataFrame:
    """Menyediakan jadual ringkas 6 bacaan fizikal utama kitaran semasa untuk semakan silang jurutera."""
    key_cols = [
        ("PS1_mean", "Tekanan Utama (PS1)", "bar"),
        ("FS1_mean", "Aliran Isipadu (FS1)", "L/min"),
        ("TS1_mean", "Suhu Bendalir (TS1)", "°C"),
        ("EPS1_mean", "Kuasa Motor (EPS1)", "W"),
        ("VS1_mean", "Getaran (VS1)", "mm/s"),
        ("SE_mean", "Faktor Kecekapan (SE)", "%"),
    ]
    rows = []
    for col, label, unit in key_cols:
        if col in raw_features_df.columns:
            val = float(raw_features_df[col].iloc[0])
            rows.append({"Parameter Sensor": label, "Purata Kitaran": f"{val:.2f} {unit}"})
    return pd.DataFrame(rows)
