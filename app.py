"""
Aplikasi Papan Pemuka Streamlit (Zon A hingga Zon E)
Sistem Sokongan Keputusan Penyelenggaraan Ramalan bagi Diagnosis Keadaan
Komponen Sistem Hidraulik Menggunakan Pembelajaran Mesin dan XAI (SHAP).
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.explainability import (
    compute_local_shap,
    create_shap_explainer,
    load_global_shap_summary,
)
from src.feature_labels import (
    build_global_shap_summary_ms,
    build_local_shap_summary_ms,
    extract_key_sensor_snapshot,
    format_chart_label,
)
from src.inference import (
    load_component_artifacts,
    prepare_features_for_model,
    run_diagnosis,
)
from src.knowledge_base import load_knowledge_base, lookup_action_rule
from src.validation import validate_uploaded_csv

# ---------------------------------------------------------------------------
# Konfigurasi Halaman & Laluan Projek
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Sistem Sokongan Keputusan Penyelenggaraan Hidraulik",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_ROOT = os.path.join(BASE_DIR, "artifacts")
DATA_ROOT = os.path.join(BASE_DIR, "data")
UCI_FEATURES_PATH = os.path.join(DATA_ROOT, "features_uci.csv")
RULES_KB_PATH = os.path.join(DATA_ROOT, "rules_kb.json")

COMPONENTS = {
    "pump": "Pam",
    "cooler": "Penyejuk",
    "valve": "Injap",
    "accumulator": "Akumulator",
}

NORMAL_LABELS = {"pump": "0", "cooler": "100", "valve": "100", "accumulator": "130"}
CRITICAL_LABELS = {"pump": "2", "cooler": "3", "valve": "73", "accumulator": "90"}


# ---------------------------------------------------------------------------
# Mekanisme Caching Streamlit
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuatkan model dan penerang SHAP...")
def get_cached_model_bundle(component_key: str):
    comp_dir = os.path.join(ARTIFACTS_ROOT, component_key)
    model, metadata, scaler = load_component_artifacts(comp_dir)
    explainer = create_shap_explainer(model, metadata, comp_dir)
    return model, metadata, scaler, explainer


@st.cache_data(show_spinner="Memuatkan jadual ciri UCI...")
def get_cached_uci_features(path: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner="Memuatkan ringkasan SHAP global...")
def get_cached_global_shap(component_key: str) -> Dict[str, Any]:
    comp_dir = os.path.join(ARTIFACTS_ROOT, component_key)
    return load_global_shap_summary(comp_dir)


@st.cache_data(show_spinner="Memuatkan pangkalan pengetahuan...")
def get_cached_kb(path: str):
    return load_knowledge_base(path)


def is_component_ready(component_key: str) -> bool:
    comp_dir = os.path.join(ARTIFACTS_ROOT, component_key)
    return os.path.exists(os.path.join(comp_dir, "model.joblib")) and os.path.exists(
        os.path.join(comp_dir, "metadata.json")
    )


def get_semantic_style(component_name: str, original_label: Any) -> Dict[str, str]:
    """
    Memulangkan warna semantik mengikut keadaan komponen:
    - Positif / Normal / Optimum -> Hijau
    - Sederhana / Kemerosotan Awal -> Oren
    - Negatif / Kritikal / Serius -> Merah
    """
    comp = str(component_name).lower()
    lbl = str(original_label).strip()
    if lbl == NORMAL_LABELS.get(comp):
        return {
            "status_text": "Normal / Optimum",
            "color": "#15803D",
            "bar": "#16A34A",
            "bg": "#F0FDF4",
            "border": "#BBF7D0",
        }
    if lbl == CRITICAL_LABELS.get(comp):
        return {
            "status_text": "Kritikal / Serius",
            "color": "#B91C1C",
            "bar": "#DC2626",
            "bg": "#FEF2F2",
            "border": "#FECACA",
        }
    return {
        "status_text": "Amaran / Kemerosotan Awal",
        "color": "#C2410C",
        "bar": "#EA580C",
        "bg": "#FFF7ED",
        "border": "#FED7AA",
    }


def render_zone_header(zone_tag: str, title: str, subtitle: Optional[str] = None) -> None:
    """Memaparkan kepala zon yang jelas untuk membezakan tajuk zon daripada sub-tajuk dan kandungan."""
    sub_html = f'<div class="zone-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="zone-header-wrap">
            <div class="zone-header-top">
                <span class="zone-tag">{zone_tag}</span>
                <span class="zone-title">{title}</span>
            </div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_bars(component_name: str, probabilities: Dict[str, float]) -> None:
    """Memaparkan bar kebarangkalian sebaris dengan teks (Hijau=Normal, Oren=Sederhana, Merah=Kritikal; Hitam jika 0%)."""
    rows_html = []
    for label_text, prob in probabilities.items():
        orig_lbl = label_text.split("—")[0].strip().split("-")[0].strip()
        style = get_semantic_style(component_name, orig_lbl)
        pct = max(0.0, min(100.0, prob * 100.0))
        pct_color = "#1E293B" if pct <= 0.005 else style["color"]
        rows_html.append(
            f"""
            <div class="prob-row-inline">
                <span class="prob-label">{label_text}</span>
                <div class="prob-track">
                    <div class="prob-fill" style="width: {pct:.2f}%; background-color: {style['bar']};"></div>
                </div>
                <span class="prob-pct" style="color: {pct_color};">{pct:.2f}%</span>
            </div>
            """
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Gaya Kemas, Bersih & Profesional (Tema Light Konsisten)
# ---------------------------------------------------------------------------
PLOT_COLORS = {
    "text": "#1F2937",
    "grid": "#E5E7EB",
    "pos": "#DC2626",
    "neg": "#0F4C81",
    "global": "#0F4C81",
}

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.6rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Kepala Sistem Utama — Tegas, Jelas dan Profesional */
    .system-header {
        padding: 0.4rem 0 1.0rem 0;
        border-bottom: 2px solid #0F4C81;
        margin-bottom: 1.25rem;
    }
    .system-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #0F4C81;
        margin-bottom: 0.25rem;
    }
    .system-title {
        font-size: 1.95rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1.2;
        margin: 0;
    }
    .system-subtitle {
        font-size: 0.96rem;
        color: #475569;
        margin-top: 0.35rem;
    }

    /* Kad Asli Streamlit Berbucu Melengkung Halus + Bayang Timbul */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border-radius: 12px !important;
        border: 1px solid #E2E8F0 !important;
        padding: 6px 8px !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04), 0 8px 20px -6px rgba(15, 23, 42, 0.07) !important;
        transition: box-shadow 0.2s ease;
        height: 100%;
    }
    [data-testid="stHorizontalBlock"] {
        align-items: stretch !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div > [data-testid="stVerticalBlock"] {
        height: 100%;
    }
    .shap-summary-box {
        min-height: 78px;
        font-size: 0.92rem;
        line-height: 1.52;
        color: #1E293B;
        margin-bottom: 0.5rem;
    }
    .shap-caption-box {
        min-height: 40px;
        font-size: 0.83rem;
        color: #64748B;
        line-height: 1.42;
        margin-top: 0.35rem;
    }

    /* Kepala Setiap Zon (Membezakan Tajuk Zon dengan Sub-Tajuk) */
    .zone-header-wrap {
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.65rem;
        margin-bottom: 0.9rem;
    }
    .zone-header-top {
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
    }
    .zone-tag {
        background-color: #EFF6FF;
        color: #0F4C81;
        border: 1px solid #BFDBFE;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 2px 9px;
        border-radius: 6px;
    }
    .zone-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F172A;
    }
    .zone-sub {
        font-size: 0.89rem;
        color: #475569;
        margin-top: 0.32rem;
        line-height: 1.45;
    }

    /* Kad KPI Zon B — ketinggian seragam */
    .kpi-card-inner {
        min-height: 82px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.38rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
        margin-bottom: 0.25rem;
    }
    .kpi-meta {
        font-size: 0.86rem;
        color: #475569;
        line-height: 1.35;
    }

    /* Bar Kebarangkalian Sebaris dengan Teks */
    .prob-row-inline {
        display: grid;
        grid-template-columns: minmax(170px, 1.4fr) minmax(90px, 1.0fr) 64px;
        align-items: center;
        gap: 12px;
        margin-bottom: 0.68rem;
    }
    .prob-label {
        color: #1E293B;
        font-size: 0.89rem;
        font-weight: 500;
    }
    .prob-pct {
        font-size: 0.89rem;
        font-weight: 700;
        text-align: right;
        font-variant-numeric: tabular-nums;
    }
    .prob-track {
        width: 100%;
        height: 9px;
        background-color: #F1F5F9;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.25s ease;
    }

    /* Peringatan Bawah */
    .disclaimer-note {
        font-size: 0.87rem;
        color: #475569;
        padding-top: 0.75rem;
        margin-top: 0.75rem;
        border-top: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_matplotlib_axes(fig, ax):
    """Latar telus supaya graf SHAP menyatu kemas di dalam kad putih."""
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.tick_params(colors=PLOT_COLORS["text"], labelsize=8.8)
    ax.xaxis.label.set_color(PLOT_COLORS["text"])
    ax.yaxis.label.set_color(PLOT_COLORS["text"])
    ax.title.set_color(PLOT_COLORS["text"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PLOT_COLORS["grid"])
    ax.spines["bottom"].set_color(PLOT_COLORS["grid"])
    ax.grid(axis="x", linestyle="--", alpha=0.6, color=PLOT_COLORS["grid"])
    ax.set_axisbelow(True)


# Inisialisasi state sesi
if "diagnosis_state" not in st.session_state:
    st.session_state["diagnosis_state"] = None
if "last_error" not in st.session_state:
    st.session_state["last_error"] = None

# ---------------------------------------------------------------------------
# Kepala Sistem Utama
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="system-header">
        <div class="system-kicker">Predictive Maintenance Decision Support System</div>
        <h1 class="system-title">Sistem Sokongan Keputusan Penyelenggaraan Hidraulik</h1>
        <div class="system-subtitle">Diagnosis keadaan komponen sistem hidraulik berasaskan pembelajaran mesin, penerangan SHAP, dan pangkalan pengetahuan teknikal.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ===========================================================================
# ZON A: BAR KAWALAN INPUT
# ===========================================================================
uci_df = get_cached_uci_features(UCI_FEATURES_PATH)
label_to_key = {label: key for key, label in COMPONENTS.items()}

with st.container(border=True):
    render_zone_header(
        "Zon A",
        "Input Data & Pilihan Komponen",
        "Pilih komponen sasaran serta rekod kitaran UCI atau muat naik fail CSV 102 ciri statistik.",
    )

    c1, c2, c3, c4 = st.columns([1.25, 1.1, 1.25, 0.9], gap="medium", vertical_alignment="bottom")

    with c1:
        selected_label = st.segmented_control(
            "Komponen sasaran",
            options=list(label_to_key.keys()),
            default="Pam",
        )
        if not selected_label:
            selected_label = "Pam"
        selected_comp = label_to_key[selected_label]
        comp_ready = is_component_ready(selected_comp)

    with c2:
        input_mode = st.segmented_control(
            "Sumber input",
            options=["Rekod UCI", "Muat Naik CSV"],
            default="Rekod UCI",
        )
        if not input_mode:
            input_mode = "Rekod UCI"

    selected_cycle_id = None
    uploaded_file = None

    with c3:
        if input_mode == "Rekod UCI":
            if uci_df is not None:
                selected_cycle_id = st.selectbox(
                    "Indeks kitaran UCI (cycle_id)",
                    options=uci_df["cycle_id"].tolist(),
                    index=0,
                )
            else:
                st.warning("Fail features_uci.csv tidak ditemui.")
        else:
            if uci_df is not None and len(uci_df) > 0:
                template_csv = uci_df.iloc[[0]].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Muat turun templat CSV (102 ciri)",
                    data=template_csv,
                    file_name="contoh_kitaran_hidraulik_102ciri.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    with c4:
        run_btn = st.button(
            "Jalankan Diagnosis",
            type="primary",
            use_container_width=True,
            disabled=not comp_ready,
        )

    if input_mode == "Muat Naik CSV":
        uploaded_file = st.file_uploader(
            "Muat naik fail CSV (1 rekod kitaran, 102 ciri statistik, pengekodan UTF-8)",
            type=["csv"],
        )

    if not comp_ready:
        st.info(f"Model bagi komponen {COMPONENTS[selected_comp]} belum tersedia.")

    if run_btn and comp_ready:
        st.session_state["last_error"] = None
        try:
            model, metadata, scaler, explainer = get_cached_model_bundle(selected_comp)
        except Exception as exc:
            st.session_state["diagnosis_state"] = None
            st.session_state["last_error"] = f"Ralat artifak model: {exc}"
        else:
            raw_features_df = None
            record_label = None

            if input_mode == "Rekod UCI":
                if uci_df is None or selected_cycle_id is None:
                    st.session_state["diagnosis_state"] = None
                    st.session_state["last_error"] = "Set data UCI (features_uci.csv) tidak tersedia."
                else:
                    row = uci_df.loc[uci_df["cycle_id"] == selected_cycle_id].iloc[[0]]
                    raw_features_df = row[metadata["feature_order"]].astype(float).copy()
                    record_label = f"Rekod UCI #{selected_cycle_id}"
            else:
                if uploaded_file is None:
                    st.session_state["diagnosis_state"] = None
                    st.session_state["last_error"] = "Sila muat naik fail CSV terlebih dahulu."
                else:
                    val_res = validate_uploaded_csv(
                        uploaded_file.getvalue(),
                        metadata["feature_order"],
                    )
                    if not val_res.is_valid:
                        st.session_state["diagnosis_state"] = None
                        st.session_state["last_error"] = val_res.error_message
                    else:
                        raw_features_df = val_res.features_df
                        cid_txt = f" (cycle_id: {val_res.cycle_id})" if val_res.cycle_id else ""
                        record_label = f"CSV: {uploaded_file.name}{cid_txt}"

            if raw_features_df is not None:
                prepared_df = prepare_features_for_model(raw_features_df, metadata, scaler)
                diag = run_diagnosis(model, metadata, prepared_df)

                local_shap, shap_err = compute_local_shap(
                    explainer=explainer,
                    prepared_df=prepared_df,
                    raw_df=raw_features_df,
                    predicted_class_idx=diag["predicted_class_index"],
                    metadata=metadata,
                    top_k=10,
                )

                try:
                    global_shap = get_cached_global_shap(selected_comp)
                    global_shap_err = None
                except Exception as exc:
                    global_shap = None
                    global_shap_err = f"Gagal memuatkan shap_global_summary.joblib: {exc}"

                kb_data, kb_err = get_cached_kb(RULES_KB_PATH)
                kb_result = lookup_action_rule(
                    kb_data=kb_data,
                    kb_load_error=kb_err,
                    component_name=diag["component_name"],
                    original_label=diag["original_label"],
                )

                st.session_state["diagnosis_state"] = {
                    "record_label": record_label,
                    "diagnosis": diag,
                    "sensor_snapshot": extract_key_sensor_snapshot(raw_features_df),
                    "local_shap": local_shap,
                    "local_shap_error": shap_err,
                    "global_shap": global_shap,
                    "global_shap_error": global_shap_err,
                    "kb_result": kb_result,
                }

    if st.session_state["last_error"]:
        st.error(st.session_state["last_error"])

# ===========================================================================
# ZON B: HASIL DIAGNOSIS (4 KAD KPI BERKOD WARNA + BAR KEBARANGKALIAN)
# ===========================================================================
state = st.session_state["diagnosis_state"]

if state is None:
    with st.container(border=True):
        render_zone_header(
            "Zon B",
            "Hasil Diagnosis Komponen",
            "Belum ada diagnosis dijalankan. Pilih komponen dan sumber input di Zon A, kemudian tekan Jalankan Diagnosis.",
        )
else:
    diag = state["diagnosis"]
    sem = get_semantic_style(diag["component_name"], diag["original_label"])
    prob_val = diag["max_probability"] * 100.0 if diag["max_probability"] is not None else None
    prob_txt = f"{prob_val:.2f}%" if prob_val is not None else "N/A"
    inf_ms = f"{diag['inference_time_s'] * 1000:.2f} ms"

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        with st.container(border=True):
            st.markdown(
                f'<div class="kpi-card-inner">'
                f'<div class="kpi-label">Komponen &amp; Rekod</div>'
                f'<div class="kpi-value">{diag["component_display_ms"]}</div>'
                f'<div class="kpi-meta">{state["record_label"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    with k2:
        with st.container(border=True):
            st.markdown(
                f'<div class="kpi-card-inner">'
                f'<div class="kpi-label">Keadaan Diramalkan</div>'
                f'<div class="kpi-value">Label {diag["original_label"]}</div>'
                f'<div class="kpi-meta">{diag["condition_description_ms"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    with k3:
        with st.container(border=True):
            st.markdown(
                f'<div class="kpi-card-inner">'
                f'<div class="kpi-label">Kebarangkalian Kelas Diramalkan</div>'
                f'<div class="kpi-value" style="color: {sem["color"]};">{prob_txt}</div>'
                f'<div class="kpi-meta" style="color: {sem["color"]}; font-weight: 600;">{sem["status_text"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    with k4:
        with st.container(border=True):
            st.markdown(
                f'<div class="kpi-card-inner">'
                f'<div class="kpi-label">Model &amp; Masa Inferens</div>'
                f'<div class="kpi-value" style="color: #0F4C81;">{diag["selected_algorithm"]}</div>'
                f'<div class="kpi-meta">Masa inferens: {inf_ms}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        render_zone_header(
            "Zon B",
            "Taburan Kebarangkalian Kelas & Ringkasan Bacaan Sensor",
            "Hijau menandakan keadaan normal/optimum, oren menandakan kemerosotan awal, dan merah menandakan kerosakan serius.",
        )
        b_left, b_right = st.columns([1.35, 1.0], gap="large")
        with b_left:
            if diag["probabilities"]:
                render_probability_bars(diag["component_name"], diag["probabilities"])
        with b_right:
            if state.get("sensor_snapshot") is not None and not state["sensor_snapshot"].empty:
                st.dataframe(state["sensor_snapshot"], use_container_width=True, hide_index=True)

# ===========================================================================
# ZON C (SHAP SETEMPAT) & ZON D (SHAP GLOBAL)
# ===========================================================================
col_c, col_d = st.columns(2, gap="medium")

with col_c:
    with st.container(border=True):
        if state is None:
            render_zone_header(
                "Zon C",
                "Penerangan SHAP Setempat (Rekod Ini Sahaja)",
                "Menerangkan sebab model memilih kelas keadaan bagi satu rekod kitaran semasa selepas diagnosis dijalankan.",
            )
        elif state["local_shap_error"] or state["local_shap"] is None:
            render_zone_header("Zon C", "Penerangan SHAP Setempat (Rekod Ini Sahaja)")
            st.warning(
                f"Amaran: {state['local_shap_error']} "
                "(Hasil diagnosis di Zon B tetap dikekalkan.)"
            )
        else:
            lshap = state["local_shap"]
            diag = state["diagnosis"]
            render_zone_header(
                "Zon C",
                "Penerangan SHAP Setempat (Rekod Ini Sahaja)",
                f"Mengapa model meramalkan {diag['condition_description_ms']} bagi rekod ini?",
            )

            top_df = lshap["top_contributions"].iloc[::-1].copy()
            y_labels = [format_chart_label(c) for c in top_df["Ciri"]]

            def _md_inline_to_html(txt: str) -> str:
                txt = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", txt)
                txt = re.sub(r"`([^`]+)`", r"<code>\1</code>", txt)
                return txt

            local_html = _md_inline_to_html(
                build_local_shap_summary_ms(lshap["top_contributions"], diag["condition_description_ms"])
            )
            st.markdown(
                f'<div class="shap-summary-box">{local_html}</div>',
                unsafe_allow_html=True,
            )

            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            style_matplotlib_axes(fig, ax)
            colors = [PLOT_COLORS["pos"] if v >= 0 else PLOT_COLORS["neg"] for v in top_df["Nilai_SHAP"]]
            ax.barh(y_labels, top_df["Nilai_SHAP"], color=colors, height=0.66)
            ax.axvline(0, color=PLOT_COLORS["text"], linewidth=0.9, alpha=0.7)
            ax.set_xlabel(f"Sumbangan SHAP (Skala: {lshap['output_scale']})", fontsize=8.6)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown(
                f'<div class="shap-caption-box">Bar merah meningkatkan skor ke arah kelas diramalkan; bar biru menolaknya. '
                f'Penerang: {lshap["explainer_type"]} | Masa penjanaan SHAP: {lshap["shap_time_s"] * 1000:.2f} ms.</div>',
                unsafe_allow_html=True,
            )

with col_d:
    with st.container(border=True):
        if state is None:
            render_zone_header(
                "Zon D",
                "Penerangan SHAP Global (Keseluruhan Model)",
                "Memaparkan sensor yang paling kerap menjadi rujukan utama model merentas semua kitaran latihan.",
            )
        elif state["global_shap_error"] or state["global_shap"] is None:
            render_zone_header("Zon D", "Penerangan SHAP Global (Keseluruhan Model)")
            st.warning(state["global_shap_error"] or "Ringkasan SHAP global tidak tersedia.")
        else:
            gshap = state["global_shap"]
            diag = state["diagnosis"]
            render_zone_header(
                "Zon D",
                "Penerangan SHAP Global (Keseluruhan Model)",
                f"Sensor manakah yang paling mempengaruhi model {diag['component_display_ms']} secara keseluruhan?",
            )

            g_df = gshap["summary_df"].head(10).iloc[::-1].copy()
            y_labels_g = [format_chart_label(c) for c in g_df["feature"]]

            def _md_inline_to_html_g(txt: str) -> str:
                txt = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", txt)
                txt = re.sub(r"`([^`]+)`", r"<code>\1</code>", txt)
                return txt

            global_html = _md_inline_to_html_g(
                build_global_shap_summary_ms(gshap["summary_df"], diag["component_display_ms"])
            )
            st.markdown(
                f'<div class="shap-summary-box">{global_html}</div>',
                unsafe_allow_html=True,
            )

            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            style_matplotlib_axes(fig, ax)
            ax.barh(y_labels_g, g_df["mean_abs_shap_overall"], color=PLOT_COLORS["global"], height=0.66)
            ax.set_xlabel("Purata Pengaruh Mutlak SHAP (mean |SHAP|)", fontsize=8.6)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown(
                f'<div class="shap-caption-box">Dijana daripada {gshap.get("sample_size", "N/A")} sampel set latihan '
                f'({gshap.get("selected_algorithm", "")}). Nilai SHAP menerangkan sumbangan ciri kepada model, '
                'bukan bukti punca kerosakan fizikal.</div>',
                unsafe_allow_html=True,
            )

# ===========================================================================
# ZON E: CADANGAN TINDAKAN PENYELENGGARAAN
# ===========================================================================
with st.container(border=True):
    render_zone_header(
        "Zon E",
        "Cadangan Tindakan Penyelenggaraan (Pangkalan Pengetahuan)",
        "Panduan pemeriksaan awal, sumber teknikal rasmi, dan batasan penggunaan daripada rules_kb.json.",
    )
    if state is None:
        st.caption("Jalankan diagnosis di Zon A untuk melihat cadangan tindakan yang sepadan dengan keadaan komponen.")
    else:
        kb_res = state["kb_result"]
        status = kb_res["status"]

        if status == "DITEMUI" and kb_res["rule"] is not None:
            rule = kb_res["rule"]
            e_left, e_right = st.columns([1.4, 1.0], gap="large")
            with e_left:
                st.markdown(f"**ID Peraturan:** `{rule['rule_id']}` (Status: `{status}`)")
                st.markdown(f"**Keadaan Komponen:** {rule['condition_description']}")
                st.markdown(f"**Cadangan Pemeriksaan / Tindakan:**\n\n{rule['recommended_action']}")
            with e_right:
                st.markdown(f"**Sumber Teknikal:**\n\n{rule['technical_source']}")
                st.markdown(f"**Batasan Penggunaan:**\n\n{rule['limitations']}")
        elif status == "TIADA_PERATURAN":
            st.warning(f"Status: {status}. {kb_res['message']}")
        else:
            st.error(f"Status: {status}. {kb_res['message']}")

st.markdown(
    '<div class="disclaimer-note">'
    "<strong>Peringatan:</strong> Hasil diagnosis, penerangan SHAP, dan cadangan tindakan berfungsi sebagai "
    "sokongan keputusan teknikal sahaja, dan bukannya arahan pembaikan automatik."
    "</div>",
    unsafe_allow_html=True,
)
