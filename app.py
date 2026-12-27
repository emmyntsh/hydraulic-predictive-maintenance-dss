"""
Aplikasi Papan Pemuka Streamlit (Zon A - Zon E)
Sistem Sokongan Keputusan Penyelenggaraan Ramalan bagi Diagnosis Keadaan
Komponen Sistem Hidraulik Menggunakan Pembelajaran Mesin dan XAI (SHAP).
"""

from __future__ import annotations

import os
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
    page_title="Hydraulic Predictive Maintenance DSS",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_ROOT = os.path.join(BASE_DIR, "artifacts")
DATA_ROOT = os.path.join(BASE_DIR, "data")
UCI_FEATURES_PATH = os.path.join(DATA_ROOT, "features_uci.csv")
RULES_KB_PATH = os.path.join(DATA_ROOT, "rules_kb.json")

COMPONENTS = {
    "pump": "Pam (Pump)",
    "cooler": "Penyejuk (Cooler)",
    "valve": "Injap (Valve)",
    "accumulator": "Akumulator (Accumulator)",
}


# ---------------------------------------------------------------------------
# Mekanisme Caching Streamlit
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuatkan artifak model dan penerang SHAP...")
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


def get_severity_badge(component_name: str, original_label: Any) -> tuple[str, str]:
    """Memulangkan (label_tahap, warna_css_class) untuk paparan status visual."""
    comp = str(component_name).lower()
    lbl = str(original_label)
    normal_map = {"pump": "0", "cooler": "100", "valve": "100", "accumulator": "130"}
    critical_map = {"pump": "2", "cooler": "3", "valve": "73", "accumulator": "90"}
    if lbl == normal_map.get(comp):
        return "NORMAL / OPTIMUM", "badge-ok"
    if lbl == critical_map.get(comp):
        return "KRITIKAL / SERIUS", "badge-crit"
    return "AMARAN / KEMEROSOTAN", "badge-warn"


# ---------------------------------------------------------------------------
# Pengurusan Tema (Light / Dark Mode)
# ---------------------------------------------------------------------------
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "Light"
if "diagnosis_state" not in st.session_state:
    st.session_state["diagnosis_state"] = None
if "last_error" not in st.session_state:
    st.session_state["last_error"] = None

# Baris Atas: Tajuk Utama + Suis Light/Dark Mode
hdr_left, hdr_right = st.columns([5.2, 1.3], vertical_alignment="center")
with hdr_right:
    mode_choice = st.radio(
        "Tema Paparan",
        options=["☀️ Light", "🌙 Dark"],
        index=0 if st.session_state["theme_mode"] == "Light" else 1,
        horizontal=True,
        label_visibility="collapsed",
        key="theme_radio",
    )
    st.session_state["theme_mode"] = "Light" if "Light" in mode_choice else "Dark"

is_dark = st.session_state["theme_mode"] == "Dark"

# Palet Warna Dinamik
if is_dark:
    T = {
        "bg": "#0B1120",
        "card_bg": "#111827",
        "subcard_bg": "#182234",
        "border": "#243247",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "accent": "#3B82F6",
        "accent_hover": "#2563EB",
        "zone_title": "#60A5FA",
        "banner_bg": "linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%)",
        "banner_border": "#2563EB",
        "disc_bg": "#271C07",
        "disc_border": "#D97706",
        "disc_text": "#FDE68A",
        "input_bg": "#162032",
        "plot_bg": "#111827",
        "plot_grid": "#243247",
        "plot_text": "#E2E8F0",
        "bar_pos": "#EF4444",
        "bar_neg": "#3B82F6",
        "bar_global": "#38BDF8",
    }
else:
    T = {
        "bg": "#F4F7FB",
        "card_bg": "#FFFFFF",
        "subcard_bg": "#F8FAFC",
        "border": "#DCE4EE",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#1D4ED8",
        "accent_hover": "#1E40AF",
        "zone_title": "#1E3A5F",
        "banner_bg": "linear-gradient(135deg, #0F2942 0%, #1D4E89 100%)",
        "banner_border": "#1D4E89",
        "disc_bg": "#FFFBEB",
        "disc_border": "#F59E0B",
        "disc_text": "#78350F",
        "input_bg": "#FFFFFF",
        "plot_bg": "#FFFFFF",
        "plot_grid": "#E2E8F0",
        "plot_text": "#1E293B",
        "bar_pos": "#DC2626",
        "bar_neg": "#2563EB",
        "bar_global": "#0284C7",
    }

# Suntik CSS Tersuai untuk Kedua-dua Mod
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    .stApp {{
        background-color: {T['bg']} !important;
        color: {T['text']} !important;
    }}
    header[data-testid="stHeader"] {{
        background-color: {T['bg']} !important;
    }}
    .block-container {{
        padding-top: 4.2rem !important;
        padding-bottom: 2rem !important;
        max-width: 1380px !important;
    }}

    /* Kad Zon — guna kontras latar lembut tanpa bingkai tebal */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {T['card_bg']} !important;
        border: 1px solid {'rgba(148, 163, 184, 0.14)' if is_dark else 'rgba(15, 23, 42, 0.06)'} !important;
        border-radius: 14px !important;
        padding: 6px 10px !important;
        box-shadow: {'0 4px 18px rgba(0, 0, 0, 0.25)' if is_dark else '0 3px 14px rgba(15, 23, 42, 0.05)'};
    }}

    /* Teks & Tipografi Lebih Jelas & Mudah Dibaca */
    .stMarkdown, .stMarkdown p, label, .stRadio label, .stSelectbox label {{
        color: {T['text']} !important;
        font-size: 0.93rem !important;
    }}
    .stCaption, .stCaption p {{
        color: {T['muted']} !important;
        font-size: 0.90rem !important;
        line-height: 1.55 !important;
    }}

    /* Input Widgets */
    div[data-baseweb="select"] > div,
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {T['input_bg']} !important;
        border-color: {'rgba(148, 163, 184, 0.22)' if is_dark else '#CBD5E1'} !important;
        color: {T['text']} !important;
        border-radius: 8px !important;
    }}

    /* Butang Utama */
    button[kind="primary"] {{
        background-color: {T['accent']} !important;
        border: 1px solid {T['accent']} !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        border-radius: 8px !important;
        padding: 0.52rem 1rem !important;
        transition: all 0.18s ease-in-out;
    }}
    button[kind="primary"]:hover {{
        background-color: {T['accent_hover']} !important;
        border-color: {T['accent_hover']} !important;
    }}

    /* Banner Tajuk */
    .hero-banner {{
        background: {T['banner_bg']};
        border: none;
        border-radius: 14px;
        padding: 16px 24px;
        margin-bottom: 12px;
        color: #FFFFFF;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.16);
    }}
    .hero-title {{
        font-size: 1.24rem;
        font-weight: 700;
        letter-spacing: 0.25px;
        margin: 0;
        color: #FFFFFF;
    }}
    .hero-sub {{
        font-size: 0.92rem;
        color: #CBD5E1;
        margin-top: 4px;
    }}

    /* Tajuk Zon */
    .zone-header {{
        font-size: 0.88rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        text-transform: uppercase;
        color: {T['zone_title']};
        border-bottom: 1px solid {'rgba(148, 163, 184, 0.16)' if is_dark else 'rgba(15, 23, 42, 0.08)'};
        padding-bottom: 7px;
        margin-bottom: 12px;
    }}

    /* KPI Mini-Cards dalam Zon B — kontras permukaan lembut tanpa border keras */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin-bottom: 12px;
    }}
    .kpi-grid-4 {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin-top: 12px;
    }}
    .kpi-card {{
        background-color: {T['subcard_bg']};
        border: none;
        border-radius: 10px;
        padding: 12px 14px;
    }}
    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.45px;
        color: {T['muted']};
        margin-bottom: 4px;
    }}
    .kpi-value {{
        font-size: 1.14rem;
        font-weight: 700;
        color: {T['text']};
        line-height: 1.3;
    }}
    .kpi-sub {{
        font-size: 0.86rem;
        color: {T['muted']};
        margin-top: 3px;
    }}

    /* Lencana Tahap Keterukan */
    .badge {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.4px;
    }}
    .badge-ok {{
        background-color: rgba(16, 185, 129, 0.16);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }}
    .badge-warn {{
        background-color: rgba(245, 158, 11, 0.16);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }}
    .badge-crit {{
        background-color: rgba(239, 68, 68, 0.16);
        color: #EF4444;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }}

    /* Kad Peraturan Zon E */
    .kb-box {{
        background-color: {T['subcard_bg']};
        border: none;
        border-left: 4px solid {T['accent']};
        border-radius: 10px;
        padding: 16px 20px;
    }}
    .kb-row {{
        margin-bottom: 9px;
        font-size: 0.94rem;
        line-height: 1.6;
        color: {T['text']};
    }}
    .kb-label {{
        font-weight: 700;
        color: {T['zone_title']};
    }}

    /* Peringatan Tetap */
    .footer-disclaimer {{
        background-color: {T['disc_bg']};
        border: none;
        border-left: 4px solid {T['disc_border']};
        color: {T['disc_text']};
        padding: 12px 18px;
        border-radius: 8px;
        text-align: center;
        font-size: 0.90rem;
        font-weight: 600;
        margin-top: 14px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

with hdr_left:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">SISTEM SOKONGAN KEPUTUSAN PENYELENGGARAAN RAMALAN SISTEM HIDRAULIK</div>
            <div class="hero-sub">Diagnosis Keadaan Komponen Berasaskan Pembelajaran Mesin, Penerangan XAI (SHAP) &amp; Pangkalan Pengetahuan Teknikal</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Semak ketersediaan artifak bagi setiap komponen
component_options = {}
for key, label in COMPONENTS.items():
    status_tag = "Aktif" if is_component_ready(key) else "Belum Tersedia"
    component_options[f"{label} — [{status_tag}]"] = key


def style_matplotlib_axes(fig, ax):
    """Menyelaraskan gaya graf Matplotlib mengikut Mod Light/Dark."""
    fig.patch.set_facecolor(T["plot_bg"])
    ax.set_facecolor(T["plot_bg"])
    ax.tick_params(colors=T["plot_text"], labelsize=8.5)
    ax.xaxis.label.set_color(T["plot_text"])
    ax.yaxis.label.set_color(T["plot_text"])
    ax.title.set_color(T["plot_text"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(T["plot_grid"])
    ax.spines["bottom"].set_color(T["plot_grid"])
    ax.grid(axis="x", linestyle="--", alpha=0.45, color=T["plot_grid"])
    ax.set_axisbelow(True)


# ===========================================================================
# BARIS 1: ZON A (INPUT DATA) & ZON B (HASIL DIAGNOSIS)
# ===========================================================================
col_a, col_b = st.columns([1.0, 1.45], gap="medium")

with col_a:
    with st.container(border=True):
        st.markdown('<div class="zone-header">Zon A · Input Data &amp; Pilihan Komponen</div>', unsafe_allow_html=True)

        a_col1, a_col2 = st.columns([1.25, 1.0], gap="small")
        with a_col1:
            selected_display = st.selectbox(
                "Komponen Sasaran",
                options=list(component_options.keys()),
                index=0,
            )
        with a_col2:
            input_mode = st.radio(
                "Sumber Input",
                options=["Rekod UCI", "Muat Naik CSV"],
                horizontal=True,
            )

        selected_comp = component_options[selected_display]
        comp_ready = is_component_ready(selected_comp)

        if not comp_ready:
            st.info(
                f"Artifak model bagi komponen **{COMPONENTS[selected_comp]}** belum tersedia. "
                "Sila pilih komponen bertanda **[Aktif]**."
            )

        uci_df = get_cached_uci_features(UCI_FEATURES_PATH)
        selected_cycle_id = None
        uploaded_file = None

        if input_mode == "Rekod UCI":
            if uci_df is None:
                st.warning("Fail `data/features_uci.csv` tidak ditemui dalam repositori.")
            else:
                cycle_ids = uci_df["cycle_id"].tolist()
                selected_cycle_id = st.selectbox(
                    "Indeks Kitaran UCI (`cycle_id`)",
                    options=cycle_ids,
                    index=0,
                )
        else:
            if uci_df is not None and len(uci_df) > 0:
                template_csv = uci_df.iloc[[0]].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Muat Turun Contoh Templat CSV (102 Ciri)",
                    data=template_csv,
                    file_name="contoh_kitaran_hidraulik_102ciri.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            uploaded_file = st.file_uploader(
                "Muat Naik Fail CSV (1 rekod kitaran, 102 ciri statistik)",
                type=["csv"],
                help="Fail CSV berpengekodan UTF-8 dengan tepat 1 baris rekod dan 102 ciri wajib (cycle_id pilihan).",
            )

        run_btn = st.button(
            "Jalankan Diagnosis",
            type="primary",
            use_container_width=True,
            disabled=not comp_ready,
        )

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

with col_b:
    with st.container(border=True):
        st.markdown('<div class="zone-header">Zon B · Hasil Diagnosis Komponen</div>', unsafe_allow_html=True)
        state = st.session_state["diagnosis_state"]

        if state is None:
            active_count = sum(1 for k in COMPONENTS if is_component_ready(k))
            st.markdown(
                f"""
                <div class="kpi-card" style="padding: 16px 18px;">
                    <div style="font-size: 0.98rem; font-weight: 700; color: {T['text']}; margin-bottom: 4px;">
                        Sistem Sedia untuk Diagnosis
                    </div>
                    <div style="font-size: 0.91rem; color: {T['muted']}; line-height: 1.55;">
                        Pilih komponen sasaran serta rekod UCI atau muat naik fail CSV di <b>Zon A</b>, kemudian klik <b>Jalankan Diagnosis</b> untuk memaparkan ramalan keadaan, penerangan SHAP dan cadangan penyelenggaraan.
                    </div>
                </div>
                <div class="kpi-grid-4">
                    <div class="kpi-card">
                        <div class="kpi-label">Komponen Aktif</div>
                        <div class="kpi-value">{active_count} / 4</div>
                        <div class="kpi-sub">Penyejuk · Injap · Pam · Akumulator</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Rekod UCI</div>
                        <div class="kpi-value">2,205</div>
                        <div class="kpi-sub">102 ciri statistik / kitaran</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Penerangan XAI</div>
                        <div class="kpi-value">SHAP</div>
                        <div class="kpi-sub">Setempat &amp; Global</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Peraturan KB</div>
                        <div class="kpi-value">14</div>
                        <div class="kpi-sub">ISO 4413 &amp; ISO 4406</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            diag = state["diagnosis"]
            sev_text, sev_cls = get_severity_badge(diag["component_name"], diag["original_label"])
            prob_txt = (
                f"{diag['max_probability'] * 100:.2f}%"
                if diag["max_probability"] is not None
                else "N/A"
            )

            st.markdown(
                f"""
                <div style="margin-bottom: 10px;">
                    <span class="badge {sev_cls}">{sev_text}</span>
                    <span style="font-size: 0.82rem; color: {T['muted']}; margin-left: 10px;">
                        Model Terpilih: <b>{diag['selected_algorithm']}</b> &nbsp;|&nbsp; Masa Inferens: <b>{diag['inference_time_s'] * 1000:.2f} ms</b>
                    </span>
                </div>
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-label">Komponen / Rekod</div>
                        <div class="kpi-value">{diag['component_display_ms']}</div>
                        <div class="kpi-sub">{state['record_label']}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Keadaan Diramalkan</div>
                        <div class="kpi-value">Label {diag['original_label']}</div>
                        <div class="kpi-sub">{diag['condition_description_ms']}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Keyakinan Ramalan</div>
                        <div class="kpi-value">{prob_txt}</div>
                        <div class="kpi-sub">Kebarangkalian tertinggi</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if diag["probabilities"]:
                prob_df = pd.DataFrame(
                    [
                        {"Kelas Keadaan": k, "Kebarangkalian (%)": round(v * 100, 2)}
                        for k, v in diag["probabilities"].items()
                    ]
                )
                st.dataframe(
                    prob_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Kebarangkalian (%)": st.column_config.ProgressColumn(
                            "Kebarangkalian (%)",
                            format="%.2f%%",
                            min_value=0,
                            max_value=100,
                        )
                    },
                )

            if state.get("sensor_snapshot") is not None and not state["sensor_snapshot"].empty:
                with st.expander("Lihat Ringkasan Bacaan Utama Sensor Kitaran Ini"):
                    st.dataframe(state["sensor_snapshot"], use_container_width=True, hide_index=True)

# ===========================================================================
# BARIS 2: ZON C (SHAP SETEMPAT) & ZON D (SHAP GLOBAL)
# ===========================================================================
col_c, col_d = st.columns(2, gap="medium")

with col_c:
    with st.container(border=True):
        st.markdown(
            '<div class="zone-header">Zon C · Penerangan SHAP Setempat (Khusus Rekod Ini Sahaja)</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "**Apa yang ditunjukkan di sini?** Menerangkan **mengapa model membuat ramalan ini bagi rekod kitaran semasa sahaja**. "
            "Bar **merah** mendorong model memilih kelas ini; bar **biru** menolak skor daripadanya."
        )
        state = st.session_state["diagnosis_state"]

        if state is None:
            st.caption("Jalankan diagnosis di Zon A untuk melihat faktor sensor bagi rekod pilihan anda.")
        elif state["local_shap_error"] or state["local_shap"] is None:
            st.warning(
                f"Amaran: {state['local_shap_error']} "
                "(Hasil diagnosis di Zon B tetap dikekalkan.)"
            )
        else:
            lshap = state["local_shap"]
            diag = state["diagnosis"]
            top_df = lshap["top_contributions"].iloc[::-1].copy()
            y_labels = [format_chart_label(c) for c in top_df["Ciri"]]

            fig, ax = plt.subplots(figsize=(6.6, 3.8))
            style_matplotlib_axes(fig, ax)
            colors = [T["bar_pos"] if v >= 0 else T["bar_neg"] for v in top_df["Nilai_SHAP"]]
            ax.barh(y_labels, top_df["Nilai_SHAP"], color=colors, height=0.68)
            ax.axvline(0, color=T["plot_text"], linewidth=0.9, alpha=0.7)
            ax.set_xlabel(f"Sumbangan SHAP terhadap Kelas Diramalkan (Skala: {lshap['output_scale']})", fontsize=8.4)
            ax.set_title(
                f"10 Faktor Utama — Label {diag['original_label']} ({diag['condition_description_ms']})",
                fontsize=9.2,
                fontweight="bold",
                pad=10,
            )
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            local_summary_txt = build_local_shap_summary_ms(
                lshap["top_contributions"],
                diag["condition_description_ms"],
            )
            st.info(f"**Ringkasan Mudah Faham (Rekod Ini):** {local_summary_txt}")
            st.caption(
                f"**Penerang:** {lshap['explainer_type']}  |  "
                f"**Masa Penjanaan SHAP:** {lshap['shap_time_s'] * 1000:.2f} ms"
            )

with col_d:
    with st.container(border=True):
        st.markdown(
            '<div class="zone-header">Zon D · Penerangan SHAP Global (Keseluruhan Model Komponen)</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "**Apa yang ditunjukkan di sini?** Menunjukkan **sensor yang paling kerap menjadi rujukan utama model secara keseluruhan** "
            "(merentas ratusan kitaran latihan), tanpa mengira satu rekod tertentu."
        )
        state = st.session_state["diagnosis_state"]

        if state is None:
            st.caption("Jalankan diagnosis di Zon A untuk melihat keutamaan sensor keseluruhan bagi komponen terpilih.")
        elif state["global_shap_error"] or state["global_shap"] is None:
            st.warning(state["global_shap_error"] or "Ringkasan SHAP global tidak tersedia.")
        else:
            gshap = state["global_shap"]
            diag = state["diagnosis"]
            g_df = gshap["summary_df"].head(10).iloc[::-1].copy()
            y_labels_g = [format_chart_label(c) for c in g_df["feature"]]

            fig, ax = plt.subplots(figsize=(6.8, 4.4))
            style_matplotlib_axes(fig, ax)
            ax.barh(y_labels_g, g_df["mean_abs_shap_overall"], color=T["bar_global"], height=0.68)
            ax.set_xlabel("Purata Pengaruh Mutlak SHAP (mean |SHAP|)", fontsize=8.4)
            ax.set_title(
                f"10 Sensor Paling Dominan Secara Umum — {diag['component_display_ms']} ({gshap.get('selected_algorithm', '')})",
                fontsize=9.2,
                fontweight="bold",
                pad=10,
            )
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            global_summary_txt = build_global_shap_summary_ms(
                gshap["summary_df"],
                diag["component_display_ms"],
            )
            st.info(f"**Ringkasan Mudah Faham (Keseluruhan Model):** {global_summary_txt}")
            st.caption(
                f"Dijana daripada {gshap.get('sample_size', 'N/A')} sampel set latihan. "
                "**Nota:** Nilai SHAP menerangkan sumbangan ciri kepada model dan bukan bukti punca kerosakan fizikal."
            )

# ===========================================================================
# BARIS 3: ZON E (CADANGAN TINDAKAN — PANGKALAN PENGETAHUAN rules_kb.json)
# ===========================================================================
with st.container(border=True):
    st.markdown(
        '<div class="zone-header">Zon E · Cadangan Tindakan Penyelenggaraan (Pangkalan Pengetahuan)</div>',
        unsafe_allow_html=True,
    )
    state = st.session_state["diagnosis_state"]

    if state is None:
        st.caption("Cadangan pemeriksaan awal, sumber teknikal dan batasan penggunaan daripada `rules_kb.json` akan dipaparkan di sini.")
    else:
        kb_res = state["kb_result"]
        status = kb_res["status"]

        if status == "DITEMUI" and kb_res["rule"] is not None:
            rule = kb_res["rule"]
            st.markdown(
                f"""
                <div class="kb-box">
                    <div style="margin-bottom: 10px;">
                        <span class="badge badge-ok">STATUS: {status}</span>
                        <span style="font-size: 0.84rem; color: {T['muted']}; margin-left: 10px;">
                            ID Peraturan: <b><code>{rule['rule_id']}</code></b>
                        </span>
                    </div>
                    <div class="kb-row"><span class="kb-label">Penerangan Keadaan:</span> {rule['condition_description']}</div>
                    <div class="kb-row"><span class="kb-label">Cadangan Tindakan:</span> {rule['recommended_action']}</div>
                    <div class="kb-row"><span class="kb-label">Sumber Teknikal:</span> {rule['technical_source']}</div>
                    <div class="kb-row" style="margin-bottom: 0;"><span class="kb-label">Batasan Penggunaan:</span> {rule['limitations']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif status == "TIADA_PERATURAN":
            st.warning(f"**Status:** `{status}` — {kb_res['message']}")
        else:
            st.error(f"**Status:** `{status}` — {kb_res['message']}")

# Peringatan Tetap
st.markdown(
    '<div class="footer-disclaimer">'
    "Peringatan: Hasil diagnosis, penerangan SHAP dan cadangan tindakan berfungsi sebagai "
    "sokongan keputusan teknikal sahaja, dan bukannya arahan pembaikan automatik."
    "</div>",
    unsafe_allow_html=True,
)
