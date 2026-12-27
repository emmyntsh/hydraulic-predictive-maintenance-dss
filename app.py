"""
Aplikasi Papan Pemuka Streamlit (Zon A hingga Zon E)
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
    page_title="Sistem Diagnosis Penyelenggaraan Hidraulik",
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


def detect_native_dark_mode() -> bool:
    """Mengesan tema asli Streamlit (Light/Dark) secara selamat."""
    try:
        theme = getattr(st.context, "theme", None)
        if theme is not None:
            t_type = getattr(theme, "type", None) or (theme.get("type") if isinstance(theme, dict) else None)
            if t_type:
                return str(t_type).lower() == "dark"
    except Exception:
        pass
    return False


def get_severity_level(component_name: str, original_label: Any) -> tuple[str, str]:
    """Memulangkan (label_status, jenis_mesej) untuk paparan status kejuruteraan."""
    comp = str(component_name).lower()
    lbl = str(original_label)
    normal_map = {"pump": "0", "cooler": "100", "valve": "100", "accumulator": "130"}
    critical_map = {"pump": "2", "cooler": "3", "valve": "73", "accumulator": "90"}
    if lbl == normal_map.get(comp):
        return "Normal / Optimum", "success"
    if lbl == critical_map.get(comp):
        return "Kritikal / Pemeriksaan Segera", "error"
    return "Amaran / Kemerosotan Awal", "warning"


# ---------------------------------------------------------------------------
# Gaya Kad Melengkung Halus (Selaras Tema Asli Streamlit Light/Dark)
# ---------------------------------------------------------------------------
is_dark = detect_native_dark_mode()

PLOT_COLORS = {
    "text": "#E5E7EB" if is_dark else "#1F2937",
    "grid": "#374151" if is_dark else "#E5E7EB",
    "pos": "#DC2626" if not is_dark else "#F87171",
    "neg": "#0F4C81" if not is_dark else "#60A5FA",
    "global": "#0F4C81" if not is_dark else "#38BDF8",
}

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.6rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }
    /* Kad asli Streamlit dengan bucu melengkung halus dan garisan nipis semula jadi */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px !important;
        border-width: 1px !important;
        padding: 4px 6px !important;
    }
    .app-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.015em;
        margin-bottom: 0.15rem;
        line-height: 1.3;
    }
    .app-subtitle {
        font-size: 0.94rem;
        opacity: 0.72;
        margin-bottom: 1.0rem;
    }
    .card-title {
        font-size: 0.98rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
    }
    .card-subtitle {
        font-size: 0.88rem;
        opacity: 0.72;
        margin-bottom: 0.75rem;
        line-height: 1.45;
    }
    .kpi-label {
        font-size: 0.84rem;
        opacity: 0.72;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        line-height: 1.2;
        margin-bottom: 0.2rem;
    }
    .kpi-meta {
        font-size: 0.84rem;
        opacity: 0.72;
    }
    .disclaimer-note {
        font-size: 0.86rem;
        opacity: 0.78;
        padding-top: 0.75rem;
        margin-top: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_matplotlib_axes(fig, ax):
    """Latar telus supaya graf SHAP menyatu dengan kad asli Light/Dark Streamlit."""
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
    ax.grid(axis="x", linestyle="--", alpha=0.5, color=PLOT_COLORS["grid"])
    ax.set_axisbelow(True)


# Inisialisasi state sesi
if "diagnosis_state" not in st.session_state:
    st.session_state["diagnosis_state"] = None
if "last_error" not in st.session_state:
    st.session_state["last_error"] = None

# ---------------------------------------------------------------------------
# Kepala Halaman
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="app-title">Sistem Sokongan Keputusan Penyelenggaraan Hidraulik</div>'
    '<div class="app-subtitle">Diagnosis keadaan komponen berasaskan pembelajaran mesin, penerangan SHAP, '
    'dan pangkalan pengetahuan teknikal. (Tukar tema Light/Dark melalui menu Settings di penjuru kanan atas.)</div>',
    unsafe_allow_html=True,
)

# ===========================================================================
# ZON A: BAR KAWALAN INPUT (ATAS, PADAT, MELINTANG)
# ===========================================================================
uci_df = get_cached_uci_features(UCI_FEATURES_PATH)
label_to_key = {label: key for key, label in COMPONENTS.items()}

with st.container(border=True):
    st.markdown(
        '<div class="card-title">Zon A: Input Data &amp; Pilihan Komponen</div>'
        '<div class="card-subtitle">Pilih komponen sasaran serta rekod kitaran UCI atau muat naik fail CSV 102 ciri statistik.</div>',
        unsafe_allow_html=True,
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
# ZON B: HASIL DIAGNOSIS (4 KAD KPI MELENGKUNG + TABURAN KEBARANGKALIAN)
# ===========================================================================
state = st.session_state["diagnosis_state"]

if state is None:
    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Zon B: Hasil Diagnosis</div>'
            '<div class="card-subtitle">Belum ada diagnosis dijalankan. Pilih komponen dan sumber input di Zon A, kemudian tekan <b>Jalankan Diagnosis</b>.</div>',
            unsafe_allow_html=True,
        )
else:
    diag = state["diagnosis"]
    sev_label, sev_kind = get_severity_level(diag["component_name"], diag["original_label"])
    prob_txt = f"{diag['max_probability'] * 100:.2f}%" if diag["max_probability"] is not None else "N/A"
    inf_ms = f"{diag['inference_time_s'] * 1000:.2f} ms"

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        with st.container(border=True):
            st.markdown(
                f'<div class="kpi-label">Komponen &amp; Rekod</div>'
                f'<div class="kpi-value">{diag["component_display_ms"]}</div>'
                f'<div class="kpi-meta">{state["record_label"]}</div>',
                unsafe_allow_html=True,
            )
    with k2:
        with st.container(border=True):
            st.markdown(
                f'<div class="kpi-label">Keadaan Diramalkan</div>'
                f'<div class="kpi-value">Label {diag["original_label"]}</div>'
                f'<div class="kpi-meta">{diag["condition_description_ms"]}</div>',
                unsafe_allow_html=True,
            )
    with k3:
        with st.container(border=True):
            st.markdown(
                f'<div class="kpi-label">Keyakinan Ramalan</div>'
                f'<div class="kpi-value">{prob_txt}</div>'
                f'<div class="kpi-meta">Tahap: {sev_label}</div>',
                unsafe_allow_html=True,
            )
    with k4:
        with st.container(border=True):
            st.markdown(
                f'<div class="kpi-label">Model &amp; Masa Inferens</div>'
                f'<div class="kpi-value">{inf_ms}</div>'
                f'<div class="kpi-meta">{diag["selected_algorithm"]}</div>',
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Zon B: Taburan Kebarangkalian Kelas &amp; Bacaan Sensor Utama</div>',
            unsafe_allow_html=True,
        )
        b_left, b_right = st.columns([1.35, 1.0], gap="large")
        with b_left:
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
        with b_right:
            if state.get("sensor_snapshot") is not None and not state["sensor_snapshot"].empty:
                st.dataframe(state["sensor_snapshot"], use_container_width=True, hide_index=True)

# ===========================================================================
# ZON C (SHAP SETEMPAT) & ZON D (SHAP GLOBAL) — 2 KAD GRAF BERSEBELAHAN
# ===========================================================================
col_c, col_d = st.columns(2, gap="medium")

with col_c:
    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Zon C: Penerangan SHAP Setempat (Rekod Ini Sahaja)</div>',
            unsafe_allow_html=True,
        )
        if state is None:
            st.markdown(
                '<div class="card-subtitle">Menerangkan sebab model memilih kelas keadaan bagi satu rekod kitaran semasa selepas diagnosis dijalankan.</div>',
                unsafe_allow_html=True,
            )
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

            st.markdown(
                f'<div class="card-subtitle"><b>Mengapa model meramalkan {diag["condition_description_ms"]} bagi rekod ini?</b></div>',
                unsafe_allow_html=True,
            )
            st.write(build_local_shap_summary_ms(lshap["top_contributions"], diag["condition_description_ms"]))

            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            style_matplotlib_axes(fig, ax)
            colors = [PLOT_COLORS["pos"] if v >= 0 else PLOT_COLORS["neg"] for v in top_df["Nilai_SHAP"]]
            ax.barh(y_labels, top_df["Nilai_SHAP"], color=colors, height=0.66)
            ax.axvline(0, color=PLOT_COLORS["text"], linewidth=0.9, alpha=0.7)
            ax.set_xlabel(f"Sumbangan SHAP (Skala: {lshap['output_scale']})", fontsize=8.6)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.caption(
                f"Bar merah meningkatkan skor ke arah kelas diramalkan; bar biru menolaknya. "
                f"Penerang: {lshap['explainer_type']} | Masa penjanaan SHAP: {lshap['shap_time_s'] * 1000:.2f} ms."
            )

with col_d:
    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Zon D: Penerangan SHAP Global (Keseluruhan Model)</div>',
            unsafe_allow_html=True,
        )
        if state is None:
            st.markdown(
                '<div class="card-subtitle">Memaparkan sensor yang paling kerap menjadi rujukan utama model merentas semua kitaran latihan.</div>',
                unsafe_allow_html=True,
            )
        elif state["global_shap_error"] or state["global_shap"] is None:
            st.warning(state["global_shap_error"] or "Ringkasan SHAP global tidak tersedia.")
        else:
            gshap = state["global_shap"]
            diag = state["diagnosis"]
            g_df = gshap["summary_df"].head(10).iloc[::-1].copy()
            y_labels_g = [format_chart_label(c) for c in g_df["feature"]]

            st.markdown(
                f'<div class="card-subtitle"><b>Sensor manakah yang paling mempengaruhi model {diag["component_display_ms"]} secara keseluruhan?</b></div>',
                unsafe_allow_html=True,
            )
            st.write(build_global_shap_summary_ms(gshap["summary_df"], diag["component_display_ms"]))

            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            style_matplotlib_axes(fig, ax)
            ax.barh(y_labels_g, g_df["mean_abs_shap_overall"], color=PLOT_COLORS["global"], height=0.66)
            ax.set_xlabel("Purata Pengaruh Mutlak SHAP (mean |SHAP|)", fontsize=8.6)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.caption(
                f"Dijana daripada {gshap.get('sample_size', 'N/A')} sampel set latihan "
                f"({gshap.get('selected_algorithm', '')}). Nilai SHAP menerangkan sumbangan ciri kepada model, "
                "bukan bukti punca kerosakan fizikal."
            )

# ===========================================================================
# ZON E: CADANGAN TINDAKAN PENYELENGGARAAN (KAD PENUH)
# ===========================================================================
with st.container(border=True):
    st.markdown(
        '<div class="card-title">Zon E: Cadangan Tindakan Penyelenggaraan (Pangkalan Pengetahuan)</div>',
        unsafe_allow_html=True,
    )
    if state is None:
        st.markdown(
            '<div class="card-subtitle">Cadangan pemeriksaan awal, rujukan teknikal rasmi, dan batasan penggunaan daripada <code>rules_kb.json</code> akan dipaparkan di sini.</div>',
            unsafe_allow_html=True,
        )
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
