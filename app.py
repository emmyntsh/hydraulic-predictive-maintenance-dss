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
    page_icon="⚙️",
    layout="wide",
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
# Mekanisme Caching Streamlit (Selaras dengan D4 Bahagian 4.2.2)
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


# ---------------------------------------------------------------------------
# Gaya CSS Ringkas & Kemas (Selaras dengan Lakaran Rajah 4.5 dalam D4)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-banner {
        background-color: #1B365D;
        color: #FFFFFF;
        padding: 14px 20px;
        border-radius: 8px;
        text-align: center;
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: 0.4px;
        margin-bottom: 18px;
    }
    .zone-header {
        font-size: 0.98rem;
        font-weight: 700;
        color: #1B365D;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 6px;
        margin-bottom: 12px;
    }
    .footer-disclaimer {
        background-color: #FFF8E6;
        border: 1px solid #F5C26B;
        color: #664D03;
        padding: 10px 14px;
        border-radius: 6px;
        text-align: center;
        font-size: 0.88rem;
        font-weight: 600;
        margin-top: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-banner">SISTEM SOKONGAN KEPUTUSAN PENYELENGGARAAN RAMALAN SISTEM HIDRAULIK</div>',
    unsafe_allow_html=True,
)

# Inisialisasi st.session_state (D4 Bahagian 4.2.2)
if "diagnosis_state" not in st.session_state:
    st.session_state["diagnosis_state"] = None
if "last_error" not in st.session_state:
    st.session_state["last_error"] = None

# Semak ketersediaan artifak bagi setiap komponen
component_options = {}
for key, label in COMPONENTS.items():
    status_tag = "Aktif" if is_component_ready(key) else "Fasa Seterusnya"
    component_options[f"{label} — [{status_tag}]"] = key

# ===========================================================================
# BARIS 1: ZON A (INPUT DATA) & ZON B (HASIL DIAGNOSIS)
# ===========================================================================
col_a, col_b = st.columns([1.0, 1.35], gap="medium")

with col_a:
    with st.container(border=True):
        st.markdown('<div class="zone-header">A. INPUT DATA</div>', unsafe_allow_html=True)

        selected_display = st.selectbox(
            "Pilih Komponen Sasaran:",
            options=list(component_options.keys()),
            index=0,
        )
        selected_comp = component_options[selected_display]
        comp_ready = is_component_ready(selected_comp)

        if not comp_ready:
            st.info(
                f"Artifak model bagi komponen **{COMPONENTS[selected_comp]}** belum tersedia. "
                "Sila pilih komponen yang bertanda **[Aktif]**."
            )

        input_mode = st.radio(
            "Sumber Input:",
            options=["Rekod UCI", "Muat Naik CSV"],
            horizontal=True,
        )

        uci_df = get_cached_uci_features(UCI_FEATURES_PATH)
        selected_cycle_id = None
        uploaded_file = None

        if input_mode == "Rekod UCI":
            if uci_df is None:
                st.warning(
                    "Fail `data/features_uci.csv` belum tersedia. Sila jalankan buku nota "
                    "Google Colab D5 dan letakkan fail hasil eksport ke dalam folder `data/`."
                )
            else:
                cycle_ids = uci_df["cycle_id"].tolist()
                selected_cycle_id = st.selectbox(
                    "Pilih Indeks Kitaran UCI (`cycle_id`):",
                    options=cycle_ids,
                    index=0,
                )
        else:
            uploaded_file = st.file_uploader(
                "Muat Naik Fail CSV (1 rekod kitaran, 102 ciri statistik):",
                type=["csv"],
                help="Fail CSV berpengekodan UTF-8 dengan tepat 1 baris rekod dan 102 ciri wajib (cycle_id adalah pilihan).",
            )

        run_btn = st.button(
            "Jalankan Diagnosis",
            type="primary",
            use_container_width=True,
            disabled=not comp_ready,
        )

        # Pemprosesan apabila butang ditekan
        if run_btn and comp_ready:
            st.session_state["last_error"] = None

            # 1. Muatkan artifak model komponen
            try:
                model, metadata, scaler, explainer = get_cached_model_bundle(selected_comp)
            except Exception as exc:
                st.session_state["diagnosis_state"] = None
                st.session_state["last_error"] = f"Ralat artifak model: {exc}"
            else:
                # 2. Dapatkan & sahkan data input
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
                            # Kosongkan hasil diagnosis terdahulu jika input gagal pengesahan (D4 Jadual 4.7)
                            st.session_state["diagnosis_state"] = None
                            st.session_state["last_error"] = val_res.error_message
                        else:
                            raw_features_df = val_res.features_df
                            cid_txt = f" (cycle_id: {val_res.cycle_id})" if val_res.cycle_id else ""
                            record_label = f"Muat Naik CSV: {uploaded_file.name}{cid_txt}"

                # 3. Jalankan Diagnosis, SHAP & Carian Pangkalan Pengetahuan
                if raw_features_df is not None:
                    prepared_df = prepare_features_for_model(raw_features_df, metadata, scaler)
                    diag = run_diagnosis(model, metadata, prepared_df)

                    # Penerangan SHAP setempat (jika gagal, kekalkan hasil diagnosis)
                    local_shap, shap_err = compute_local_shap(
                        explainer=explainer,
                        prepared_df=prepared_df,
                        raw_df=raw_features_df,
                        predicted_class_idx=diag["predicted_class_index"],
                        metadata=metadata,
                        top_k=10,
                    )

                    # Ringkasan SHAP global
                    try:
                        global_shap = get_cached_global_shap(selected_comp)
                        global_shap_err = None
                    except Exception as exc:
                        global_shap = None
                        global_shap_err = f"Gagal memuatkan shap_global_summary.joblib: {exc}"

                    # Carian peraturan dalam rules_kb.json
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
        st.markdown('<div class="zone-header">B. HASIL DIAGNOSIS</div>', unsafe_allow_html=True)
        state = st.session_state["diagnosis_state"]

        if state is None:
            st.info("Pilih komponen serta sumber input di **Zon A**, kemudian tekan **Jalankan Diagnosis**.")
        else:
            diag = state["diagnosis"]
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Komponen / Rekod", diag["component_display_ms"], state["record_label"])
            with m2:
                st.metric(
                    "Keadaan Diramalkan",
                    f"Kelas {diag['original_label']}",
                    diag["condition_description_ms"],
                )
            with m3:
                prob_txt = (
                    f"{diag['max_probability'] * 100:.2f}%"
                    if diag["max_probability"] is not None
                    else "N/A"
                )
                st.metric("Kebarangkalian Kelas", prob_txt, f"Inferens: {diag['inference_time_s'] * 1000:.2f} ms")

            st.caption(
                f"**Model Terpilih:** {diag['selected_algorithm']}  |  "
                f"**Masa Inferens Model:** {diag['inference_time_s']:.4f} saat "
                f"({diag['inference_time_s'] * 1000:.2f} ms)"
            )

            if diag["probabilities"]:
                prob_df = pd.DataFrame(
                    [
                        {"Kelas Keadaan": k, "Kebarangkalian (%)": round(v * 100, 2)}
                        for k, v in diag["probabilities"].items()
                    ]
                )
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

# ===========================================================================
# BARIS 2: ZON C (SHAP SETEMPAT) & ZON D (SHAP GLOBAL)
# ===========================================================================
col_c, col_d = st.columns(2, gap="medium")

with col_c:
    with st.container(border=True):
        st.markdown('<div class="zone-header">C. PENERANGAN SHAP SETEMPAT</div>', unsafe_allow_html=True)
        state = st.session_state["diagnosis_state"]

        if state is None:
            st.caption("Sumbangan ciri bagi satu rekod terhadap kelas ramalan akan dipaparkan di sini.")
        elif state["local_shap_error"] or state["local_shap"] is None:
            st.warning(
                f"Amaran: {state['local_shap_error']} "
                "(Hasil diagnosis di Zon B tetap dikekalkan.)"
            )
        else:
            lshap = state["local_shap"]
            diag = state["diagnosis"]
            top_df = lshap["top_contributions"].iloc[::-1]

            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            colors = ["#C0392B" if v >= 0 else "#2980B9" for v in top_df["Nilai_SHAP"]]
            ax.barh(top_df["Ciri"], top_df["Nilai_SHAP"], color=colors)
            ax.axvline(0, color="#333333", linewidth=0.8)
            ax.set_xlabel(f"Nilai SHAP (Skala: {lshap['output_scale']})")
            ax.set_title(
                f"10 Ciri Utama bagi Kelas {diag['original_label']} ({diag['condition_description_ms']})",
                fontsize=9.5,
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                f"**Penerang:** {lshap['explainer_type']}  |  "
                f"**Masa Penjanaan SHAP:** {lshap['shap_time_s']:.4f} saat "
                f"({lshap['shap_time_s'] * 1000:.2f} ms). "
                "Bar merah meningkatkan skor ke arah kelas diramalkan; bar biru menurunkannya."
            )

with col_d:
    with st.container(border=True):
        st.markdown('<div class="zone-header">D. PENERANGAN SHAP GLOBAL</div>', unsafe_allow_html=True)
        state = st.session_state["diagnosis_state"]

        if state is None:
            st.caption("Ringkasan kepentingan ciri global (`shap_global_summary.joblib`) akan dipaparkan di sini.")
        elif state["global_shap_error"] or state["global_shap"] is None:
            st.warning(state["global_shap_error"] or "Ringkasan SHAP global tidak tersedia.")
        else:
            gshap = state["global_shap"]
            g_df = gshap["summary_df"].head(10).iloc[::-1]

            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            ax.barh(g_df["feature"], g_df["mean_abs_shap_overall"], color="#1F6F8B")
            ax.set_xlabel("Purata Nilai Mutlak SHAP (mean |SHAP|)")
            ax.set_title(
                f"10 Ciri Paling Berpengaruh Secara Global ({gshap.get('selected_algorithm', '')})",
                fontsize=9.5,
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                f"Dijana daripada {gshap.get('sample_size', 'N/A')} sampel set latihan. "
                "**Nota:** Nilai SHAP menerangkan sumbangan ciri kepada ramalan model dan bukan bukti punca kerosakan fizikal."
            )

# ===========================================================================
# BARIS 3: ZON E (CADANGAN TINDAKAN — PANGKALAN PENGETAHUAN rules_kb.json)
# ===========================================================================
with st.container(border=True):
    st.markdown(
        '<div class="zone-header">E. CADANGAN TINDAKAN (Pangkalan Pengetahuan — rules_kb.json)</div>',
        unsafe_allow_html=True,
    )
    state = st.session_state["diagnosis_state"]

    if state is None:
        st.caption("Cadangan pemeriksaan awal, sumber teknikal dan batasan penggunaan akan dipaparkan di sini.")
    else:
        kb_res = state["kb_result"]
        status = kb_res["status"]

        if status == "DITEMUI" and kb_res["rule"] is not None:
            rule = kb_res["rule"]
            st.success(f"**Status:** {status}  |  **ID Peraturan:** `{rule['rule_id']}`")
            st.markdown(f"**Penerangan Keadaan:** {rule['condition_description']}")
            st.markdown(f"**Cadangan Tindakan:** {rule['recommended_action']}")
            st.markdown(f"**Sumber Teknikal:** {rule['technical_source']}")
            st.markdown(f"**Batasan Penggunaan:** {rule['limitations']}")
        elif status == "TIADA_PERATURAN":
            st.warning(f"**Status:** `{status}` — {kb_res['message']}")
        else:
            st.error(f"**Status:** `{status}` — {kb_res['message']}")

# Peringatan Tetap (D4 Bahagian 4.6.1 Zon E)
st.markdown(
    '<div class="footer-disclaimer">'
    "Peringatan: Hasil diagnosis, penerangan SHAP dan cadangan tindakan berfungsi sebagai "
    "sokongan keputusan teknikal sahaja, dan bukannya arahan pembaikan automatik."
    "</div>",
    unsafe_allow_html=True,
)
