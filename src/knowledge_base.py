"""Lapisan Pangkalan Pengetahuan Berasaskan Peraturan (Knowledge Base Layer)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Tuple


def load_knowledge_base(kb_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Memuatkan rules_kb.json dan memulangkan ralat jika fail hilang atau rosak."""
    if not os.path.exists(kb_path):
        return None, f"Fail pangkalan pengetahuan tidak ditemui: {kb_path}"
    try:
        with open(kb_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
            return None, "Struktur fail rules_kb.json tidak sah (senarai 'rules' tidak ditemui)."
        return data, None
    except Exception as exc:
        return None, f"Fail rules_kb.json rosak atau gagal dihuraikan: {exc}"


def lookup_action_rule(
    kb_data: Optional[Dict[str, Any]],
    kb_load_error: Optional[str],
    component_name: str,
    original_label: Any,
) -> Dict[str, Any]:
    """
    Memadankan (component_name, original_label) dalam rules_kb.json.
    Memulangkan status dalaman:
      - DITEMUI
      - TIADA_PERATURAN
      - RALAT_KB
    """
    if kb_load_error is not None or kb_data is None:
        return {
            "status": "RALAT_KB",
            "message": (
                "Ralat teknikal berlaku semasa membaca fail pangkalan pengetahuan (rules_kb.json). "
                "Sila lakukan penilaian lanjut secara manual oleh pengguna teknikal."
            ),
            "technical_detail": kb_load_error,
            "rule": None,
        }

    comp_key = str(component_name).strip().lower()
    lbl_key = str(original_label).strip()

    matched_rule = None
    for rule in kb_data.get("rules", []):
        r_comp = str(rule.get("component_name", "")).strip().lower()
        r_lbl = str(rule.get("original_label", "")).strip()
        if r_comp == comp_key and r_lbl == lbl_key:
            matched_rule = rule
            break

    if matched_rule is None:
        return {
            "status": "TIADA_PERATURAN",
            "message": (
                f"Tiada peraturan cadangan tindakan yang sepadan ditemui bagi komponen '{component_name}' "
                f"dengan label keadaan '{original_label}'. Penilaian lanjut oleh jurutera atau juruteknik diperlukan."
            ),
            "rule": None,
        }

    # Semak integriti sumber teknikal (D4 Jadual 4.7)
    tech_source = str(matched_rule.get("technical_source", "")).strip()
    rec_action = str(matched_rule.get("recommended_action", "")).strip()
    if not tech_source or not rec_action:
        return {
            "status": "TIADA_PERATURAN",
            "message": (
                "Rekod peraturan ditemui tetapi maklumat sumber teknikal atau cadangan tidak lengkap. "
                "Sistem tidak memaparkan arahan khusus tanpa sokongan sumber; penilaian lanjut diperlukan."
            ),
            "rule": None,
        }

    return {
        "status": "DITEMUI",
        "message": "Peraturan cadangan tindakan yang disokong sumber teknikal berjaya dipadankan.",
        "rule": matched_rule,
    }
