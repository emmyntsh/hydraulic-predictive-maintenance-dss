"""Lapisan Pengesahan Data (Data Validation Layer) bagi input CSV ciri statistik."""

from __future__ import annotations

import io
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


class ValidationResult:
    def __init__(
        self,
        is_valid: bool,
        error_message: Optional[str] = None,
        features_df: Optional[pd.DataFrame] = None,
        cycle_id: Optional[str] = None,
    ) -> None:
        self.is_valid = is_valid
        self.error_message = error_message
        self.features_df = features_df
        self.cycle_id = cycle_id


def validate_uploaded_csv(
    file_bytes: bytes,
    required_features: List[str],
) -> ValidationResult:
    """
    Mengesahkan fail CSV input pengguna berdasarkan keperluan D4 Jadual 4.2:
    - Fail CSV berpengekodan UTF-8
    - Tepat 1 baris rekod data (tidak termasuk pengepala)
    - Mengandungi kesemua 102 ciri wajib daripada metadata.json
    - Tiada lajur tambahan selain cycle_id (pilihan)
    - Tiada nilai kosong, NaN, bukan berangka atau infiniti (tiada imputasi automatik)
    """
    # 1. Semak pengekodan UTF-8 & bacaan CSV
    try:
        decoded_text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return ValidationResult(
            is_valid=False,
            error_message="Fail CSV tidak menggunakan pengekodan UTF-8 yang sah. Sila simpan fail dalam format CSV (UTF-8).",
        )

    try:
        df = pd.read_csv(io.StringIO(decoded_text))
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            error_message=f"Fail CSV gagal dibaca atau format tidak sah: {exc}",
        )

    # 2. Semak bilangan baris (tepat 1 rekod)
    if len(df) == 0:
        return ValidationResult(
            is_valid=False,
            error_message="Fail CSV tidak mengandungi sebarang rekod data. Sila muat naik fail dengan tepat satu (1) baris kitaran.",
        )
    if len(df) != 1:
        return ValidationResult(
            is_valid=False,
            error_message=f"Fail CSV mengandungi {len(df)} baris rekod. Sistem hanya menerima tepat satu (1) baris rekod kitaran bagi setiap muat naik.",
        )

    # 3. Semak lajur wajib dan lajur tambahan selain cycle_id
    uploaded_cols = list(df.columns)
    required_set = set(required_features)
    allowed_set = required_set | {"cycle_id"}

    missing_cols = [c for c in required_features if c not in df.columns]
    if missing_cols:
        preview = ", ".join(missing_cols[:8])
        more = f" (+{len(missing_cols) - 8} lagi)" if len(missing_cols) > 8 else ""
        return ValidationResult(
            is_valid=False,
            error_message=f"Fail CSV kekurangan {len(missing_cols)} ciri wajib: {preview}{more}.",
        )

    extra_cols = [c for c in uploaded_cols if c not in allowed_set]
    if extra_cols:
        preview = ", ".join(extra_cols[:8])
        return ValidationResult(
            is_valid=False,
            error_message=f"Lajur tambahan tidak dibenarkan selain 'cycle_id': {preview}. Sila buang lajur luar sebelum memuat naik.",
        )

    # Ekstrak cycle_id jika disertakan (akan diabaikan semasa inferens)
    cycle_id = None
    if "cycle_id" in df.columns:
        raw_cid = df["cycle_id"].iloc[0]
        if pd.notna(raw_cid):
            cycle_id = str(raw_cid)

    # 4. Susun ciri mengikut urutan metadata.json dan semak kesahihan nilai berangka
    feat_df = df[required_features].copy()

    # Semak nilai kosong / NaN sebelum penukaran
    nan_cols = feat_df.columns[feat_df.isna().any()].tolist()
    if nan_cols:
        preview = ", ".join(nan_cols[:8])
        return ValidationResult(
            is_valid=False,
            error_message=f"Fail CSV mengandungi nilai kosong atau NaN pada ciri: {preview}. Imputasi automatik tidak dibenarkan.",
        )

    # Semak semua nilai adalah berangka dan terhingga
    non_numeric_cols = []
    inf_cols = []
    for col in required_features:
        val = feat_df[col].iloc[0]
        try:
            num_val = float(val)
        except (ValueError, TypeError):
            non_numeric_cols.append(col)
            continue
        if np.isnan(num_val):
            nan_cols.append(col)
        elif np.isinf(num_val):
            inf_cols.append(col)
        else:
            feat_df[col] = num_val

    if non_numeric_cols:
        preview = ", ".join(non_numeric_cols[:8])
        return ValidationResult(
            is_valid=False,
            error_message=f"Nilai bukan berangka dikesan pada ciri: {preview}. Semua 102 ciri mestilah berbentuk berangka.",
        )
    if nan_cols:
        preview = ", ".join(nan_cols[:8])
        return ValidationResult(
            is_valid=False,
            error_message=f"Nilai NaN dikesan pada ciri: {preview}. Semua 102 ciri mestilah lengkap.",
        )
    if inf_cols:
        preview = ", ".join(inf_cols[:8])
        return ValidationResult(
            is_valid=False,
            error_message=f"Nilai tidak terhingga (inf/-inf) dikesan pada ciri: {preview}.",
        )

    return ValidationResult(
        is_valid=True,
        features_df=feat_df.astype(float),
        cycle_id=cycle_id,
    )
