import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "dw_decay_ratio",
    "dw_slope_5m",
    "rh_excess_over_in",
    "rh_decay_ratio",
    "rh_out_slope_5m",
    "latent_heat_recovery",
    "out_slope_5m",
]

def _calc_mixing_ratio(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    es = 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))
    e = (rh_pct / 100.0) * es
    return 621.97 * e / (1013.25 - e)

def _calc_rh(temp_c: pd.Series, w_g_kg: pd.Series) -> pd.Series:
    es = 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))
    e = (w_g_kg * 1013.25) / (621.97 + w_g_kg)
    return (100.0 * e / es).clip(0.0, 100.0)

def extract_session_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.sort_values("t").reset_index(drop=True).copy()

    # Pastikan kolom suhu tersedia
    if "out" not in data.columns:
        data["out"] = 30.0
    if "in" not in data.columns:
        data["in"] = 27.0

    # Fallback mixing ratio (w) jika log lama hanya mencatat suhu & RH
    if "w_out" not in data.columns:
        if "rh_out" in data.columns:
            data["w_out"] = _calc_mixing_ratio(data["out"], data["rh_out"])
        else:
            data["w_out"] = 18.0

    if "w_in" not in data.columns:
        if "rh_in" in data.columns:
            data["w_in"] = _calc_mixing_ratio(data["in"], data["rh_in"])
        else:
            data["w_in"] = data["w_out"].iloc[:6].mean()

    # Fallback RH jika log hanya mencatat suhu & w_out/w_in
    if "rh_out" not in data.columns:
        data["rh_out"] = _calc_rh(data["out"], data["w_out"])
    if "rh_in" not in data.columns:
        data["rh_in"] = _calc_rh(data["in"], data["w_in"])

    # 1. Denoising sensor
    data["w_in_smooth"] = (
        data["w_in"].rolling(5, min_periods=1).median().ewm(span=8, adjust=False).mean()
    )
    data["w_out_smooth"] = data["w_out"].ewm(span=6, adjust=False).mean()
    data["dw_clean"] = data["w_out_smooth"] - data["w_in_smooth"]

    # 2. Rasio peluruhan penguapan (invarian mode kipas)
    valid_dw = np.where(data["t"] >= 180, data["dw_clean"], 0.0)
    dw_peak = pd.Series(valid_dw).cummax().clip(lower=0.5)
    data["dw_decay_ratio"] = (data["dw_clean"] / dw_peak).clip(0.0, 1.2)
    data["dw_slope_5m"] = data["dw_clean"].diff(60).fillna(0.0) / 5.0

    # 3. Dinamika kelembapan relatif terhadap inlet & puncak sesi
    rh_out_s = data["rh_out"].ewm(span=6, adjust=False).mean()
    rh_in_s = data["rh_in"].ewm(span=8, adjust=False).mean()
    data["rh_excess_over_in"] = rh_out_s - rh_in_s

    rh_peak = rh_out_s.cummax().clip(lower=1.0)
    data["rh_decay_ratio"] = (rh_out_s / rh_peak).clip(0.5, 1.05)
    data["rh_out_slope_5m"] = rh_out_s.diff(60).fillna(0.0) / 5.0

    # 4. Pemulihan kalor laten (out mendekati heat saat air habis)
    out_s = data["out"].ewm(span=6, adjust=False).mean()
    heat_s = data["heat"].ewm(span=6, adjust=False).mean() if "heat" in data.columns else out_s + 2.0
    out_init = out_s.iloc[:6].mean()
    denom = (heat_s - out_init).clip(lower=1.0)
    data["latent_heat_recovery"] = ((out_s - out_init) / denom).clip(0.0, 1.2)
    data["out_slope_5m"] = out_s.diff(60).fillna(0.0) / 5.0

    return data