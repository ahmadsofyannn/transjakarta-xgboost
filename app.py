import pickle

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="TransJakarta Density Forecast",
    layout="centered",
)

MODEL_PATH = "density_model.pkl"
DATA_PATH = "density_data.csv"

FEATURE_COLS = [
    "tapInYear",
    "tapInMonth",
    "tapInDate",
    "tapInHour",
    "tapInDayOfWeek",
    "isWeekend",
    "tapInStopsName",
    "tapInStopsLat",
    "tapInStopsLon",
    "direction",
    "stopStartSeq",
]

HARI_MAP = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}


@st.cache_resource(show_spinner="Memuat model density_model.pkl...")
def load_model(path: str):
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


@st.cache_data(show_spinner="Memuat data halte...")
def load_stop_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["tapInStopsName", "tapInStopsLat", "tapInStopsLon"]).copy()
    df["tapInStopsName"] = df["tapInStopsName"].astype(str)
    if "stopStartSeq" not in df.columns:
        df["stopStartSeq"] = 0
    if "direction" not in df.columns:
        df["direction"] = 0.0
    return df


def get_density_label(val: float) -> str:
    if val < 1.15:
        return "Rendah"
    elif val < 1.5:
        return "Sedang"
    return "Tinggi"


st.title("Prediksi Kepadatan Penumpang TransJakarta")

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File `{MODEL_PATH}` tidak ditemukan di folder proyek.")
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat `{MODEL_PATH}`: {e}")
    st.stop()

try:
    df = load_stop_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"File `{DATA_PATH}` tidak ditemukan di folder proyek.")
    st.stop()

stop_summary = (
    df.groupby("tapInStopsName", as_index=False)
    .agg(
        lat=("tapInStopsLat", "median"),
        lon=("tapInStopsLon", "median"),
        default_dir=("direction", lambda s: float(s.mode().iloc[0]) if not s.mode().empty else 0.0),
        default_seq=("stopStartSeq", lambda s: int(s.mode().iloc[0]) if not s.mode().empty else 0),
    )
    .sort_values("tapInStopsName")
)
stop_list = stop_summary["tapInStopsName"].tolist()
stop_lookup = stop_summary.set_index("tapInStopsName").to_dict("index")

default_stop = "BNN LRT" if "BNN LRT" in stop_lookup else stop_list[0]
selected_stop = st.selectbox(
    "Halte Tap-In",
    options=stop_list,
    index=stop_list.index(default_stop),
)
stop_info = stop_lookup[selected_stop]

default_year = (
    int(df["tapInYear"].mode().iloc[0])
    if "tapInYear" in df.columns and not df["tapInYear"].dropna().empty
    else 2023
)
default_month = (
    int(df["tapInMonth"].mode().iloc[0])
    if "tapInMonth" in df.columns and not df["tapInMonth"].dropna().empty
    else 4
)

col1, col2, col3 = st.columns(3)
with col1:
    tap_year = st.number_input("Tahun", min_value=2020, max_value=2030, value=default_year, step=1)
    tap_month = st.number_input("Bulan", min_value=1, max_value=12, value=default_month, step=1)

with col2:
    tap_date = st.number_input("Tanggal", min_value=1, max_value=31, value=1, step=1)
    tap_hour = st.selectbox(
        "Jam",
        options=list(range(24)),
        format_func=lambda h: f"{h:02d}:00",
        index=8,
    )

with col3:
    day_of_week = st.selectbox(
        "Hari",
        options=list(HARI_MAP.keys()),
        format_func=lambda d: HARI_MAP[d],
        index=0,
    )

# Nilai otomatis di belakang layar untuk fitur yang tidak ditampilkan di UI
is_weekend = 1 if day_of_week in (5, 6) else 0
lat = float(stop_info["lat"])
lon = float(stop_info["lon"])
direction = float(stop_info["default_dir"])
stop_start_seq = int(stop_info["default_seq"])

if st.button("Prediksi Kepadatan", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "tapInYear": int(tap_year),
        "tapInMonth": int(tap_month),
        "tapInDate": int(tap_date),
        "tapInHour": int(tap_hour),
        "tapInDayOfWeek": int(day_of_week),
        "isWeekend": int(is_weekend),
        "tapInStopsName": str(selected_stop),
        "tapInStopsLat": lat,
        "tapInStopsLon": lon,
        "direction": direction,
        "stopStartSeq": stop_start_seq,
    }])[FEATURE_COLS]

    try:
        pred_val = float(np.clip(model.predict(input_df)[0], 0.0, None))
        status = get_density_label(pred_val)
        st.success(f"**Estimasi Kepadatan: {pred_val:.2f}** — Kategori: **{status}**")

        hours = list(range(5, 22))
        profile_df = pd.DataFrame([{
            "tapInYear": int(tap_year),
            "tapInMonth": int(tap_month),
            "tapInDate": int(tap_date),
            "tapInHour": h,
            "tapInDayOfWeek": int(day_of_week),
            "isWeekend": int(is_weekend),
            "tapInStopsName": str(selected_stop),
            "tapInStopsLat": lat,
            "tapInStopsLon": lon,
            "direction": direction,
            "stopStartSeq": stop_start_seq,
        } for h in hours])[FEATURE_COLS]

        profile_df["Prediksi"] = np.clip(model.predict(profile_df), 0.0, None)
        st.subheader(f"Profil Prediksi per Jam — {selected_stop}")
        st.line_chart(profile_df.set_index("tapInHour")["Prediksi"])
    except Exception as e:
        st.error(f"Terjadi error saat melakukan prediksi: {e}")