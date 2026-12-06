import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

st.set_page_config(
    page_title="TransJakarta Density Forecast",
    layout="centered",
)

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

CATEGORICAL_COLS = ["tapInStopsName"]

HARI_MAP = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

TARGET_CANDIDATES = [
    "density",
    "kepadatan",
    "passenger_density",
    "tapInCount",
    "tap_in_count",
    "target",
    "y",
]


@st.cache_data(show_spinner="Memuat data halte...")
def load_stop_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["tapInStopsName", "tapInStopsLat", "tapInStopsLon"]).copy()
    df["tapInStopsName"] = df["tapInStopsName"].astype(str)
    if "stopStartSeq" not in df.columns:
        df["stopStartSeq"] = 0
    if "direction" not in df.columns:
        df["direction"] = 0.0
    if "isWeekend" not in df.columns and "tapInDayOfWeek" in df.columns:
        df["isWeekend"] = df["tapInDayOfWeek"].isin([5, 6]).astype(int)
    return df


def detect_target_col(df: pd.DataFrame, active_features: list[str]) -> str | None:
    for col in TARGET_CANDIDATES:
        if col in df.columns and col not in active_features:
            return col
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c not in active_features
    ]
    return numeric_cols[-1] if numeric_cols else None


@st.cache_resource(show_spinner="Melatih model XGBoost dari density_data.csv...")
def train_model_from_csv(df: pd.DataFrame):
    active_features = [c for c in FEATURE_COLS if c in df.columns]
    target_col = detect_target_col(df, active_features)
    if not target_col:
        raise ValueError("Kolom target kepadatan tidak ditemukan di density_data.csv.")

    train_df = df.dropna(subset=active_features + [target_col]).copy()
    X = train_df[active_features]
    y = pd.to_numeric(train_df[target_col], errors="coerce")
    valid_mask = y.notna()
    X = X.loc[valid_mask]
    y = y.loc[valid_mask]

    cat_cols = [c for c in CATEGORICAL_COLS if c in active_features]
    num_cols = [c for c in active_features if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )

    regressor = XGBRegressor(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", regressor),
        ]
    )
    pipeline.fit(X, y)
    return pipeline, active_features, target_col


def get_density_label(val: float) -> str:
    if val < 1.15:
        return "Rendah"
    elif val < 1.5:
        return "Sedang"
    return "Tinggi"


st.title("Prediksi Kepadatan Penumpang TransJakarta")

try:
    df = load_stop_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"File `{DATA_PATH}` tidak ditemukan di folder proyek.")
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat `{DATA_PATH}`: {e}")
    st.stop()

try:
    model, active_features, target_col = train_model_from_csv(df)
except Exception as e:
    st.error(f"Gagal melatih model dari `{DATA_PATH}`: {e}")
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

is_weekend = 1 if day_of_week in (5, 6) else 0
lat = float(stop_info["lat"])
lon = float(stop_info["lon"])
direction = float(stop_info["default_dir"])
stop_start_seq = int(stop_info["default_seq"])

if st.button("Prediksi Kepadatan", type="primary", use_container_width=True):
    row_data = {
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
    }
    input_df = pd.DataFrame([{k: row_data[k] for k in active_features}])

    try:
        pred_val = float(np.clip(model.predict(input_df)[0], 0.0, None))
        status = get_density_label(pred_val)
        st.success(f"**Estimasi Kepadatan: {pred_val:.2f}** — Kategori: **{status}**")

        hours = list(range(5, 22))
        profile_rows = []
        for h in hours:
            r = dict(row_data)
            r["tapInHour"] = h
            profile_rows.append({k: r[k] for k in active_features})

        profile_df = pd.DataFrame(profile_rows)
        profile_df["Prediksi"] = np.clip(model.predict(profile_df), 0.0, None)
        st.subheader(f"Profil Prediksi per Jam — {selected_stop}")
        st.line_chart(profile_df.set_index("tapInHour")["Prediksi"])
    except Exception as e:
        st.error(f"Terjadi error saat melakukan prediksi: {e}")