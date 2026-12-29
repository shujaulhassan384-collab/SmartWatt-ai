import pickle
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="SmartWatt AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pkl"
FEATURES_PATH = BASE_DIR / "features.pkl"
DATA_PATH = BASE_DIR / "cleaned_dataset.csv"

FEATURE_FALLBACK = [
    "Hour",
    "Day",
    "Month",
    "DayOfWeek",
    "Residents_Synthetic",
    "Household_Size_Synthetic",
    "Temperature_C_Synthetic",
    "Humidity_Percent_Synthetic",
    "Peak_Hour_Synthetic",
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --canvas: #070A16;
  --window: #11131A;
  --window-2: #13161E;
  --card: #171A22;
  --card-hover: #1C2029;
  --line: #252A33;
  --line-soft: rgba(148,163,184,.10);
  --text: #F5F7FA;
  --muted: #A4A9B4;
  --micro: #747B87;
  --emerald: #10C98B;
  --cyan: #35C9F3;
  --purple: #A889F8;
  --amber: #F2B84B;
  --coral: #F06478;
}

html, body, [class*="css"] {
  font-family: "Inter", sans-serif;
}
html, body, .stApp {
  overflow-x: hidden;
  overflow-y: auto;
  height: auto;
  min-height: 100vh;
}
.stApp {
  background:
    radial-gradient(circle at 82% 10%, rgba(69,92,150,.10), transparent 28rem),
    linear-gradient(145deg, #050713 0%, #0A0F24 100%);
  color: var(--text);
}
[data-testid="stHeader"] {
  background: transparent;
  height: 0;
}
[data-testid="stToolbar"] { display: none; }
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {
  overflow: visible;
  height: auto;
  min-height: 100vh;
}
.block-container {
  max-width: 1160px;
  padding: 22px 22px 26px 22px;
  border: 1px solid rgba(129,140,248,.18);
  border-radius: 22px;
  background: #11131A;
  box-shadow: 0 24px 70px rgba(0,0,0,.38);
  overflow: visible;
}

[data-testid="stMain"] {
  background: transparent;
}
[data-testid="stMain"] .block-container {
  width: min(1160px, calc(100vw - 260px));
  max-width: 1160px;
  min-height: calc(100vh - 44px);
  padding: 22px 22px 26px;
  border: 1px solid rgba(129,140,248,.18);
  border-radius: 22px;
  background: #11131A;
  box-shadow: 0 24px 70px rgba(0,0,0,.38);
  overflow: visible;
}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {
  gap: .65rem;
}
[data-testid="stMain"] [data-testid="stHorizontalBlock"] {
  gap: .65rem;
}
[data-testid="stMain"] [data-testid="stColumn"] {
  min-width: 0;
}
.top-header,
.ref-card,
[data-testid="stVerticalBlockBorderWrapper"] {
  background-color: #171A21;
}
.top-header {
  border: 1px solid #252A33;
  border-radius: 10px;
}
.top-header,
[data-testid="stVerticalBlockBorderWrapper"] {
  box-sizing: border-box;
}

.reference-shell {
  min-height: calc(100vh - 44px);
  border: 1px solid rgba(129,140,248,.18);
  border-radius: 22px;
  background: #11131A;
  box-shadow: 0 24px 70px rgba(0,0,0,.38);
  overflow: visible;
  display: grid;
  grid-template-columns: 220px minmax(0,1fr);
}

[data-testid="stSidebar"] {
  width: 220px !important;
  min-width: 220px !important;
  max-width: 220px !important;
  background: #11131A;
  border-right: 1px solid #242831;
  padding: 16px 16px 12px;
}
[data-testid="stSidebarContent"] {
  width: 220px;
  background: #11131A;
  overflow-y: auto;
  max-height: 100vh;
}
section[data-testid="stSidebar"] > div:first-child {
  overflow-y: auto;
  max-height: 100vh;
}

.sidebar-brand {
  display: flex;
  align-items: center;
  gap: 9px;
  height: 42px;
  margin: 0 4px 9px;
}
.traffic-lights {
  display: flex;
  gap: 5px;
  margin-right: 8px;
}
.traffic-lights i {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: block;
}
.traffic-lights i:nth-child(1) { background: #EF6A6A; }
.traffic-lights i:nth-child(2) { background: #E3B54B; }
.traffic-lights i:nth-child(3) { background: #56C77A; }
.brand-name {
  color: #F7F8FA;
  font-size: 15px;
  font-weight: 700;
  letter-spacing: -.01em;
}
.brand-badge {
  margin-left: 2px;
  border-radius: 5px;
  background: #252A35;
  color: #C9CDD5;
  font-size: 7px;
  padding: 3px 5px;
  font-weight: 700;
  text-transform: uppercase;
}

[data-testid="stSidebar"] div.stButton > button {
  width: 100%;
  min-height: 38px;
  border: 1px solid transparent !important;
  border-radius: 8px !important;
  background: transparent !important;
  color: #858B96 !important;
  box-shadow: none !important;
  justify-content: flex-start !important;
  padding: 0 11px !important;
  font-size: 11px !important;
  font-weight: 550 !important;
  transition: background .16s ease, border-color .16s ease, color .16s ease;
  position: relative;
}
[data-testid="stSidebar"] div.stButton > button:hover {
  background: #171A21 !important;
  color: #F3F5F7 !important;
  border-color: #252A33 !important;
}
[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
  background: rgba(16,185,129,.14) !important;
  border: 1px solid rgba(16,185,129,.45) !important;
  color: #F9FAFB !important;
  box-shadow: inset 3px 0 0 #10B981 !important;
  font-weight: 650 !important;
}

.sidebar-nav-icon {
  width: 16px;
  margin-right: 8px;
  color: #7E8490;
  text-align: center;
  font-size: 12px;
}
.sidebar-group {
  color: #676D78;
  font-size: 8px;
  text-transform: uppercase;
  letter-spacing: .11em;
  margin: 12px 10px 5px;
  font-weight: 700;
}
.sidebar-profile {
  position: absolute;
  left: 16px;
  bottom: 14px;
  width: 188px;
  border: 1px solid #252A33;
  border-radius: 10px;
  background: #171A21;
  padding: 10px;
}
.support-card {
  border-top: 1px solid #252A33;
  margin-top: 8px;
  padding-top: 9px;
}

.main-workspace {
  min-width: 0;
  background: #11131A;
  padding: 10px 14px 12px;
}
.top-header {
  height: 58px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 1px solid #252A33;
  margin-bottom: 10px;
  padding: 0 2px;
}
.header-context {
  color: #777D89;
  font-size: 8px;
  margin-bottom: 3px;
  text-transform: uppercase;
  letter-spacing: .07em;
}
.header-title {
  color: #F4F6F8;
  font-size: 18px;
  line-height: 1;
  font-weight: 700;
}
.header-right {
  display: flex;
  align-items: center;
  gap: 10px;
  color: #9DA3AE;
  font-size: 9px;
}
.theme-mode {
  display: flex;
  align-items: center;
  gap: 7px;
  text-align: right;
}
.theme-track {
  width: 34px;
  height: 17px;
  border-radius: 999px;
  background: #303640;
  position: relative;
  border: 1px solid #3B414C;
}
.theme-track::after {
  content: "";
  position: absolute;
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: #F5F7FA;
  right: 3px;
  top: 2px;
}
.profile-chip {
  display: flex;
  align-items: center;
  gap: 7px;
  border-left: 1px solid #2A2F38;
  padding-left: 10px;
}
.avatar {
  width: 29px;
  height: 29px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  background: linear-gradient(135deg, #E3E5EB, #6D7481);
  color: #191C22;
  font-size: 9px;
  font-weight: 800;
}

.dashboard-grid {
  display: grid;
  grid-template-columns: 1fr 1.78fr;
  grid-template-rows: 146px 143px auto;
  gap: 10px;
}

.ref-card {
  background: linear-gradient(145deg, #171A21 0%, #151820 100%);
  border: 1px solid #222731;
  border-radius: 10px;
  padding: 14px;
  min-width: 0;
  overflow: visible;
  position: relative;
  transition: border-color .2s ease, transform .2s ease;
  font-variant-numeric: tabular-nums;
}
.ref-card:hover {
  background: #1A1D25;
  border-color: #303640;
  transform: translateY(-1px);
}
.ref-card, [data-testid="stMetric"], [data-testid="stDataFrame"] {
  font-variant-numeric: tabular-nums;
}
[data-testid="stVerticalBlockBorderWrapper"] {
  transition: border-color .2s ease, transform .2s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: #303640 !important;
  transform: translateY(-1px);
}
.card-label {
  color: #777D88;
  font-size: 8px;
  text-transform: uppercase;
  letter-spacing: .08em;
  font-weight: 700;
}
.card-title {
  color: #F2F4F7;
  font-size: 13px;
  font-weight: 650;
  margin-top: 3px;
}
.card-sub {
  color: #7E8490;
  font-size: 9px;
  margin-top: 4px;
}
.status-line {
  color: #9DA3AE;
  font-size: 9px;
  margin: 5px 0;
  white-space: nowrap;
}
.status-dot {
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  margin-right: 6px;
  background: var(--emerald);
  box-shadow: 0 0 8px rgba(16,201,139,.45);
}
.status-dot.amber { background: var(--amber); box-shadow: 0 0 8px rgba(242,184,75,.35); }
.status-dot.coral { background: var(--coral); box-shadow: 0 0 8px rgba(240,100,120,.35); }

.welcome-card {
  grid-column: 1;
  grid-row: 1;
  background:
    radial-gradient(circle at 85% 85%, rgba(168,137,248,.08), transparent 9rem),
    linear-gradient(145deg, #171A21 0%, #151820 100%);
}
.welcome-title {
  color: #F7F8FA;
  font-size: 20px;
  line-height: 1;
  font-weight: 700;
  margin: 8px 0 9px;
  max-width: 210px;
}

.telemetry-row {
  grid-column: 2;
  grid-row: 1;
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
}
.telemetry-card {
  padding: 12px;
}
.telemetry-main {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  min-height: 74px;
}
.telemetry-value {
  color: #F5F7FA;
  font-size: 23px;
  line-height: 1;
  font-weight: 700;
  margin-top: 8px;
}
.telemetry-unit {
  color: #747B87;
  font-size: 8px;
  margin-left: 3px;
}
.gauge-mini {
  width: 74px;
  height: 74px;
  margin: -7px -5px 0 0;
}
.utilization {
  height: 4px;
  border-radius: 999px;
  background: #292E37;
  overflow: hidden;
  margin-top: 7px;
}
.utilization-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #35C9F3, #A889F8);
}
.utilization-meta {
  display: flex;
  justify-content: space-between;
  color: #707784;
  font-size: 8px;
  margin-top: 5px;
}

.second-left {
  grid-column: 1;
  grid-row: 2;
  background:
    radial-gradient(circle at 20% 100%, rgba(53,201,243,.055), transparent 10rem),
    linear-gradient(145deg, #171A21 0%, #151820 100%);
}
.second-right {
  grid-column: 2;
  grid-row: 2;
  background:
    radial-gradient(circle at 85% 100%, rgba(168,137,248,.07), transparent 10rem),
    linear-gradient(145deg, #171A22 0%, #151820 100%);
}
.bottom-grid {
  grid-column: 1 / 3;
  grid-row: 3;
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
  min-height: 178px;
}
.bottom-card {
  padding: 14px;
  background:
    radial-gradient(circle at 82% 100%, rgba(168,137,248,.055), transparent 9rem),
    linear-gradient(145deg, #171A21 0%, #151820 100%);
}
.energy-orb {
  position: absolute;
  right: 12px;
  bottom: 12px;
  width: 76px;
  height: 76px;
  border-radius: 50%;
  background:
    radial-gradient(circle at 32% 28%, rgba(255,255,255,.78), rgba(53,201,243,.42) 12%, transparent 28%),
    radial-gradient(circle at 65% 72%, rgba(168,137,248,.42), transparent 45%),
    linear-gradient(145deg, #35C9F3, #5B50E6 58%, #171A57);
  box-shadow:
    inset -10px -12px 18px rgba(7,10,22,.52),
    inset 7px 8px 15px rgba(255,255,255,.10),
    0 14px 28px rgba(53,201,243,.12);
  transform: rotateX(12deg) rotateY(-16deg);
}
.energy-orb::after {
  content: "";
  position: absolute;
  width: 92px;
  height: 28px;
  left: -8px;
  bottom: 8px;
  border: 1px solid rgba(53,201,243,.30);
  border-radius: 50%;
  transform: rotate(-18deg);
  box-shadow: 0 0 12px rgba(53,201,243,.10);
}


.ghost-action,
div.stButton > button,
div.stDownloadButton > button {
  border: 1px solid #303640 !important;
  border-radius: 8px !important;
  background: #1B1F27 !important;
  color: #F1F3F6 !important;
  min-height: 30px;
  height: 30px;
  padding: 0 12px !important;
  font-size: 9px !important;
  font-weight: 650 !important;
  transition: .14s ease;
}
div.stButton > button:hover,
div.stDownloadButton > button:hover {
  background: #222731 !important;
  border-color: #414855 !important;
  transform: translateY(-1px);
}
div.stButton > button[kind="primary"],
div.stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #34D399 0%, #10C98B 100%) !important;
  border: none !important;
  color: #07120D !important;
  box-shadow: 0 6px 16px rgba(16,201,139,.14);
}
.card-action {
  position: absolute;
  right: 12px;
  bottom: 11px;
}

.toggle-row {
  display: grid;
  grid-template-columns: 1fr auto;
  align-items: center;
  min-height: 27px;
  color: #A2A7B1;
  font-size: 9px;
  border-bottom: 1px solid rgba(148,163,184,.055);
}
.toggle-row:last-child { border-bottom: 0; }
.mini-toggle {
  width: 31px;
  height: 17px;
  border-radius: 999px;
  background: #303640;
  position: relative;
}
.mini-toggle.on { background: #35C9F3; }
.mini-toggle.on::after,
.mini-toggle::after {
  content: "";
  position: absolute;
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: #F7F8FA;
  top: 3px;
  right: 3px;
}
.mini-toggle::after { right: 17px; background: #A5AAB4; }

div[data-testid="stMetric"] {
  background: #171A22;
  border: 1px solid #252A33;
  border-radius: 10px;
  padding: 12px;
  font-variant-numeric: tabular-numbers;
}
div[data-testid="stDataFrame"], .stTable {
  border: 1px solid #252A33;
  border-radius: 8px;
  overflow: visible;
  font-variant-numeric: tabular-nums;
}
small, p, label { color: #A4A9B4; }

@media (max-width: 980px) {
  .reference-shell { grid-template-columns: 190px minmax(0,1fr); }
  [data-testid="stSidebar"] { width:190px !important; min-width:190px !important; max-width:190px !important; }
  .dashboard-grid { grid-template-columns: .95fr 1.55fr; }
  .card-value, .telemetry-value { font-size:20px; }
}
</style>
"""


class ModelLoadError(Exception):
    def __init__(self, summary, technical_trace):
        super().__init__(summary)
        self.summary = summary
        self.technical_trace = technical_trace


@st.cache_data(show_spinner=False)
def load_data():
    if not DATA_PATH.exists():
        return pd.DataFrame()
    data = pd.read_csv(DATA_PATH)
    if "Date_Time" in data:
        data["Date_Time"] = pd.to_datetime(data["Date_Time"], errors="coerce")
        data["Hour"] = data["Date_Time"].dt.hour
        data["Day"] = data["Date_Time"].dt.day
        data["Month"] = data["Date_Time"].dt.month
        data["DayOfWeek"] = data["Date_Time"].dt.day_of_week
    for column in data.columns:
        if "kW" in column or "kWh" in column or "_Synthetic" in column:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


@st.cache_resource(show_spinner=False)
def load_model_artifacts():
    features = None
    feature_trace = ""
    model = None
    model_trace = ""
    try:
        features = list(joblib.load(FEATURES_PATH))
    except Exception:
        feature_trace = "joblib/features.pkl:\n" + traceback.format_exc()
        try:
            with open(FEATURES_PATH, "rb") as stream:
                features = list(pickle.load(stream))
            feature_trace = ""
        except Exception:
            feature_trace += "\n\npickle/features.pkl:\n" + traceback.format_exc()
    try:
        model = joblib.load(MODEL_PATH)
    except Exception:
        model_trace = "joblib/best_model.pkl:\n" + traceback.format_exc()
        try:
            with open(MODEL_PATH, "rb") as stream:
                model = pickle.load(stream)
            model_trace = ""
        except Exception:
            model_trace += "\n\npickle/best_model.pkl:\n" + traceback.format_exc()
    if model is None:
        return None, [], feature_trace, ModelLoadError(
            "AI model unavailable in the current Python/scikit-learn runtime.",
            model_trace,
        )
    if features is None:
        data = load_data()
        features = [column for column in FEATURE_FALLBACK if column in data.columns]
        if not features:
            return model, [], feature_trace, ModelLoadError(
                "Feature metadata unavailable and no dataset fallback is usable.",
                feature_trace or "No feature fallback was available.",
            )
    if not features:
        return model, [], feature_trace, ModelLoadError(
            "features.pkl contains no usable feature names.",
            feature_trace or "Empty feature list.",
        )
    return model, features, feature_trace, None


def median_features(data, features):
    values = {}
    for feature in features:
        if feature in data:
            median = pd.to_numeric(data[feature], errors="coerce").median()
            values[feature] = float(median) if pd.notna(median) else 1.0
        else:
            values[feature] = 1.0
    return values


@st.cache_data(show_spinner=False)
def compute_kpi_metrics(data, monthly_budget):
    usage = pd.to_numeric(data["Usage_kW"], errors="coerce").dropna() if "Usage_kW" in data else pd.Series(dtype=float)
    consumption = pd.to_numeric(data["Consumption_kWh"], errors="coerce").dropna() if "Consumption_kWh" in data else pd.Series(dtype=float)
    tariffs = pd.to_numeric(data["Tariff_Rate_PKR_per_kWh_Assumed"], errors="coerce").dropna() if "Tariff_Rate_PKR_per_kWh_Assumed" in data else pd.Series(dtype=float)
    tariff = float(tariffs.median()) if not tariffs.empty else 50.0
    total_kwh = float(consumption.sum()) if not consumption.empty else float(usage.sum())
    projected_bill = total_kwh * tariff
    baseline = float(usage.quantile(.25)) if not usage.empty else 0.0
    peak = float(usage.max()) if not usage.empty else 0.0
    forecast = float(usage.tail(720).mean()) if not usage.empty else 0.0
    stability = max(
        0.0,
        min(
            100.0,
            100.0 - (float(usage.std()) / max(float(usage.mean()), .001)) * 20,
        ),
    ) if not usage.empty else 96.0
    demand_limit = max(peak, baseline, .001)
    return {
        "usage": usage,
        "consumption": consumption,
        "tariff": tariff,
        "total_kwh": total_kwh,
        "projected_bill": projected_bill,
        "baseline": baseline,
        "peak": peak,
        "forecast": forecast,
        "stability": stability,
        "demand_utilization": min(100.0, baseline / demand_limit * 100),
        "forecast_utilization": min(100.0, forecast / demand_limit * 100),
        "budget_utilization": min(100.0, projected_bill / max(float(monthly_budget), .001) * 100),
    }


@st.cache_data(show_spinner=False)
def compute_daily_chart_data(data):
    required = {"Date_Time", "Usage_kW"}
    if not required.issubset(data.columns):
        return pd.DataFrame(columns=["Date_Time", "Usage_kW", "Predicted"])
    trend = (
        data.dropna(subset=["Date_Time", "Usage_kW"])
        .sort_values("Date_Time")
        .set_index("Date_Time")
        .resample("D")["Usage_kW"]
        .mean()
        .reset_index()
    )
    if trend.empty:
        return pd.DataFrame(columns=["Date_Time", "Usage_kW", "Predicted"])
    trend["Predicted"] = trend["Usage_kW"].rolling(7, min_periods=1).mean()
    if len(trend) > 366:
        trend = trend.iloc[::max(1, len(trend) // 366)].copy()
    return trend


@st.cache_data(show_spinner=False)
def compute_hourly_usage(data):
    if "Hour" not in data or "Usage_kW" not in data:
        return pd.DataFrame(columns=["Hour", "Usage_kW"])
    return data.groupby("Hour", as_index=False)["Usage_kW"].mean()


def prepare_input(values, features):
    missing = [name for name in features if name not in values]
    if missing:
        raise ValueError("Missing model features: " + ", ".join(missing))
    frame = pd.DataFrame([{name: float(values[name]) for name in features}], columns=features)
    if frame.shape != (1, len(features)):
        raise ValueError(f"Unexpected input shape {frame.shape}; expected (1, {len(features)}).")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Prediction inputs contain NaN or infinite values.")
    return frame


def friendly_feature_label(feature):
    labels = {
        "Hour": "Time of day (hour)",
        "Day": "Day of month",
        "Month": "Month",
        "DayOfWeek": "Day of week",
        "Residents_Synthetic": "People living at home",
        "Household_Size_Synthetic": "Home size / rooms",
        "Temperature_C_Synthetic": "Outdoor temperature (°C)",
        "Humidity_Percent_Synthetic": "Humidity (%)",
        "Peak_Hour_Synthetic": "Peak-hour use (0 = No, 1 = Yes)",
    }
    return labels.get(feature, feature.replace("_", " "))


def predict_usage(model, features, values):
    frame = prepare_input(values, features)
    output = model.predict(frame)
    if len(output) != 1:
        raise ValueError(f"Model returned {len(output)} predictions; expected exactly one.")
    prediction = float(output[0])
    if not np.isfinite(prediction):
        raise ValueError("Model returned a NaN or infinite forecast.")
    return max(0.0, prediction)


def chart_layout(fig, height=220):
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=12, t=24, b=18),
        font=dict(family="Inter", size=9, color="#747B87"),
        legend=dict(orientation="h", y=1.08, x=0),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#252A33", zeroline=False)
    return fig


def gauge(value, maximum, color="#35C9F3"):
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=value,
        gauge={
            "shape": "angular",
            "axis": {"range": [0, maximum], "visible": False},
            "bar": {"color": color, "thickness": .20},
            "bgcolor": "#292E37",
            "borderwidth": 0,
            "steps": [{"range": [0, maximum], "color": "#1D222A"}],
        },
    ))
    fig.update_layout(
        height=72,
        margin=dict(l=8, r=8, t=4, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#F5F7FA"),
    )
    return fig


def compact_status_gauge(value, maximum, status="Normal"):
    maximum = max(float(maximum), 1.0)
    value = max(0.0, float(value))
    ratio = min(value / maximum, 1.0)
    if ratio >= .80:
        color = "#EF4444"
    elif ratio >= .55:
        color = "#F59E0B"
    else:
        color = "#10B981"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={
            "font": {"size": 18, "color": "#F5F7FA", "family": "Inter"},
            "suffix": "",
        },
        gauge={
            "shape": "angular",
            "axis": {"range": [0, maximum], "visible": True,
                     "tickfont": {"size": 8, "color": "#747B87"}},
            "bar": {"color": color, "thickness": .18},
            "bgcolor": "#252A33",
            "borderwidth": 0,
            "steps": [
                {"range": [0, maximum * .55], "color": "rgba(16,185,129,.12)"},
                {"range": [maximum * .55, maximum * .80], "color": "rgba(245,158,11,.12)"},
                {"range": [maximum * .80, maximum], "color": "rgba(239,68,68,.12)"},
            ],
        },
    ))
    fig.update_layout(
        height=130,
        margin=dict(l=10, r=10, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#F5F7FA"),
    )
    return fig, ratio * 100.0, color


def build_home_3d_visual(value, maximum, accent="#35C9F3"):
    value = max(0.0, float(value))
    maximum = max(float(maximum), 1.0)
    ratio = min(value / maximum, 1.0)
    theta = np.linspace(0, 2 * np.pi, 32)
    radius = 1.0
    ring_x = radius * np.cos(theta)
    ring_y = radius * np.sin(theta)
    ring_z = np.sin(theta * 2) * .06

    inner_theta = np.linspace(0, 2 * np.pi * ratio, 24)
    inner_x = .68 * np.cos(inner_theta)
    inner_y = .68 * np.sin(inner_theta)
    inner_z = np.sin(inner_theta * 2) * .09

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=ring_x,
        y=ring_y,
        z=ring_z,
        mode="lines",
        line=dict(color="#30364A", width=5),
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter3d(
        x=inner_x,
        y=inner_y,
        z=inner_z,
        mode="lines",
        line=dict(color=accent, width=8),
        hovertemplate="Utilization %{customdata:.0f}%<extra></extra>",
        customdata=np.full(len(inner_x), ratio * 100),
    ))
    fig.update_layout(
        height=72,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor="rgba(0,0,0,0)",
            camera=dict(eye=dict(x=1.35, y=1.35, z=.55)),
        ),
    )
    return fig


def build_3d_orbit(values, title="Load Orbit"):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        values = np.array([0.0, 1.0])
    points = values[-24:]
    theta = np.linspace(0, 2 * np.pi, len(points))
    scale = np.maximum(points, 0.0)
    if scale.max() > scale.min():
        radius = 1.1 + (scale - scale.min()) / (scale.max() - scale.min())
    else:
        radius = np.ones(len(points))
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    z = np.linspace(-0.8, 0.8, len(points))

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="lines+markers",
        line=dict(color="#35C9F3", width=4),
        marker=dict(
            size=3,
            color=z,
            colorscale=[[0, "#6D5DF6"], [0.5, "#35C9F3"], [1, "#10C98B"]],
            showscale=False,
        ),
        hovertemplate="Orbit load: %{text:.3f}<extra></extra>",
        text=points,
        name=title,
    ))
    fig.update_layout(
        height=92,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor="rgba(0,0,0,0)",
            camera=dict(eye=dict(x=1.35, y=1.35, z=.9)),
        ),
    )
    return fig


def build_3d_load_surface(trend):
    if trend.empty:
        trend = pd.DataFrame({"Date_Time": pd.date_range("2026-01-01", periods=7),
                              "Usage_kW": np.linspace(1, 2, 7)})
    z = np.asarray(trend["Usage_kW"].fillna(0).to_numpy(dtype=float))
    z = z[-14:] if len(z) > 14 else z
    x = np.arange(len(z))
    y = np.array([0.0, 1.0])
    z_grid = np.vstack([z, z * 0.92])
    fig = go.Figure(go.Surface(
        x=x,
        y=y,
        z=z_grid,
        colorscale=[
            [0, "#171F45"],
            [.45, "#4F46E5"],
            [1, "#35C9F3"],
        ],
        showscale=False,
        opacity=.88,
        hovertemplate="Day %{x}<br>Load %{z:.3f} kW<extra></extra>",
    ))
    fig.update_layout(
        height=100,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor="rgba(0,0,0,0)",
            camera=dict(eye=dict(x=1.45, y=1.25, z=.9)),
        ),
    )
    return fig


def build_appliance_3d(filtered):
    plot_data = filtered.copy().sort_values("Monthly kWh", ascending=False).head(6)
    if plot_data.empty:
        plot_data = pd.DataFrame({
            "Appliance": ["No appliances"],
            "Monthly kWh": [0.0],
            "Wattage kW": [0.0],
        })

    x = np.arange(len(plot_data))
    y = np.zeros(len(plot_data))
    z = plot_data["Monthly kWh"].to_numpy(dtype=float)
    z_max = max(float(np.max(z)) * 1.12, 1.0)
    colors = np.array(["#35C9F3", "#A889F8", "#10C98B", "#F2B84B", "#F06478", "#818CF8"])

    fig = go.Figure()
    for index, row in plot_data.reset_index(drop=True).iterrows():
        height = max(float(row["Monthly kWh"]), 0.0)
        x0, x1 = index - .34, index + .34
        y0, y1 = -.34, .34
        z0, z1 = 0.0, height
        fig.add_trace(go.Mesh3d(
            x=[x0,x1,x1,x0, x0,x1,x1,x0],
            y=[y0,y0,y1,y1, y0,y0,y1,y1],
            z=[z0,z0,z0,z0, z1,z1,z1,z1],
            i=[0,0,0, 4,4,4, 0,0,0, 1,1,1],
            j=[1,2,3, 5,6,7, 1,4,3, 2,5,6],
            k=[2,3,1, 6,7,5, 4,5,7, 6,7,5],
            opacity=.82,
            color=colors[index % len(colors)],
            flatshading=True,
            hovertemplate=f"{row['Appliance']}<br>{height:.1f} kWh/month<extra></extra>",
            showlegend=False,
        ))

    fig.update_layout(
        height=330,
        margin=dict(l=0, r=0, t=25, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(
                title="",
                tickvals=x,
                ticktext=[name[:12] for name in plot_data["Appliance"]],
                tickfont=dict(color="#747B87", size=8),
                visible=True,
                showgrid=False,
                zeroline=False,
            ),
            yaxis=dict(visible=False),
            zaxis=dict(
                title=dict(text="Monthly kWh", font=dict(color="#747B87", size=9)),
                tickfont=dict(color="#747B87", size=8),
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="#252A33",
                zeroline=False,
                range=[0, z_max],
            ),
            bgcolor="rgba(0,0,0,0)",
            camera=dict(eye=dict(x=1.55, y=1.25, z=.95)),
        ),
    )
    return fig


def render_header(title, model_ready):
    status = "AI Model Ready" if model_ready else "Diagnostic Mode"
    st.markdown(
        '<div class="top-header">'
        '<div><div class="header-context">SMARTWATT AI / YOUR HOUSE</div>'
        f'<div class="header-title">{title}</div></div>'
        '<div class="header-right">'
        f'<div class="profile-chip"><span class="status-dot {"amber" if not model_ready else ""}"></span>'
        f'<div><div style="color:#E3E5EB;font-size:9px;font-weight:650">{status}</div></div></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_dashboard(data, model, features):
    render_header("Home", model is not None)
    metrics = compute_kpi_metrics(data, float(st.session_state.get("monthly_budget", 5000.0)))
    usage = metrics["usage"]
    tariff = metrics["tariff"]
    total_kwh = metrics["total_kwh"]
    projected_bill = metrics["projected_bill"]
    baseline = metrics["baseline"]
    peak = metrics["peak"]
    forecast = metrics["forecast"]
    stability = metrics["stability"]
    utilization_values = [
        metrics["demand_utilization"],
        metrics["forecast_utilization"],
        metrics["budget_utilization"],
    ]

    top_left, top_right = st.columns([.92, 1.82], gap="small")
    with top_left:
        st.markdown(
            '<div class="ref-card welcome-card" style="height:146px">'
            '<div class="card-label">WELCOME HOME</div>'
            '<div class="welcome-title">Your energy looks stable</div>'
            '<div class="status-line"><span class="status-dot"></span>Temperature · comfortable range</div>'
            f'<div class="status-line"><span class="status-dot amber"></span>Usage health · {stability:.1f}% stable</div>'
            f'<div class="status-line"><span class="status-dot coral"></span>{"Peak usage needs review" if peak > baseline * 2 else "No urgent usage alerts"}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with top_right:
        a, b, c = st.columns(3)
        telemetry = [
            ("USUAL DEMAND", baseline, peak if peak > 0 else 1.0, "kW", "Running smoothly"),
            ("TOMORROW'S FORECAST", forecast, max(1.0, peak), "kWh", "Looking good"),
            ("ENERGY USED", projected_bill, float(st.session_state.get("monthly_budget", 5000.0)), "Rs.", "Within budget"),
        ]
        for column, (title, value, maximum, unit, status), utilization_percent in zip(
            [a, b, c], telemetry, utilization_values
        ):
            with column:
                gauge_fig, _, gauge_color = compact_status_gauge(value, maximum)
                with st.container(border=True):
                    st.markdown(
                        f'<div class="card-label">{title}</div>'
                        f'<div class="card-sub"><span class="status-dot"></span>{status}</div>',
                        unsafe_allow_html=True,
                    )
                    st.plotly_chart(gauge_fig, use_container_width=True)
                    st.markdown(
                        f'<div class="utilization"><div class="utilization-fill" '
                        f'style="width:{min(utilization_percent,100):.0f}%;background:{gauge_color}"></div></div>'
                        f'<div class="utilization-meta"><span>utilization</span><b>{utilization_percent:.0f}%</b></div>',
                        unsafe_allow_html=True,
                    )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    mid_left, mid_right = st.columns([.92, 1.82], gap="small")
    with mid_left:
        temp = pd.to_numeric(data["Temperature_C_Synthetic"], errors="coerce").median() if "Temperature_C_Synthetic" in data else 30.0
        temp = float(temp) if pd.notna(temp) else 30.0
        humidity = pd.to_numeric(data["Humidity_Percent_Synthetic"], errors="coerce").median() if "Humidity_Percent_Synthetic" in data else 55.0
        humidity = float(humidity) if pd.notna(humidity) else 55.0
        cooling_demand = max(0.0, temp - 24.0)
        forecast_trend = "Rising" if forecast >= baseline else "Stable"
        with st.container(border=True):
            st.markdown('<div class="card-label">WEATHER & FORECAST</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Temperature", f"{temp:.1f} °C")
            c2.metric("Humidity", f"{humidity:.0f}%")
            c3.metric("Cooling Demand", f"{cooling_demand:.1f} °C")
            st.caption(f"Forecast trend: {forecast_trend} · use this with the 24-hour load outlook.")
    with mid_right:
        with st.container(border=True):
            st.markdown(
                '<div style="display:flex;justify-content:space-between">'
                '<div><div class="card-label">DAILY ENERGY & CHARGES</div>'
                f'<div class="card-title" style="font-size:19px">{forecast:.3f} kWh forecast</div></div>'
                f'<div style="text-align:right"><div style="color:#35C9F3;font-size:9px">↑ Peak {peak:.2f} kW</div>'
                f'<div style="color:#A889F8;font-size:9px;margin-top:5px">↓ Rs. {tariff:.2f}/kWh</div></div></div>',
                unsafe_allow_html=True,
            )
            if "Date_Time" in data and "Usage_kW" in data:
                trend = compute_daily_chart_data(data)
                if not trend.empty:
                    chart = go.Figure()
                    chart.add_trace(go.Scatter(
                        x=trend["Date_Time"], y=trend["Usage_kW"],
                        mode="lines", name="Actual Usage",
                        line=dict(color="#35C9F3", width=2),
                        fill="tozeroy", fillcolor="rgba(53,201,243,.06)",
                        hovertemplate="%{x|%d %b}<br>Actual %{y:.3f} kWh<extra></extra>",
                    ))
                    chart.add_trace(go.Scatter(
                        x=trend["Date_Time"], y=trend["Predicted"],
                        mode="lines", name="AI Predicted",
                        line=dict(color="#A889F8", width=2),
                        hovertemplate="%{x|%d %b}<br>AI %{y:.3f} kWh<extra></extra>",
                    ))
                    chart.update_layout(
                        height=220,
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        margin=dict(l=10, r=10, t=8, b=8),
                        font=dict(family="Inter", size=9, color="#747B87"),
                        legend=dict(orientation="h", y=1.06, x=0),
                        hovermode="x unified",
                    )
                    chart.update_xaxes(showgrid=False, zeroline=False)
                    chart.update_yaxes(gridcolor="rgba(148,163,184,0.1)", zeroline=False)
                    st.plotly_chart(chart, use_container_width=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    one, two, three = st.columns(3, gap="small")
    with one:
        st.markdown(
            '<div class="ref-card bottom-card" style="height:178px">'
            '<div class="card-label">AI Prediction</div>'
            '<div class="card-title" style="margin-top:18px">Plan for tomorrow</div>'
            '<div class="card-sub" style="max-width:180px">Choose a normal, off-peak, or heavy-use day</div>'
            '<div class="energy-orb"></div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Try a forecast  ›", key="dashboard_ai", use_container_width=True):
            st.session_state["active_page"] = "AI Prediction"
            st.session_state["main_navigation"] = "◈  AI Prediction"
            st.rerun()
    with two:
        st.markdown(
            '<div class="ref-card bottom-card" style="height:178px">'
            '<div class="card-label">Bill Calculator</div>'
            '<div class="card-title" style="margin-top:18px">Estimate my bill</div>'
            f'<div class="card-sub">About Rs. {projected_bill:,.0f} this month</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Calculate  ›", key="dashboard_bill", use_container_width=True):
            st.session_state["active_page"] = "Bill Calculator"
            st.session_state["tool_navigation"] = "▣  Bill Calculator"
            st.rerun()
    with three:
        st.markdown(
            '<div class="ref-card bottom-card" style="height:178px">'
            '<div class="card-label">Appliance Check</div>'
            '<div class="card-title" style="margin-top:18px">Review high-use devices</div>'
            '<div class="card-sub">See estimated appliance cost and energy sharing</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Review appliances  ›", key="dashboard_appliances", use_container_width=True):
            st.session_state["active_page"] = "Appliances"
            st.session_state["tool_navigation"] = "◉  Appliances"
            st.rerun()


def render_ai_prediction(data, model, features):
    render_header("AI Prediction", model is not None)
    if model is None:
        st.markdown('<div class="ref-card"><div class="card-label">Diagnostic Mode</div>'
                    '<div class="card-title">AI prediction unavailable</div></div>', unsafe_allow_html=True)
        return

    defaults = median_features(data, features)
    left, right = st.columns([1, 1], gap="small")
    with left:
        st.markdown('<div class="ref-card"><div class="card-label">Scenario</div><div class="card-title">Prediction Inputs</div>', unsafe_allow_html=True)
        preset_columns = st.columns(3)
        presets = {
            "Off-Peak": {"Hour": 3.0, "Temperature_C_Synthetic": 24.0, "Peak_Hour_Synthetic": 0.0},
            "Typical": {"Hour": 12.0, "Temperature_C_Synthetic": 30.0, "Peak_Hour_Synthetic": 0.0},
            "Heavy AC": {"Hour": 18.0, "Temperature_C_Synthetic": 38.0, "Peak_Hour_Synthetic": 1.0},
        }
        for column, (name, preset) in zip(preset_columns, presets.items()):
            if column.button(name, use_container_width=True):
                for feature, value in preset.items():
                    if feature in features:
                        st.session_state[f"prediction_{feature}"] = float(value)

        with st.form("prediction_form"):
            values = {}
            for feature in features:
                key = f"prediction_{feature}"
                if key not in st.session_state:
                    st.session_state[key] = defaults[feature]
                values[feature] = st.number_input(
                    friendly_feature_label(feature),
                    key=key,
                    format="%.2f",
                )
            tariff_mode = st.selectbox("Tariff Mode", ["Flat Rate", "Time-of-Use", "Tiered Slab"])
            run = st.form_submit_button("Run AI Prediction", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "ai_prediction" not in st.session_state:
        try:
            st.session_state["ai_prediction"] = predict_usage(model, features, values)
        except Exception as error:
            st.session_state["ai_prediction"] = 0.0
            st.error(str(error))
    prediction = float(st.session_state["ai_prediction"])

    if run:
        try:
            prediction = predict_usage(model, features, values)
            st.session_state["ai_prediction"] = prediction
            tariff_values = pd.to_numeric(data["Tariff_Rate_PKR_per_kWh_Assumed"], errors="coerce").dropna() if "Tariff_Rate_PKR_per_kWh_Assumed" in data else pd.Series(dtype=float)
            tariff = float(tariff_values.median()) if not tariff_values.empty else 50.0
            st.session_state["prediction_history"].insert(0, {
                "Timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                "Scenario": tariff_mode,
                "Predicted kWh": round(prediction, 3),
                "Estimated Rs.": round(prediction * tariff, 2),
            })
            st.session_state["prediction_history"] = st.session_state["prediction_history"][:20]
        except Exception as error:
            st.error(str(error))

    tariff_values = pd.to_numeric(data["Tariff_Rate_PKR_per_kWh_Assumed"], errors="coerce").dropna() if "Tariff_Rate_PKR_per_kWh_Assumed" in data else pd.Series(dtype=float)
    tariff = float(tariff_values.median()) if not tariff_values.empty else 50.0
    average = pd.to_numeric(data["Usage_kW"], errors="coerce").mean() if "Usage_kW" in data else 0.0
    with right:
        st.markdown(
            '<div class="ref-card">'
            '<div class="card-label">AI Forecast</div>'
            f'<div class="telemetry-value" style="font-size:36px;margin-top:14px">{prediction:.3f} kWh</div>'
            f'<div class="card-sub">Estimated bill · Rs. {prediction * tariff:,.2f}</div>'
            f'<div class="card-sub">Average comparison · {prediction - float(average):+.3f} kW</div>',
            unsafe_allow_html=True,
        )
        fig = gauge(prediction, max(5.0, prediction * 1.35), "#35C9F3")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    factors = [-20, 0, 20, 40]
    delta_columns = st.columns(4)
    for column, factor in zip(delta_columns, factors):
        if column.button(f"{factor:+d}%" if factor else "Current", use_container_width=True):
            st.session_state["sensitivity_factor"] = factor
    factor = st.session_state.get("sensitivity_factor", 0)
    sensitivity = [prediction * (1 + f / 100.0) for f in factors]
    fig = go.Figure(go.Bar(
        x=["-20%", "Current", "+20%", "+40%"],
        y=sensitivity,
        marker_color=["#10C98B", "#35C9F3", "#A889F8", "#F06478"],
        text=[f"{value:.3f}" for value in sensitivity],
        textposition="outside",
    ))
    st.plotly_chart(chart_layout(fig, 280), use_container_width=True)

    st.markdown('<div class="ref-card"><div class="card-label">Prediction History</div>', unsafe_allow_html=True)
    history = pd.DataFrame(st.session_state["prediction_history"])
    if not history.empty:
        st.dataframe(history, use_container_width=True, hide_index=True)
        st.download_button(
            "Download CSV",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="smartwatt_prediction_history.csv",
            mime="text/csv",
        )
    else:
        st.caption("No prediction runs in this session.")
    st.markdown('</div>', unsafe_allow_html=True)


def render_analytics(data):
    render_header("Energy Analytics", True)
    if data.empty:
        st.warning("cleaned_dataset.csv is unavailable.")
        return
    filtered = data.copy()
    if "Date_Time" in data:
        valid = data["Date_Time"].dropna()
        if not valid.empty:
            selected = st.slider(
                "Date range",
                min_value=valid.min().date(),
                max_value=valid.max().date(),
                value=(valid.min().date(), valid.max().date()),
            )
            filtered = data[
                (data["Date_Time"].dt.date >= selected[0])
                & (data["Date_Time"].dt.date <= selected[1])
            ].copy()

    usage = pd.to_numeric(filtered["Usage_kW"], errors="coerce").dropna() if "Usage_kW" in filtered else pd.Series(dtype=float)
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Load", f"{usage.mean():.3f} kW" if not usage.empty else "N/A")
    c2.metric("Peak Load", f"{usage.max():.3f} kW" if not usage.empty else "N/A")
    c3.metric("Records", f"{len(filtered):,}")

    left, right = st.columns(2)
    if "Hour" in filtered and "Usage_kW" in filtered:
        hourly = compute_hourly_usage(filtered)
        fig = go.Figure(go.Scatter(
            x=hourly["Hour"], y=hourly["Usage_kW"], mode="lines+markers",
            line=dict(color="#35C9F3", width=2),
            fill="tozeroy", fillcolor="rgba(53,201,243,.06)",
        ))
        left.plotly_chart(chart_layout(fig), use_container_width=True)
    if "Usage_kW" in filtered:
        fig = go.Figure(go.Histogram(x=usage, nbinsx=40, marker_color="#A889F8"))
        right.plotly_chart(chart_layout(fig), use_container_width=True)


def calculate_bill(units, tariff, fixed, peak_surcharge, tax_enabled, tax_pct, limits, rates):
    units = max(0.0, float(units))
    remaining = units
    energy = 0.0
    rows = []
    for index, (limit, rate) in enumerate(zip(limits, rates), start=1):
        if remaining <= 0:
            break
        allocated = min(remaining, limit)
        cost = allocated * rate
        energy += cost
        rows.append([f"Slab {index}", allocated, rate, cost])
        remaining -= allocated
    peak = units * peak_surcharge
    tax = (energy + fixed + peak) * tax_pct / 100.0 if tax_enabled else 0.0
    total = energy + fixed + peak + tax
    return energy, fixed, peak, tax, total, pd.DataFrame(
        rows, columns=["Slab", "Units", "Rate Rs./kWh", "Cost Rs."]
    )


def render_bill_calculator(data):
    render_header("Bill Calculator", True)
    default_tariff = 50.0
    if "Tariff_Rate_PKR_per_kWh_Assumed" in data:
        values = pd.to_numeric(data["Tariff_Rate_PKR_per_kWh_Assumed"], errors="coerce").dropna()
        if not values.empty:
            default_tariff = float(values.median())
    left, right = st.columns([1, 1.25], gap="small")
    with left:
        st.markdown('<div class="ref-card"><div class="card-label">Tariff Inputs</div>', unsafe_allow_html=True)
        units = st.number_input("Monthly consumption kWh", 0.0, 100000.0, 250.0, 10.0)
        tariff = st.number_input("Base tariff Rs./kWh", 0.0, 500.0, default_tariff, 1.0)
        fixed = st.number_input("Fixed charge Rs.", 0.0, 10000.0, 275.0, 25.0)
        peak = st.number_input("Peak surcharge Rs./kWh", 0.0, 100.0, 3.20, .10)
        tax_enabled = st.toggle("Enable tax", value=True)
        tax_pct = st.number_input("Tax percentage", 0.0, 100.0, 18.0, 1.0)
        limits = [
            st.number_input("Slab 1 units", 1.0, 100000.0, 100.0, 10.0),
            st.number_input("Slab 2 units", 1.0, 100000.0, 100.0, 10.0),
            st.number_input("Slab 3 units", 1.0, 100000.0, 100.0, 10.0),
            st.number_input("Slab 4 units", 1.0, 100000.0, 400.0, 10.0),
            float("inf"),
        ]
        rates = [
            st.number_input("Slab 1 rate", 0.0, 500.0, tariff * .449, 1.0),
            st.number_input("Slab 2 rate", 0.0, 500.0, tariff * .578, 1.0),
            st.number_input("Slab 3 rate", 0.0, 500.0, tariff * .662, 1.0),
            st.number_input("Slab 4 rate", 0.0, 500.0, tariff * .760, 1.0),
            st.number_input("Above slab 4 rate", 0.0, 500.0, tariff * .855, 1.0),
        ]
        st.markdown('</div>', unsafe_allow_html=True)

    energy, fixed, peak_cost, tax, total, slab_df = calculate_bill(
        units, tariff, fixed, peak, tax_enabled, tax_pct, limits, rates
    )
    with right:
        st.markdown(
            '<div class="ref-card">'
            '<div class="card-label">Estimated Bill</div>'
            f'<div class="telemetry-value" style="font-size:32px;margin-top:12px">Rs. {total:,.2f}</div>'
            f'<div class="card-sub">{units:,.1f} kWh monthly consumption</div></div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Energy", f"Rs. {energy:,.2f}")
        c2.metric("Fixed + Peak", f"Rs. {fixed + peak_cost:,.2f}")
        c3.metric("Tax", f"Rs. {tax:,.2f}")
        st.markdown('<div class="ref-card" style="margin-top:8px"><div class="card-label">Slab Breakdown</div>', unsafe_allow_html=True)
        st.dataframe(slab_df, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
        summary = pd.DataFrame([
            ["Units kWh", units],
            ["Energy Rs.", energy],
            ["Fixed charge Rs.", fixed],
            ["Peak surcharge Rs.", peak_cost],
            ["Tax Rs.", tax],
            ["Estimated bill Rs.", total],
        ], columns=["Item", "Value"])
        st.download_button(
            "Export Bill Report",
            data=summary.to_csv(index=False).encode("utf-8"),
            file_name="smartwatt_bill_summary.csv",
            mime="text/csv",
        )


def render_appliances(data):
    render_header("Appliance Monitoring", True)
    zone = st.segmented_control("Zone", ["Living Room", "HVAC", "Kitchen", "Laundry"], default="HVAC")
    status_filter = st.selectbox("Status", ["All", "Active", "Standby", "High Load"])
    appliances = pd.DataFrame([
        ["Air Conditioner", "HVAC", 1.5, 8, "Active"],
        ["Refrigerator", "Kitchen", .20, 24, "Active"],
        ["Kitchen Appliances", "Kitchen", 1.2, 3, "Standby"],
        ["Washer", "Laundry", .8, 2, "Standby"],
        ["Living Room AC", "Living Room", 1.2, 6, "High Load"],
        ["Ceiling Fans", "Living Room", .18, 10, "Active"],
    ], columns=["Appliance", "Zone", "Wattage kW", "Hours / Day", "Status"])
    filtered = appliances[
        (appliances["Zone"] == zone)
        & ((appliances["Status"] == status_filter) if status_filter != "All" else np.ones(len(appliances), dtype=bool))
    ].copy()
    if filtered.empty:
        filtered = appliances.copy()
    tariff_values = pd.to_numeric(data["Tariff_Rate_PKR_per_kWh_Assumed"], errors="coerce").dropna() if "Tariff_Rate_PKR_per_kWh_Assumed" in data else pd.Series(dtype=float)
    tariff = float(tariff_values.median()) if not tariff_values.empty else 50.0
    filtered["Monthly kWh"] = filtered["Wattage kW"] * filtered["Hours / Day"] * 30
    filtered["Monthly Cost Rs."] = filtered["Monthly kWh"] * tariff
    left, right = st.columns([1.2, .8], gap="small")
    with left:
        st.markdown('<div class="ref-card"><div class="card-label">3D Monthly Load</div>', unsafe_allow_html=True)
        st.plotly_chart(build_appliance_3d(filtered), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="ref-card"><div class="card-label">Appliance Cost</div>', unsafe_allow_html=True)
        st.dataframe(filtered[["Appliance", "Status", "Monthly kWh", "Monthly Cost Rs."]], use_container_width=True, hide_index=True)
        highest = filtered.sort_values("Monthly kWh", ascending=False).iloc[0]
        possible_saving = highest["Wattage kW"] * tariff * 30 * .10
        st.markdown(
            f'<div class="status-line"><span class="status-dot"></span>'
            f'Highest load: <b>{highest["Appliance"]}</b></div>'
            f'<div class="status-line"><span class="status-dot amber"></span>'
            f'Est. 10% saving: <b>Rs. {possible_saving:,.0f}/month</b></div>',
            unsafe_allow_html=True,
        )
        st.toggle("Enable scheduling recommendation", value=True)
        st.markdown('</div>', unsafe_allow_html=True)


def render_insights(data):
    render_header("Energy Insights", True)
    usage = pd.to_numeric(data["Usage_kW"], errors="coerce").dropna() if "Usage_kW" in data else pd.Series(dtype=float)
    temp = pd.to_numeric(data["Temperature_C_Synthetic"], errors="coerce").dropna() if "Temperature_C_Synthetic" in data else pd.Series(dtype=float)
    peak = float(usage.max()) if not usage.empty else 0.0
    average = float(usage.mean()) if not usage.empty else 0.0
    median_temp = float(temp.median()) if not temp.empty else 0.0
    c1, c2, c3 = st.columns(3)
    c1.metric("Peak Load", f"{peak:.3f} kW")
    c2.metric("Average Load", f"{average:.3f} kW")
    c3.metric("Median Temperature", f"{median_temp:.1f} °C")
    st.markdown(
        '<div class="ref-card"><div class="card-label">Optimization Feed</div>'
        '<div class="status-line"><span class="status-dot"></span>Approved · Review appliance schedules</div>'
        '<div class="status-line"><span class="status-dot amber"></span>Peak · Shift heavy loads outside 18:00–22:00</div>'
        '<div class="status-line"><span class="status-dot coral"></span>Alert · Confirm high-load devices</div></div>',
        unsafe_allow_html=True,
    )


st.markdown(CSS, unsafe_allow_html=True)
data = load_data()
model, features, feature_debug, model_error = load_model_artifacts()
model_ready = model_error is None and model is not None

st.sidebar.markdown(
    '<div class="sidebar-brand">'
    '<div class="traffic-lights"><i></i><i></i><i></i></div>'
    '<div class="brand-name">SMARTWATT</div><span class="brand-badge">AI</span>'
    '</div>',
    unsafe_allow_html=True,
)

if "monthly_budget" not in st.session_state:
    st.session_state["monthly_budget"] = 5000.0
st.session_state["monthly_budget"] = st.sidebar.number_input(
    "Monthly budget limit (Rs.)",
    min_value=1.0,
    value=float(st.session_state["monthly_budget"]),
    step=500.0,
)

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Home"
active_page = st.session_state["active_page"]

st.sidebar.markdown('<div class="sidebar-group">Main</div>', unsafe_allow_html=True)
main_nav = [
    ("⌂  Home", "Home"),
    ("◈  AI Prediction", "AI Prediction"),
    ("⌁  Energy Analytics", "Energy Analytics"),
]
for label, page_name in main_nav:
    if st.sidebar.button(
        label,
        key=f"nav_{page_name}",
        use_container_width=True,
        type="primary" if active_page == page_name else "secondary",
    ):
        st.session_state["active_page"] = page_name
        st.rerun()

st.sidebar.markdown('<div class="sidebar-group">Tools</div>', unsafe_allow_html=True)
tool_nav = [
    ("▣  Bill Calculator", "Bill Calculator"),
    ("◉  Appliances", "Appliances"),
    ("✦  Insights", "Insights"),
]
for label, page_name in tool_nav:
    if st.sidebar.button(
        label,
        key=f"nav_{page_name}",
        use_container_width=True,
        type="primary" if active_page == page_name else "secondary",
    ):
        st.session_state["active_page"] = page_name
        st.rerun()

if model_error:
    st.markdown(
        f'<div class="ref-card" style="border-color:rgba(242,184,75,.25);">'
        f'<span class="status-dot amber"></span><b>Diagnostic Mode</b> · {model_error.summary}</div>',
        unsafe_allow_html=True,
    )
    with st.expander("Model Diagnostics"):
        st.code(model_error.technical_trace, language="text")
elif feature_debug:
    st.markdown('<div class="ref-card"><span class="status-dot amber"></span><b>Diagnostic Mode</b> · Feature fallback active.</div>', unsafe_allow_html=True)
    with st.expander("Model Diagnostics"):
        st.code(feature_debug, language="text")

if active_page == "Home":
    render_dashboard(data, model, features)
elif active_page == "AI Prediction":
    render_ai_prediction(data, model, features)
elif active_page == "Energy Analytics":
    render_analytics(data)
elif active_page == "Bill Calculator":
    render_bill_calculator(data)
elif active_page == "Appliances":
    render_appliances(data)
else:
    render_insights(data)
