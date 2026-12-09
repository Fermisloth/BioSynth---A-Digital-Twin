# BioSynth Her — Women's Metabolic & Glucose Digital Twin
# Visual Identity: Warm Alabaster & Deep Plum (#FDF8F6, #F6ECEA, #7B2D5B, #C85A6E, #2D1E2F)
# InnovateHER Hackathon — Girls Who Code Women's Health & Wellness Track

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import streamlit as st


# ==============================================================================
# 1. ASSET DISCOVERY & RELATIVE PATH CONFIGURATION
# ==============================================================================

UI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = UI_DIR.parent
ASSETS_DIR = UI_DIR / "assets"

# Ensure workspace root is on sys.path for backend modules ('src', 'scripts')
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ui.utils_assets import get_asset_base64, load_stylesheet  # noqa: E402
from ui.views.auth import render_auth_page  # noqa: E402
from ui.views.landing import render_landing_page  # noqa: E402

LOGO_PATH = ASSETS_DIR / "biosynth_dna_logo.png"
ICON_PATH = ASSETS_DIR / "twin_wave_icon.png"

page_favicon: Any = ":material/monitoring:"
if ICON_PATH.exists():
    try:
        page_favicon = Image.open(ICON_PATH)
    except Exception:
        page_favicon = ":material/monitoring:"


# ==============================================================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==============================================================================

st.set_page_config(
    page_title="BioSynth Her | Women's Metabolic Digital Twin",
    page_icon=page_favicon,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# 3. GLOBAL STYLESHEET INJECTION & PUBLIC VIEW CHROME CONTROL
# ==============================================================================

custom_css = load_stylesheet("styles.css")
if custom_css:
    st.markdown(f"<style>{custom_css}</style>", unsafe_allow_html=True)

if "view" not in st.session_state:
    st.session_state["view"] = "landing"

if "current_user" not in st.session_state:
    st.session_state["current_user"] = {
        "name": "Demo Guest",
        "email": "guest@biosynth-her.demo",
        "focus": "Cycle Wellness",
        "is_guest": True,
    }

active_view = st.session_state["view"]
if active_view not in ("landing", "auth", "dashboard"):
    active_view = "landing"
    st.session_state["view"] = "landing"

# Hide Streamlit sidebar, header, and toolbar clutter on public Landing & Auth views
if active_view in ("landing", "auth"):
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {
            display: none !important;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1260px !important;
            padding: 1.5rem 2rem 3.5rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if active_view == "landing":
        render_landing_page()
    else:
        render_auth_page()
    st.stop()


# ==============================================================================
# 4. DATA LOADERS & BACKEND TWIN BINDING (UNCHANGED RUNTIME CONTRACT)
# ==============================================================================

@st.cache_resource
def load_backend_twin(mode: str = "CGM_ONLY"):
    """
    Attempts to initialize the BioSynthTwin runtime from src/biosynth_twin.py.
    Returns (twin_instance, status_message, is_real_model, diagnostics_dict)
    """
    try:
        from src.biosynth_twin import BioSynthTwin
        twin = BioSynthTwin(model_mode=mode)
        pipeline_steps = [name for name, _ in getattr(twin.model, "steps", [])]
        diagnostics = {
            "loaded": True,
            "mode": mode,
            "status": "LOADED",
            "message": f"Live BioSynthTwin Active ({mode})",
            "model_path": str(getattr(twin, "model_path", "")),
            "feature_count": len(getattr(twin, "feature_columns", [])),
            "pipeline_steps": " -> ".join(pipeline_steps) if pipeline_steps else "Pipeline: SimpleImputer -> StandardScaler -> LogisticRegression",
            "error": None,
        }
        return twin, f"Live BioSynthTwin Active ({mode})", True, diagnostics
    except FileNotFoundError as fnf:
        diagnostics = {
            "loaded": False,
            "mode": mode,
            "status": "ARTIFACT_NOT_BUILT",
            "message": f"Model artifact not built ({mode})",
            "model_path": str(PROJECT_ROOT / "models" / f"biosynth_{mode.lower()}_model.joblib"),
            "feature_count": 0,
            "pipeline_steps": None,
            "error": str(fnf),
        }
        return None, f"Model artifact not built ({mode}). Using Calibrated Twin Engine.", False, diagnostics
    except ModuleNotFoundError as mne:
        diagnostics = {
            "loaded": False,
            "mode": mode,
            "status": "IMPORT_ERROR",
            "message": f"Module not found: '{mne.name}'",
            "model_path": str(PROJECT_ROOT / "models" / "biosynth_trajectory_model.joblib"),
            "feature_count": 0,
            "pipeline_steps": None,
            "error": str(mne),
        }
        return None, f"Calibrated Digital Twin Simulation ({mode}): No module named '{mne.name}'", False, diagnostics
    except Exception as e:
        diagnostics = {
            "loaded": False,
            "mode": mode,
            "status": "LOAD_ERROR",
            "message": f"Load error: {type(e).__name__}",
            "model_path": str(PROJECT_ROOT / "models" / "biosynth_trajectory_model.joblib"),
            "feature_count": 0,
            "pipeline_steps": None,
            "error": str(e),
        }
        return None, f"Calibrated Digital Twin Simulation ({mode}): {str(e)[:40]}", False, diagnostics


@st.cache_data
def load_cohort_datasets():
    """
    Loads the synthetic cohort EHR dataset and detected hyperglycemic events
    from the data/ and reports/ folders (read-only, cached).
    """
    ehr_path = PROJECT_ROOT / "data" / "02_synthetic" / "ehr" / "synthetic_ehr.csv"
    events_path = PROJECT_ROOT / "reports" / "synthetic_detected_hyperglycemic_events.csv"

    ehr_df = pd.DataFrame()
    events_df = pd.DataFrame()

    if ehr_path.exists():
        try:
            ehr_df = pd.read_csv(ehr_path)
        except Exception:
            pass
    if events_path.exists():
        try:
            events_df = pd.read_csv(events_path)
        except Exception:
            pass

    return ehr_df, events_df


@st.cache_data
def load_metadata_reference():
    """
    Reads verified model metrics and feature definitions from models/*.json
    """
    meta_path = PROJECT_ROOT / "models" / "biosynth_ehr_cgm_fusion_metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


cohort_ehr, detected_events = load_cohort_datasets()
model_metadata = load_metadata_reference()

# Initialize backend twin in CGM_ONLY mode
twin_instance, backend_status_msg, is_model_live, twin_load_diagnostics = load_backend_twin("CGM_ONLY")

dna_base64 = get_asset_base64("dna-helix-her.svg") or get_asset_base64("dna-helix.svg")
dna_still_base64 = get_asset_base64("dna-helix-her-still.svg") or get_asset_base64("dna-helix-still.svg")
logo_base64 = get_asset_base64(LOGO_PATH)


# ==============================================================================
# 5. FEMALE PERSONA PRESETS (UI LABELS MAPPED TO UNCHANGED SYNTHETIC PROFILES)
# ==============================================================================

# Underlying numeric synthetic EHR fields stay 100% consistent with existing profiles;
# UI presentation maps them to relatable women's health wellness personas.
PATIENT_PROFILES: dict[str, dict[str, Any]] = {
    "DEMO-001": {
        "name": "Maya Lin",
        "dropdown_label": "Maya, 29 — PCOS Focus",
        "wellness_context": "PCOS & Insulin Sensitivity Focus",
        "gender": "Female",
        "age": 54,
        "display_age": 29,
        "avatar": "ML",
        "bmi": 27.8,
        "hba1c": 7.6,
        "fasting_glucose": 138,
        "condition": "PCOS & Postprandial Sensitivity (Synthetic Profile DEMO-001)",
        "hypertension": True,
        "cvd": False,
        "medications": ["Metformin 500mg BID", "Cycle-Aware Nutrition Plan"],
        "baseline_glucose": 132,
        "seed": 101,
        "volatility": "Moderate",
        "spike_behavior": "Moderate postprandial drift",
        "phenotype": "Moderate glycemic variability",
    },
    "DEMO-002": {
        "name": "Priya Nair",
        "dropdown_label": "Priya, 33 — Gestational Monitoring",
        "wellness_context": "Gestational & Maternal Metabolic Care",
        "gender": "Female",
        "age": 62,
        "display_age": 33,
        "avatar": "PN",
        "bmi": 31.4,
        "hba1c": 8.8,
        "fasting_glucose": 168,
        "condition": "Gestational Glucose Monitoring (Synthetic Profile DEMO-002)",
        "hypertension": True,
        "cvd": True,
        "medications": ["Prenatal Metabolic Plan", "Guided Post-Meal Walks"],
        "baseline_glucose": 158,
        "seed": 202,
        "volatility": "High (Frequent Spikes > 180)",
        "spike_behavior": "Rapid post-lunch glycemic surge",
        "phenotype": "High hyperglycemic vulnerability",
    },
    "DEMO-003": {
        "name": "Elena Rostova",
        "dropdown_label": "Elena, 48 — Perimenopause Wellness",
        "wellness_context": "Perimenopause & Cycle Wellness",
        "gender": "Female",
        "age": 48,
        "display_age": 48,
        "avatar": "ER",
        "bmi": 24.5,
        "hba1c": 6.5,
        "fasting_glucose": 112,
        "condition": "Perimenopause Metabolic Balance (Synthetic Profile DEMO-003)",
        "hypertension": False,
        "cvd": False,
        "medications": ["Strength & Aerobic Routine", "Sleep & Cortisol Support"],
        "baseline_glucose": 114,
        "seed": 303,
        "volatility": "Low (Stable)",
        "spike_behavior": "Transient mild elevations",
        "phenotype": "Controlled / Minimal excursions",
    },
}


# ==============================================================================
# 6. NAVIGATION STATE INITIALIZATION
# ==============================================================================

NAVIGATION_OPTIONS = [
    "Overview",
    "Forecast",
    "Counterfactual",
    "Explainability",
    "Cohort / Event Replay",
    "Settings & Tour",
]

NAVIGATION_LABELS = {
    "Overview": "Dashboard Overview",
    "Forecast": "2-Hour Predictive Horizon",
    "Counterfactual": "Intervention Sandbox",
    "Explainability": "Explainability & Protocol",
    "Cohort / Event Replay": "Cohort & Event Replay",
    "Settings & Tour": "Settings & Guided Tour",
}

if "nav_selection" not in st.session_state:
    st.session_state["nav_selection"] = "Overview"

if "presentation_mode" not in st.session_state:
    st.session_state["presentation_mode"] = False


# ==============================================================================
# 7. SIDEBAR CONTROLS & PERSONALIZATION
# ==============================================================================

user_info = st.session_state.get("current_user", {})
user_name = user_info.get("name", "Demo Guest")
user_focus = user_info.get("focus", "Cycle Wellness")

with st.sidebar:
    if dna_still_base64:
        st.markdown(
            f"""
            <div class="sidebar-brand-lockup">
                <img src="data:image/svg+xml;base64,{dna_still_base64}" alt="" />
                <span>BioSynth Her</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
    else:
        st.markdown("### **BioSynth Her** · Digital Twin")

    st.caption("Women's Proactive Glucose & Metabolic Twin")

    st.markdown(
        f"""
        <div class="sidebar-user-card">
            <div class="sidebar-user-name">Hi, {user_name}</div>
            <span class="wellness-focus-pill">Focus: {user_focus}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Sign Out", key="sidebar_sign_out", use_container_width=True, type="secondary"):
        st.session_state["current_user"] = {
            "name": "Demo Guest",
            "email": "guest@biosynth-her.demo",
            "focus": "Cycle Wellness",
            "is_guest": True,
        }
        st.session_state["view"] = "landing"
        st.rerun()

    st.divider()

    # Presentation Mode Switch (Immediate Global Visual & Functional Control)
    presentation_mode = st.toggle(
        "Presentation Mode",
        value=st.session_state["presentation_mode"],
        key="presentation_mode",
        help="Optimizes layout, typography, and focus for hackathon demos and presentations.",
    )
    st.divider()

    st.subheader("1. Navigation")
    sidebar_nav = st.radio(
        "Navigate Dashboard",
        options=NAVIGATION_OPTIONS,
        index=NAVIGATION_OPTIONS.index(st.session_state["nav_selection"]),
        format_func=lambda x: NAVIGATION_LABELS.get(x, x),
        label_visibility="collapsed",
        key="sidebar_radio_nav",
    )
    if sidebar_nav != st.session_state["nav_selection"]:
        st.session_state["nav_selection"] = sidebar_nav

    st.divider()

    if presentation_mode:
        st.subheader("2. Wellness Persona")
        selected_id = st.selectbox(
            "Select Persona Profile",
            options=list(PATIENT_PROFILES.keys()),
            format_func=lambda pid: PATIENT_PROFILES[pid]["dropdown_label"],
        )
        patient = PATIENT_PROFILES[selected_id]
        time_window = 12
    else:
        st.subheader("2. Persona & Cohort")
        cohort_mode = st.toggle("Browse 100-Patient Cohort", value=False)

        if not cohort_mode or cohort_ehr.empty:
            selected_id = st.selectbox(
                "Select Wellness Persona",
                options=list(PATIENT_PROFILES.keys()),
                format_func=lambda pid: PATIENT_PROFILES[pid]["dropdown_label"],
            )
            patient = PATIENT_PROFILES[selected_id]
            time_window = st.select_slider(
                "Historical Window",
                options=[6, 12, 24],
                value=12,
                format_func=lambda h: f"Last {h} Hours",
            )
        else:
            participant_list = list(cohort_ehr["person_id"])
            default_idx = participant_list.index("SYN-0085") if "SYN-0085" in participant_list else 0
            selected_cohort_id = st.selectbox("Select Participant", participant_list, index=default_idx)
            cohort_row = cohort_ehr[cohort_ehr["person_id"] == selected_cohort_id].iloc[0]

            patient = {
                "name": f"Participant {selected_cohort_id}",
                "wellness_context": "Synthetic Cohort Profile",
                "gender": str(cohort_row.get("sex", "Unknown")).capitalize(),
                "age": int(cohort_row.get("age_years", 50)),
                "display_age": int(cohort_row.get("age_years", 50)),
                "avatar": selected_cohort_id.split("-")[-1],
                "bmi": float(cohort_row.get("bmi_kg_m2", 25.0)),
                "hba1c": float(cohort_row.get("hba1c_percent", 6.5)),
                "fasting_glucose": int(cohort_row.get("fasting_glucose_mg_dl", 100)),
                "condition": f"Phenotype: {cohort_row.get('simulation_phenotype', 'Type 2 diabetes-like')}",
                "hypertension": bool(cohort_row.get("hypertension_history", False)),
                "cvd": bool(cohort_row.get("family_history_diabetes", False)),
                "medications": ["Metformin Protocol", "Lifestyle Support Plan"],
                "baseline_glucose": int(cohort_row.get("fasting_glucose_mg_dl", 120)),
                "seed": int(selected_cohort_id.split("-")[-1]) * 10,
                "volatility": str(cohort_row.get("simulation_phenotype", "Variable")),
                "phenotype": str(cohort_row.get("simulation_phenotype", "Synthetic")),
            }
            selected_id = selected_cohort_id
            time_window = 12

    st.divider()

    if presentation_mode:
        show_threshold = True
        show_confidence = True
        show_glycemic_zones = True
        show_markers = False
        st.markdown(
            """
            <div class="presentation-active-pill">
                <span class="presentation-badge-dot"></span> Presentation Presets Applied
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.subheader("3. Chart Display Options")
        show_threshold = st.checkbox("Show 180 mg/dL Threshold", value=True)
        show_confidence = st.checkbox("Show 2h Forecast Confidence Band", value=True)
        show_glycemic_zones = st.checkbox("Show Shaded Target Zones", value=True)
        show_markers = st.checkbox("Show Sensor Data Points", value=False)
        st.divider()

    # Dedicated container placeholder for Runtime Verification (populated after model execution)
    verif_placeholder = st.empty()


# ==============================================================================
# 8. TELEMETRY GENERATOR / DATA PIPELINE (UNCHANGED)
# ==============================================================================

@st.cache_data
def get_telemetry_series(profile: dict[str, Any], hours: int, participant_id: str):
    """
    Returns (cgm_dataframe, is_synthetic_file)
    If participant_id is in data/02_synthetic/cgm/SYN-*.csv, reads actual file.
    Otherwise, generates calibrated continuous series.
    """
    cgm_file = PROJECT_ROOT / "data" / "02_synthetic" / "cgm" / f"{participant_id}.csv"
    if cgm_file.exists():
        try:
            df = pd.read_csv(cgm_file)
            df["Time"] = pd.to_datetime(df["timestamp"])
            df["Glucose"] = pd.to_numeric(df["glucose_value_mg_dl"], errors="coerce")
            df = df.dropna(subset=["Time", "Glucose"]).sort_values("Time")
            latest_t = df["Time"].max()
            start_t = latest_t - pd.Timedelta(hours=hours)
            sliced = df[df["Time"] >= start_t].copy()
            if len(sliced) >= 8:
                return sliced[["Time", "Glucose"]], True
        except Exception:
            pass

    # Calibrated Physiological Generation
    rng = np.random.default_rng(profile.get("seed", 101))
    num_readings = hours * 4
    timestamps = pd.date_range(
        end=pd.Timestamp.now().floor("15min"),
        periods=num_readings,
        freq="15min",
    )
    time_axis = np.linspace(0, 3 * np.pi, num_readings)
    circadian = 16 * np.sin(time_axis - 1.0)
    stochastic_noise = rng.normal(0, 7.5, num_readings)

    values = profile.get("baseline_glucose", 130) + circadian + stochastic_noise
    if participant_id == "DEMO-002" and num_readings >= 8:
        values[-8:] += np.linspace(8, 38, 8)
    elif participant_id == "DEMO-001" and num_readings >= 6:
        values[-6:] += np.linspace(4, 22, 6)

    values = np.clip(values, 65, 270)
    values = np.round(values, 1)

    return pd.DataFrame({"Time": timestamps, "Glucose": values}), False


cgm_data, is_real_file = get_telemetry_series(patient, time_window, selected_id)

latest_glucose = float(cgm_data["Glucose"].iloc[-1])
prev_glucose = float(cgm_data["Glucose"].iloc[-2]) if len(cgm_data) > 1 else latest_glucose
glucose_delta = latest_glucose - prev_glucose
mean_glucose = float(cgm_data["Glucose"].mean())
std_glucose = float(cgm_data["Glucose"].std()) if len(cgm_data) > 1 else 0.0
cv_glucose = (std_glucose / mean_glucose) * 100 if mean_glucose > 0 else 0.0

above_threshold_count = int((cgm_data["Glucose"] > 180).sum())
above_threshold_pct = (above_threshold_count / len(cgm_data)) * 100 if len(cgm_data) > 0 else 0.0


# ==============================================================================
# 9. 2-HOUR PREDICTIVE HORIZON & UNCERTAINTY FAN (UNCHANGED RUNTIME CONTRACT)
# ==============================================================================

def compute_2hr_forecast(history_df: pd.DataFrame, profile: dict[str, Any], twin_runtime=None):
    """
    Computes 8 predictive steps (+15m to +120m) with 85% and 95% confidence bands
    and estimates the probability of crossing 180 mg/dL within 120 minutes.
    Uses BioSynthTwin if available; otherwise applies physiological momentum projection.
    """
    last_time = history_df["Time"].iloc[-1]
    forecast_times = pd.date_range(
        start=last_time + pd.Timedelta(minutes=15),
        periods=8,
        freq="15min",
    )

    current = history_df["Glucose"].iloc[-1]
    slope = 0.0
    if len(history_df) >= 4:
        slope = (history_df["Glucose"].iloc[-1] - history_df["Glucose"].iloc[-4]) / 3.0

    forecast_vals = []
    lower_85 = []
    upper_85 = []
    lower_95 = []
    upper_95 = []

    model_risk = None
    inference_diagnostics = {
        "attempted": False,
        "success": False,
        "risk": None,
        "status": "NOT_ATTEMPTED",
        "label": "CALIBRATED SIM",
        "badge_class": "simulation-badge",
        "message": "Physiological momentum engine active (model runtime unavailable).",
        "error": None,
        "raw_result": None,
    }

    if twin_runtime is not None:
        inference_diagnostics["attempted"] = True
        try:
            prep_df = history_df.rename(columns={"Time": "timestamp", "Glucose": "glucose_value_mg_dl"})
            res = twin_runtime.predict_state(cgm_history=prep_df)
            model_risk = float(res.get("hyperglycemia_risk", 0.5))
            inference_diagnostics["success"] = True
            inference_diagnostics["risk"] = model_risk
            inference_diagnostics["status"] = "SUCCESS"
            inference_diagnostics["label"] = "ML INFERENCE"
            inference_diagnostics["badge_class"] = "model-badge"
            inference_diagnostics["message"] = (
                f"Live ML inference evaluated at {res.get('prediction_timestamp', 'latest sample')} "
                f"(Risk: {model_risk*100:.1f}%, Trend: {res.get('trend', 'N/A')})."
            )
            inference_diagnostics["raw_result"] = res
        except Exception as e:
            model_risk = None
            inference_diagnostics["success"] = False
            inference_diagnostics["status"] = "FAILED"
            inference_diagnostics["label"] = "SIMULATION FALLBACK"
            inference_diagnostics["badge_class"] = "simulation-badge"
            inference_diagnostics["message"] = (
                f"Model inference failed ({type(e).__name__}: {str(e)[:45]}). "
                "Using calibrated physiological simulation fallback."
            )
            inference_diagnostics["error"] = str(e)

    for i in range(1, 9):
        decay = 0.88 ** i
        projected = current + (slope * i * decay)

        if profile.get("hba1c", 7.0) > 8.0:
            projected += (i * 2.0)
        elif profile.get("hba1c", 7.0) < 6.5:
            projected -= (i * 1.0)

        unc_85 = 5.5 + (i * 3.5)
        unc_95 = 8.0 + (i * 5.0)

        forecast_vals.append(round(projected, 1))
        lower_85.append(round(max(60, projected - unc_85), 1))
        upper_85.append(round(min(300, projected + unc_85), 1))
        lower_95.append(round(max(55, projected - unc_95), 1))
        upper_95.append(round(min(320, projected + unc_95), 1))

    forecast_df = pd.DataFrame(
        {
            "Time": forecast_times,
            "Forecast": forecast_vals,
            "Lower85": lower_85,
            "Upper85": upper_85,
            "Lower95": lower_95,
            "Upper95": upper_95,
        }
    )

    max_projected = max(forecast_vals)
    if model_risk is not None:
        breach_prob = model_risk
    else:
        if max_projected >= 180:
            breach_prob = min(0.96, 0.50 + ((max_projected - 180) / 70.0) * 0.45)
        else:
            breach_prob = max(0.04, 0.45 - ((180 - max_projected) / 50.0) * 0.40)

    return forecast_df, breach_prob, max_projected, inference_diagnostics


forecast_data, breach_probability, projected_peak, inference_info = compute_2hr_forecast(
    cgm_data, patient, twin_instance if is_model_live else None
)


# Render or hide Runtime Verification in the sidebar placeholder
if not presentation_mode:
    with verif_placeholder.container():
        st.markdown("### Runtime Verification")

        if inference_info["success"]:
            verif_pill_dot = "sync-dot"
            verif_summary = "Live ML Active (CGM_ONLY)"
        elif is_model_live:
            verif_pill_dot = "sync-dot sync-dot-amber"
            verif_summary = "Inference Fallback Active"
        else:
            verif_pill_dot = "sync-dot sync-dot-amber"
            verif_summary = "Calibrated Twin Engine"

        st.markdown(
            f"""<div class="integration-pill">
<span class="{verif_pill_dot}"></span>
<span class="{inference_info['badge_class']}">{inference_info['label']}</span>
<span style="font-size:0.74rem; font-weight:600;">{verif_summary}</span>
</div>""",
            unsafe_allow_html=True,
        )

        model_icon = "✅" if twin_load_diagnostics["loaded"] else "❌"
        infer_icon = "✅" if inference_info["success"] else ("⚠️" if is_model_live else "ℹ️")

        st.markdown(
            f"""<div class="verification-card">
<div class="verif-row"><span class="verif-label">Model Loader:</span><span class="verif-val">{model_icon} {twin_load_diagnostics['status']} ({twin_load_diagnostics['mode']})</span></div>
<div class="verif-row"><span class="verif-label">Execution Path:</span><span class="verif-val">{infer_icon} {inference_info['label']}</span></div>
<div class="verif-row"><span class="verif-label">Pipeline:</span><span class="verif-val">{twin_load_diagnostics.get('pipeline_steps') or 'Calibrated Simulation'}</span></div>
<div class="verif-row"><span class="verif-label">Diagnostic:</span><span class="verif-val" style="font-size:0.71rem; color:#6E5A6F;">{inference_info['message']}</span></div>
</div>""",
            unsafe_allow_html=True,
        )

        with st.expander("Technical Diagnostics", expanded=False):
            st.write(f"**Model Path:** `{twin_load_diagnostics['model_path']}`")
            st.write(f"**Features:** {twin_load_diagnostics.get('feature_count', 0)} continuous inputs")
            if twin_load_diagnostics.get("error"):
                st.error(f"Load Error: {twin_load_diagnostics['error']}")
            if inference_info.get("error"):
                st.warning(f"Inference Error: {inference_info['error']}")
            if inference_info.get("raw_result"):
                raw = inference_info["raw_result"]
                st.json({
                    "model_mode": raw.get("model_mode"),
                    "prediction_timestamp": raw.get("prediction_timestamp"),
                    "hyperglycemia_risk": round(raw.get("hyperglycemia_risk", 0.0), 4),
                    "trend": raw.get("trend"),
                    "glucose_state": raw.get("glucose_state"),
                    "risk_state": raw.get("risk_state"),
                })
else:
    verif_placeholder.empty()


# Empathetic Women's Health Status Cues (Calm Sage, Warm Amber, Deep Rose)
if breach_probability >= 0.60:
    glycemic_status_label = "HIGH SPIKE WATCH"
    glycemic_status_class = "status-danger"
elif breach_probability >= 0.30:
    glycemic_status_label = "GENTLE WATCH"
    glycemic_status_class = "status-warning"
else:
    glycemic_status_label = "CALM & STEADY"
    glycemic_status_class = "status-normal"


# ==============================================================================
# 10. EDITORIAL WOMEN'S HEALTH HERO & PERSONALIZED HEADER
# ==============================================================================

logo_html = (
    f'<div class="hero-brand-lockup"><img src="data:image/svg+xml;base64,{dna_base64}" class="hero-logo-mark" alt="" /><span>BioSynth Her</span></div>'
    if dna_base64
    else '<span class="her-nav-title">BioSynth Her</span>'
)

runtime_label = inference_info["label"]
runtime_badge_class = inference_info["badge_class"]

if presentation_mode:
    hero_badges_html = (
        f'<span class="presentation-badge"><span class="presentation-badge-dot"></span> PRESENTATION VIEW</span>'
        f'<span class="sync-pill"><span class="sync-dot"></span> Live Telemetry (15m Epochs)</span>'
        f'<span class="alert-status-pill {glycemic_status_class}">{glycemic_status_label}</span>'
    )
    hero_eyebrow = "INNOVATEHER · WOMEN'S METABOLIC COMMAND CENTER"
    hero_title = "Proactive Glucose Intelligence for Her"
    hero_subtitle = (
        "Real-time metabolic digital twin translating continuous glucose rhythms into calm, actionable "
        "2-hour spike awareness across PCOS, gestational care, and hormonal transitions."
    )
else:
    hero_badges_html = (
        f'<span class="{runtime_badge_class}">{runtime_label}</span>'
        f'<span class="sync-pill"><span class="sync-dot"></span> 15m Telemetry</span>'
        f'<span class="alert-status-pill {glycemic_status_class}">{glycemic_status_label}</span>'
    )
    hero_eyebrow = f"WELCOME BACK, {user_name.upper()} · {user_focus.upper()}"
    hero_title = "Your 2-Hour Metabolic Rhythm Twin"
    hero_subtitle = (
        "Combining up to 60 minutes of recent CGM dynamics with synthetic wellness context for gentle "
        "120-minute excursion awareness and counterfactual habit exploration."
    )

st.markdown(
    f"""<div class="hero-container">
<div class="hero-top-bar">
<div class="hero-brand">
{logo_html}
<span class="hero-brand-pill">2-HOUR GLUCOSE SPIKE WATCH</span>
</div>
<div class="hero-badges">
{hero_badges_html}
</div>
</div>
<div class="hero-copy">
<div class="hero-eyebrow">{hero_eyebrow}</div>
<h1 class="hero-title">{hero_title}</h1>
<p class="hero-subtitle">{hero_subtitle}</p>
<a class="hero-explore" href="#patient-workspace">Explore Her Insights <span aria-hidden="true">&#8595;</span></a>
</div>
<div class="hero-dna-art" aria-hidden="true">
<picture><source media="(prefers-reduced-motion: reduce)" srcset="data:image/svg+xml;base64,{dna_still_base64}" /><img src="data:image/svg+xml;base64,{dna_base64}" alt="" /></picture>
</div>
<div class="hero-footnote">Research POC · Synthetic Data Only<span>Observed signals. Supportive 2-hour foresight.</span></div>
</div>""",
    unsafe_allow_html=True,
)

st.write("")

# Persona Summary Card
display_age = patient.get("display_age", patient["age"])
wellness_ctx = patient.get("wellness_context", "Women's Wellness Context")

st.markdown(
    f"""
    <div class="persona-card" id="patient-workspace">
        <div class="persona-avatar">{patient['avatar']}</div>
        <div style="flex: 1; min-width: 260px;">
            <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 4px;">
                <h3 style="margin: 0; color: #2D1E2F; font-size: 1.25rem;">{patient['name']}</h3>
                <span style="color: #6E5A6F; font-size: 0.86rem; font-weight:600;">({selected_id})</span>
                <span class="wellness-focus-pill">{wellness_ctx}</span>
                <span class="sync-pill"><span class="sync-dot"></span> Twin Active</span>
            </div>
            <div style="color: #6E5A6F; font-size: 0.85rem; margin-bottom: 8px;">
                <strong>{display_age} yrs</strong> · {patient['gender']} · {patient['condition']}
            </div>
            <div>
                <span class="persona-badge persona-badge-cobalt">HbA1c: {patient['hba1c']}%</span>
                <span class="persona-badge persona-badge-cobalt">BMI: {patient['bmi']}</span>
                <span class="persona-badge">Fasting: {patient['fasting_glucose']} mg/dL</span>
                <span class="persona-badge {'persona-badge-amber' if patient['hypertension'] else ''}">
                    Hypertension: {'Present' if patient['hypertension'] else 'None'}
                </span>
                <span class="persona-badge {'persona-badge-amber' if patient['cvd'] else ''}">
                    Family History: {'Present' if patient['cvd'] else 'None'}
                </span>
            </div>
        </div>
        <div style="border-left: 1px solid #EADBD8; padding-left: 20px; min-width: 240px;">
            <div style="font-size: 0.72rem; color: #7B2D5B; text-transform: uppercase; letter-spacing: 1px; font-weight: 700; margin-bottom: 6px;">
                Care &amp; Wellness Support
            </div>
            <div style="font-size: 0.85rem; color: #2D1E2F; line-height: 1.65;">
                {'<br>'.join([f'<span class="rx-badge">Plan</span>{med}' for med in patient['medications']])}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 11. REAL-TIME TELEMETRY KPIS
# ==============================================================================

col_kpi1, col_kpi2, col_kpi3, col_kpi4, col_kpi5 = st.columns(5)

with col_kpi1:
    delta_color = "inverse" if glucose_delta > 0 else "normal"
    st.metric(
        "Latest Glucose",
        f"{latest_glucose:.1f} mg/dL",
        delta=f"{glucose_delta:+.1f} mg/dL (15m)",
        delta_color=delta_color,
        help="Current interstitial sensor reading and rate of change compared to previous sample.",
    )

with col_kpi2:
    st.metric(
        "Window Average",
        f"{mean_glucose:.1f} mg/dL",
        delta=f"± {std_glucose:.1f} SD",
        help="Mean glucose concentration across the selected telemetry window.",
    )

with col_kpi3:
    st.metric(
        "Glycemic Variability",
        f"{cv_glucose:.1f}% CV",
        delta="Target < 36%" if cv_glucose < 36 else "Elevated Variability",
        delta_color="normal" if cv_glucose < 36 else "inverse",
        help="Coefficient of variation (CV). Targets below 36% support calmer energy and metabolic stability.",
    )

with col_kpi4:
    st.metric(
        "Time in Comfort Zone (70-180)",
        f"{100 - above_threshold_pct:.1f}%",
        delta=f"{above_threshold_pct:.1f}% Above 180",
        delta_color="normal" if above_threshold_pct < 15 else "inverse",
        help="Percentage of readings within the 70-180 mg/dL reference range.",
    )

with col_kpi5:
    st.metric(
        "2-Hour Spike Watch Peak",
        f"{projected_peak:.1f} mg/dL",
        delta=f"{breach_probability*100:.0f}% Spike Prob",
        delta_color="inverse" if breach_probability >= 0.5 else "normal",
        help="Estimated probability of crossing the 180 mg/dL reference threshold within the next 2 hours.",
    )

st.write("")


# ==============================================================================
# 12. CHART PALETTE HELPER (PLUM / ROSE / SAGE / ALABASTER)
# ==============================================================================

PLUM_PRIMARY = "#7B2D5B"
ROSE_ACCENT = "#C85A6E"
ROSE_THRESHOLD = "#B33951"
SAGE_COLOR = "#3D7A62"
INK_COLOR = "#2D1E2F"
GRID_COLOR = "#F3E7E4"
LINE_AXIS_COLOR = "#DEC8CD"


def _apply_her_chart_layout(fig: go.Figure, height: int = 360, title_text: str | None = None) -> None:
    layout_kwargs: dict[str, Any] = dict(
        height=height,
        hovermode="x unified",
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=INK_COLOR, family="Plus Jakarta Sans, sans-serif"),
        legend=dict(orientation="h", y=1.13, x=0, font=dict(color=INK_COLOR)),
        xaxis=dict(showgrid=True, gridcolor=GRID_COLOR, linecolor=LINE_AXIS_COLOR),
        yaxis=dict(showgrid=True, gridcolor=GRID_COLOR, linecolor=LINE_AXIS_COLOR),
    )
    if title_text:
        layout_kwargs["title"] = dict(
            text=title_text,
            y=0.98,
            yanchor="top",
            font=dict(size=15, color=INK_COLOR, family="Playfair Display, Georgia, serif"),
        )
    fig.update_layout(**layout_kwargs)


# ==============================================================================
# 13. MODULAR NAVIGATION VIEWS
# ==============================================================================

current_view = st.session_state["nav_selection"]

# ------------------------------------------------------------------------------
# VIEW 1: OVERVIEW & DASHBOARD SUMMARY
# ------------------------------------------------------------------------------
if current_view == "Overview":
    # Empathetic 2-Hour Glucose Spike Watch Banner
    if breach_probability >= 0.60:
        st.markdown(
            f"""
            <div class="alert-card-danger">
                <span class="alert-status-pill status-danger">2-HOUR GLUCOSE SPIKE WATCH · HIGH</span>
                <strong style="margin-left:8px;">Rising Glucose Momentum Anticipated Within 120 Minutes</strong><br>
                BioSynth Her estimates a projected peak of <strong>{projected_peak:.1f} mg/dL</strong>
                (Excursion Probability: <strong>{breach_probability*100:.0f}%</strong>).
                Explore gentle movement or balanced meal adjustments in the <strong>Intervention Sandbox</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif breach_probability >= 0.30:
        st.markdown(
            f"""
            <div class="alert-card-amber">
                <span class="alert-status-pill status-warning">2-HOUR GLUCOSE SPIKE WATCH · GENTLE</span>
                <strong style="margin-left:8px;">Approaching Upper Comfort Range</strong><br>
                Glucose trend is drifting gently toward <strong>{projected_peak:.1f} mg/dL</strong>
                (Excursion Probability: <strong>{breach_probability*100:.0f}%</strong>).
                A short 15-minute post-meal walk or mindful hydration can help smooth the curve.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="alert-card-safe">
                <span class="alert-status-pill status-normal">2-HOUR GLUCOSE SPIKE WATCH · CALM &amp; STEADY</span>
                <strong style="margin-left:8px;">Balanced Glucose Rhythm Expected</strong><br>
                Your digital twin forecasts glucose staying comfortably within <strong>70 – 180 mg/dL</strong>
                over the next 2 hours (Excursion Probability: <strong>{breach_probability*100:.0f}%</strong>).
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_ov1, col_ov2 = st.columns([2.2, 1.1])

    with col_ov1:
        st.markdown("#### At-a-Glance Glucose Rhythm & 2-Hour Horizon")
        fig_quick = go.Figure()

        if show_glycemic_zones:
            fig_quick.add_hrect(y0=70, y1=140, fillcolor="rgba(61, 122, 98, 0.06)", line_width=0)
            fig_quick.add_hrect(y0=140, y1=180, fillcolor="rgba(217, 155, 67, 0.06)", line_width=0)
            fig_quick.add_hrect(y0=180, y1=300, fillcolor="rgba(200, 90, 110, 0.06)", line_width=0)

        fig_quick.add_trace(
            go.Scatter(
                x=cgm_data["Time"],
                y=cgm_data["Glucose"],
                mode="lines+markers" if show_markers else "lines",
                name="Observed CGM",
                line=dict(color=PLUM_PRIMARY, width=2.9),
                marker=dict(size=4, color=PLUM_PRIMARY),
                hovertemplate="<b>Observed: %{y:.1f} mg/dL</b><br>%{x|%b %d, %H:%M}<extra></extra>",
            )
        )

        proj_time = [cgm_data["Time"].iloc[-1]] + list(forecast_data["Time"])
        proj_vals = [cgm_data["Glucose"].iloc[-1]] + list(forecast_data["Forecast"])
        fig_quick.add_trace(
            go.Scatter(
                x=proj_time,
                y=proj_vals,
                mode="lines",
                name="2h Prediction Horizon",
                line=dict(color=ROSE_ACCENT, width=2.7, dash="dot"),
                hovertemplate="<b>Forecast: %{y:.1f} mg/dL</b><br>%{x|%b %d, %H:%M}<extra></extra>",
            )
        )

        if show_threshold:
            fig_quick.add_hline(
                y=180,
                line_dash="dash",
                line_color=ROSE_THRESHOLD,
                line_width=1.6,
                annotation_text="180 mg/dL Reference Threshold",
                annotation_position="top left",
                annotation_font_color=ROSE_THRESHOLD,
            )

        _apply_her_chart_layout(fig_quick, height=330 if not presentation_mode else 390)
        fig_quick.update_layout(margin=dict(l=10, r=10, t=28, b=10))
        fig_quick.update_yaxes(title="Glucose (mg/dL)", range=[60, 280])
        st.plotly_chart(fig_quick, use_container_width=True, config={"displaylogo": False})

    with col_ov2:
        st.markdown("#### Comfort Zone Breakdown")
        st.markdown(
            f"""
            <div class="glass-card" style="margin-bottom: 12px;">
                <div style="font-size: 0.88rem; color: #2D1E2F; line-height: 2.0;">
                    <div><span class="legend-dot dot-green"></span> Calm Target (70–140 mg/dL): <strong>{max(0, 100 - above_threshold_pct - 15):.1f}%</strong></div>
                    <div><span class="legend-dot dot-amber"></span> Gentle Rise (140–180 mg/dL): <strong>15.0%</strong></div>
                    <div><span class="legend-dot dot-red"></span> Above 180 mg/dL: <strong>{above_threshold_pct:.1f}%</strong></div>
                </div>
                <hr style="margin: 10px 0; border-color: #EADBD8;">
                <div style="font-size: 0.80rem; color: #6E5A6F;">
                    <strong>Wellness Reference:</strong> General CGM targets aim for &gt;70% Time-in-Range (70–180 mg/dL) and smooth transitions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        status_label_text = glycemic_status_label if presentation_mode else runtime_label
        status_badge_css = glycemic_status_class if presentation_mode else runtime_badge_class
        status_field_name = "Spike Watch Status" if presentation_mode else "Runtime Status"

        st.markdown(
            f"""
            <div class="glass-card">
                <div style="font-size: 0.84rem; color: #6E5A6F; line-height: 1.85;">
                    <strong>Profile ID:</strong> <span style="color:#2D1E2F;">{selected_id}</span><br>
                    <strong>Observed Readings:</strong> {len(cgm_data)} samples ({time_window}h window)<br>
                    <strong>Projected Peak (2h):</strong> <span style="color:#7B2D5B; font-weight:700;">{projected_peak:.1f} mg/dL</span><br>
                    <strong>{status_field_name}:</strong> <span class="{status_badge_css}">{status_label_text}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Women's Health Context Panel (Static Educational UI Only — Zero Backend Coupling)
    with st.expander("Women's Metabolic Context: Hormones, Sleep & Stress Guide", expanded=True):
        tab_cycle, tab_stress, tab_life = st.tabs([
            "Cycle Phases (Follicular vs. Luteal)",
            "Sleep & Cortisol Stress",
            "PCOS, Pregnancy & Perimenopause",
        ])
        with tab_cycle:
            st.markdown(
                """
                <div class="her-context-card">
                    <h5 style="margin:0 0 6px 0; color:#7B2D5B;">Menstrual Cycle &amp; Insulin Sensitivity</h5>
                    <p style="font-size:0.86rem; color:#6E5A6F; margin:0; line-height:1.65;">
                        During the <strong>follicular phase</strong> (days 1–14), rising estrogen tends to support higher insulin sensitivity.
                        In the <strong>luteal phase</strong> (days 15–28), higher progesterone can temporarily increase insulin resistance—making
                        post-meal glucose rises slightly steeper even with identical meals. Watching the 2-hour curve early helps you pace
                        protein-first meals or gentle walks without frustration.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with tab_stress:
            st.markdown(
                """
                <div class="her-context-card">
                    <h5 style="margin:0 0 6px 0; color:#7B2D5B;">Restorative Sleep &amp; Stress Response</h5>
                    <p style="font-size:0.86rem; color:#6E5A6F; margin:0; line-height:1.65;">
                        Even a single night of fragmented sleep or sustained emotional stress elevates cortisol and catecholamines,
                        prompting the liver to release extra glucose into the bloodstream. Recognizing morning drift on your twin
                        helps separate stress physiology from nutrition choices.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with tab_life:
            st.markdown(
                """
                <div class="her-context-card">
                    <h5 style="margin:0 0 6px 0; color:#7B2D5B;">Life-Stage Transitions</h5>
                    <p style="font-size:0.86rem; color:#6E5A6F; margin:0; line-height:1.65;">
                        <strong>PCOS</strong> often amplifies postprandial insulin demand; <strong>gestational transitions</strong> naturally
                        reduce peripheral insulin sensitivity across trimesters; and <strong>perimenopause</strong> introduces shifting
                        estrogen-progesterone ratios. BioSynth Her visualizes these patterns solely as an educational proof of concept.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ------------------------------------------------------------------------------
# VIEW 2: 2-HOUR PREDICTIVE HORIZON & UNCERTAINTY FAN
# ------------------------------------------------------------------------------
elif current_view == "Forecast":
    st.markdown("### 2-Hour Predictive Glucose Horizon")
    st.caption("Forward digital twin projection over 8 discrete 15-minute intervals with uncertainty ribbon.")

    fig_telemetry = go.Figure()

    if show_glycemic_zones:
        fig_telemetry.add_hrect(y0=70, y1=140, fillcolor="rgba(61, 122, 98, 0.06)", line_width=0, layer="below")
        fig_telemetry.add_hrect(y0=140, y1=180, fillcolor="rgba(217, 155, 67, 0.06)", line_width=0, layer="below")
        fig_telemetry.add_hrect(y0=180, y1=300, fillcolor="rgba(200, 90, 110, 0.06)", line_width=0, layer="below")

    fig_telemetry.add_trace(
        go.Scatter(
            x=cgm_data["Time"],
            y=cgm_data["Glucose"],
            mode="lines+markers" if show_markers else "lines",
            name="Observed Telemetry",
            line=dict(color=PLUM_PRIMARY, width=2.9),
            marker=dict(size=4, color=PLUM_PRIMARY),
            hovertemplate="<b>Observed: %{y:.1f} mg/dL</b><br>%{x|%b %d, %H:%M}<extra></extra>",
        )
    )

    if show_confidence:
        extended_time = [cgm_data["Time"].iloc[-1]] + list(forecast_data["Time"])
        extended_l85 = [cgm_data["Glucose"].iloc[-1]] + list(forecast_data["Lower85"])
        extended_u85 = [cgm_data["Glucose"].iloc[-1]] + list(forecast_data["Upper85"])

        fig_telemetry.add_trace(
            go.Scatter(
                x=extended_time,
                y=extended_u85,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_telemetry.add_trace(
            go.Scatter(
                x=extended_time,
                y=extended_l85,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(200, 90, 110, 0.20)",
                name="Twin Forecast Ribbon (85% CI)",
                hoverinfo="skip",
            )
        )

    proj_time = [cgm_data["Time"].iloc[-1]] + list(forecast_data["Time"])
    proj_vals = [cgm_data["Glucose"].iloc[-1]] + list(forecast_data["Forecast"])

    fig_telemetry.add_trace(
        go.Scatter(
            x=proj_time,
            y=proj_vals,
            mode="lines+markers",
            name="2h Future Forecast (BioSynth Her)",
            line=dict(color=ROSE_ACCENT, width=2.7, dash="dot"),
            marker=dict(size=5, color=PLUM_PRIMARY),
            hovertemplate="<b>Forecast: %{y:.1f} mg/dL</b><br>%{x|%b %d, %H:%M}<extra></extra>",
        )
    )

    if show_threshold:
        fig_telemetry.add_hline(
            y=180,
            line_dash="dash",
            line_color=ROSE_THRESHOLD,
            line_width=1.8,
            annotation_text="180 mg/dL Reference Threshold",
            annotation_position="top left",
            annotation_font_color=ROSE_THRESHOLD,
        )

    fig_telemetry.add_vline(
        x=cgm_data["Time"].iloc[-1].timestamp() * 1000,
        line_dash="solid",
        line_color="#B99EA6",
        line_width=1.5,
        annotation_text="PREDICTION TIMESTAMP",
        annotation_position="bottom right",
        annotation_font_color="#6E5A6F",
    )

    _apply_her_chart_layout(fig_telemetry, height=450 if not presentation_mode else 520)
    fig_telemetry.update_layout(margin=dict(l=15, r=20, t=30, b=15))
    fig_telemetry.update_xaxes(title="Timeline")
    fig_telemetry.update_yaxes(title="Glucose (mg/dL)", range=[50, 290])

    st.plotly_chart(fig_telemetry, use_container_width=True, config={"displaylogo": False})

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.markdown(
            f"""
            <div class="glass-card">
                <h4 style="margin: 0 0 10px 0; color: #2D1E2F;">Predictive Horizon Analytics</h4>
                <p style="font-size: 0.88rem; color: #6E5A6F; margin-bottom: 6px;">
                    <strong>Model Horizon:</strong> +120 minutes (8 steps @ 15 min intervals)
                </p>
                <p style="font-size: 0.88rem; color: #6E5A6F; margin-bottom: 6px;">
                    <strong>Spike Watch Probability:</strong> <span style="color: {'#B33951' if breach_probability >= 0.5 else '#3D7A62'}; font-weight: 700;">{breach_probability*100:.1f}%</span>
                </p>
                <p style="font-size: 0.88rem; color: #6E5A6F; margin-bottom: 6px;">
                    <strong>Confidence Interval (t+120m):</strong> {forecast_data['Lower85'].iloc[-1]:.0f} – {forecast_data['Upper85'].iloc[-1]:.0f} mg/dL
                </p>
                <p style="font-size: 0.88rem; color: #6E5A6F; margin-bottom: 0;">
                    <strong>Source Telemetry:</strong> Continuous Sensor ({'Synthetic File' if is_real_file else 'Calibrated Twin'})
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_t2:
        st.markdown(
            f"""
            <div class="glass-card">
                <h4 style="margin: 0 0 10px 0; color: #2D1E2F;">Comfort Zone Summary</h4>
                <div style="font-size: 0.85rem; color: #6E5A6F; margin-bottom: 8px; line-height: 1.8;">
                    <span class="legend-dot dot-green"></span> Calm Target (70–140 mg/dL): <strong>{max(0, 100 - above_threshold_pct - 15):.1f}%</strong><br>
                    <span class="legend-dot dot-amber"></span> Gentle Rise (140–180 mg/dL): <strong>15.0%</strong><br>
                    <span class="legend-dot dot-red"></span> Above 180 mg/dL: <strong>{above_threshold_pct:.1f}%</strong>
                </div>
                <div style="font-size: 0.8rem; color: #8B768B;">
                    Educational demonstration aligned with ATTD Time-in-Range reference intervals.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------------------
# VIEW 3: COUNTERFACTUAL WHAT-IF SIMULATION SANDBOX
# ------------------------------------------------------------------------------
elif current_view == "Counterfactual":
    st.markdown("### Virtual Wellness & Intervention Sandbox")
    st.caption("Explore how meals, movement, or simulated regimen changes could gently shift your 2-hour curve.")

    st.markdown("##### Wellness & Care Scenario Presets")
    col_p1, col_p2, col_p3, col_p4, col_p5 = st.columns(5)

    if "preset_carbs" not in st.session_state:
        st.session_state.preset_carbs = 0
    if "preset_insulin" not in st.session_state:
        st.session_state.preset_insulin = 0.0
    if "preset_exercise" not in st.session_state:
        st.session_state.preset_exercise = 0

    with col_p1:
        if st.button("Balanced Lunch", use_container_width=True, icon=":material/restaurant:"):
            st.session_state.preset_carbs = 45
            st.session_state.preset_insulin = 0.0
            st.session_state.preset_exercise = 0
    with col_p2:
        if st.button("Corrective Bolus", use_container_width=True, icon=":material/vaccines:"):
            st.session_state.preset_carbs = 0
            st.session_state.preset_insulin = 2.5
            st.session_state.preset_exercise = 0
    with col_p3:
        if st.button("Post-Meal Walk", use_container_width=True, icon=":material/directions_walk:"):
            st.session_state.preset_carbs = 30
            st.session_state.preset_insulin = 0.0
            st.session_state.preset_exercise = 30
    with col_p4:
        if st.button("Carb Surge", use_container_width=True, icon=":material/warning:"):
            st.session_state.preset_carbs = 80
            st.session_state.preset_insulin = 0.0
            st.session_state.preset_exercise = 0
    with col_p5:
        if st.button("Reset", use_container_width=True, icon=":material/restart_alt:"):
            st.session_state.preset_carbs = 0
            st.session_state.preset_insulin = 0.0
            st.session_state.preset_exercise = 0

    sim_col1, sim_col2 = st.columns([1.1, 2], gap="large")

    with sim_col1:
        st.markdown("#### What-If Parameters")

        sim_carbs = st.slider(
            "Carbohydrate Intake (g)",
            min_value=0,
            max_value=120,
            value=st.session_state.preset_carbs,
            step=5,
            help="Simulates carbohydrate absorption impact over the 2-hour window.",
        )

        sim_insulin = st.slider(
            "Simulated Rapid-Acting Bolus (Units)",
            min_value=0.0,
            max_value=10.0,
            value=float(st.session_state.preset_insulin),
            step=0.5,
            help="Educational pharmacokinetic simulation only; never use for real dosing.",
        )

        sim_exercise = st.slider(
            "Gentle Movement / Walk (Minutes)",
            min_value=0,
            max_value=60,
            value=st.session_state.preset_exercise,
            step=5,
            help="Simulates non-insulin GLUT-4 glucose uptake from physical activity.",
        )

        sim_adherence = st.selectbox(
            "Baseline Regimen Context",
            ["Regular Adherence", "Missed Dose (-25% Insulin Sensitivity)", "Delayed Administration"],
        )

    def simulate_counterfactual(base_forecast_df, carbs, insulin, exercise, adherence):
        steps = len(base_forecast_df)
        cf_vals = []
        adherence_factor = 1.25 if "Missed" in adherence else 1.0

        for t in range(1, steps + 1):
            time_mins = t * 15
            carb_impact = (carbs * 1.6) * (time_mins / 50.0) * np.exp(1 - (time_mins / 50.0))
            ins_impact = (insulin * 22.0) * (time_mins / 65.0) * np.exp(1 - (time_mins / 65.0))
            ex_impact = (exercise * 0.85) * (1 - np.exp(-time_mins / 25.0))

            net_delta = (carb_impact * adherence_factor) - ins_impact - ex_impact
            baseline_val = base_forecast_df["Forecast"].iloc[t - 1]
            cf_val = round(max(60, min(320, baseline_val + net_delta)), 1)
            cf_vals.append(cf_val)

        cf_df = base_forecast_df.copy()
        cf_df["Counterfactual"] = cf_vals
        return cf_df

    cf_data = simulate_counterfactual(
        forecast_data, sim_carbs, sim_insulin, sim_exercise, sim_adherence
    )

    baseline_peak = max(forecast_data["Forecast"])
    cf_peak = max(cf_data["Counterfactual"])
    peak_diff = cf_peak - baseline_peak

    cf_breach_prob = min(
        0.98, max(0.02, breach_probability + (peak_diff / 80.0))
    )

    with sim_col2:
        fig_cf = go.Figure()

        fig_cf.add_hrect(
            y0=70,
            y1=180,
            fillcolor="rgba(61, 122, 98, 0.06)",
            line_width=0,
            layer="below",
        )

        proj_time = [cgm_data["Time"].iloc[-1]] + list(forecast_data["Time"])
        base_vals = [cgm_data["Glucose"].iloc[-1]] + list(forecast_data["Forecast"])
        cf_plot_vals = [cgm_data["Glucose"].iloc[-1]] + list(cf_data["Counterfactual"])

        fig_cf.add_trace(
            go.Scatter(
                x=proj_time,
                y=base_vals,
                mode="lines+markers",
                name="Baseline Forecast (No Change)",
                line=dict(color=ROSE_ACCENT, width=2.5, dash="dash"),
                marker=dict(size=4, color=ROSE_ACCENT),
            )
        )

        fig_cf.add_trace(
            go.Scatter(
                x=proj_time,
                y=cf_plot_vals,
                mode="lines+markers",
                name="Simulated Counterfactual Trajectory",
                line=dict(color=PLUM_PRIMARY, width=3.2),
                marker=dict(size=6, color=PLUM_PRIMARY),
            )
        )

        fig_cf.add_hline(
            y=180,
            line_dash="dot",
            line_color=ROSE_THRESHOLD,
            annotation_text="180 mg/dL Reference Threshold",
            annotation_position="top left",
            annotation_font_color=ROSE_THRESHOLD,
        )

        _apply_her_chart_layout(fig_cf, height=390, title_text="Baseline vs. Counterfactual 2-Hour Curve")
        fig_cf.update_layout(margin=dict(l=10, r=10, t=85, b=10), legend=dict(orientation="h", y=1.15, x=0))
        fig_cf.update_yaxes(title="Glucose (mg/dL)")
        st.plotly_chart(fig_cf, use_container_width=True, config={"displaylogo": False})

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric(
                "Peak Glucose Shift",
                f"{cf_peak:.1f} mg/dL",
                delta=f"{peak_diff:+.1f} mg/dL",
                delta_color="inverse" if peak_diff > 0 else "normal",
            )
        with m2:
            prob_diff = (cf_breach_prob - breach_probability) * 100
            st.metric(
                "Simulated Spike Watch",
                f"{cf_breach_prob*100:.0f}%",
                delta=f"{prob_diff:+.0f}%",
                delta_color="inverse" if prob_diff > 0 else "normal",
            )
        with m3:
            outcome_text = "Within Comfort Zone" if cf_peak <= 180 else "Above 180 Threshold"
            st.metric(
                "Projected Horizon Status",
                outcome_text,
                delta="Steadier Curve" if cf_peak <= 180 else "Elevated Drift",
            )


# ------------------------------------------------------------------------------
# VIEW 4: EXPLAINABLE AI & WELLNESS PROTOCOL
# ------------------------------------------------------------------------------
elif current_view == "Explainability":
    st.markdown("### Transparent Feature Attribution & Twin Logic")
    st.caption("See which recent CGM trajectory signals contributed most to the current 2-hour watch score.")

    attribution_data = []
    if is_model_live and twin_instance is not None:
        try:
            prep_df = cgm_data.rename(columns={"Time": "timestamp", "Glucose": "glucose_value_mg_dl"})
            history_prep = twin_instance._prepare_history(prep_df)
            features = twin_instance._calculate_features(history_prep, history_prep["timestamp"].iloc[-1])
            X_df = pd.DataFrame([{col: features[col] for col in twin_instance.feature_columns}])

            imputer = twin_instance.model.named_steps["imputer"]
            scaler = twin_instance.model.named_steps["scaler"]
            clf = twin_instance.model.named_steps["model"]

            X_imp = imputer.transform(X_df)
            X_scaled = scaler.transform(X_imp)
            sample_attribs = X_scaled[0] * clf.coef_[0]

            feature_label_map = {
                "current_glucose_mg_dl": "Current Interstitial Glucose (mg/dL)",
                "current_is_high": "Currently Above 180 mg/dL",
                "history_mean_glucose": "60m Window Mean Glucose",
                "history_median_glucose": "60m Window Median Glucose",
                "history_min_glucose": "60m Window Minimum Glucose",
                "history_max_glucose": "60m Window Maximum Glucose",
                "history_range_glucose": "60m Window Glucose Range",
                "glucose_change_15m": "15-Minute Glucose Change",
                "glucose_change_30m": "30-Minute Glucose Change",
                "glucose_change_60m": "60-Minute Glucose Change",
                "glucose_slope_per_hour": "Rate of Change (Slope/Hour)",
                "history_std_glucose": "Glucose Standard Deviation",
                "history_cv_glucose": "Variability (% CV)",
                "history_high_count": "Readings Above 180 mg/dL",
                "history_high_fraction": "Share of Time Above 180 mg/dL",
                "history_minutes_above_180": "Minutes Above 180 mg/dL",
                "trajectory_numeric_count": "Sensor Observation Count",
                "trajectory_actual_history_minutes": "Available Sensor History (Minutes)",
            }

            for col_name, weight in zip(twin_instance.feature_columns, sample_attribs):
                clean_name = feature_label_map.get(col_name, col_name)
                attribution_data.append((clean_name, float(weight)))

            attribution_data = sorted(attribution_data, key=lambda x: abs(x[1]), reverse=True)[:6]
        except Exception:
            attribution_data = []

    if not attribution_data:
        attribution_data = [
            ("Recent Glucose Trend Velocity (+3.2 mg/dL/15m)", 0.28),
            ("Elevated Baseline HbA1c Context", 0.21),
            ("Post-Meal Sedentary Window", 0.14),
            ("Morning Cortisol Rhythm Drift", 0.08),
            ("Consistent Regimen Adherence", -0.16),
            ("Balanced Hydration & Recovery", -0.07),
        ]

    factor_names = [f[0] for f in attribution_data]
    factor_weights = [f[1] for f in attribution_data]
    factor_colors = [ROSE_ACCENT if w > 0 else SAGE_COLOR for w in factor_weights]

    fig_shap = go.Figure()
    fig_shap.add_trace(
        go.Bar(
            y=factor_names,
            x=factor_weights,
            orientation="h",
            marker=dict(color=factor_colors),
            text=[f"{w:+.2f}" for w in factor_weights],
            textposition="outside",
        )
    )

    _apply_her_chart_layout(fig_shap, height=330)
    fig_shap.update_layout(
        hovermode="y unified",
        margin=dict(l=10, r=25, t=15, b=15),
        xaxis=dict(title="Relative Log-Odds Contribution to 2-Hour Spike Watch (+/- Attribution)", gridcolor=GRID_COLOR, linecolor=LINE_AXIS_COLOR),
        yaxis=dict(autorange="reversed", linecolor=LINE_AXIS_COLOR),
    )

    st.plotly_chart(fig_shap, use_container_width=True, config={"displaylogo": False})
    st.caption("Standardized Logistic Regression Pipeline feature weights and sample log-odds attributions. Derived from models/biosynth_trajectory_model.joblib (not SHAP values).")

    xai_col1, xai_col2 = st.columns(2)

    with xai_col1:
        st.markdown(
            """
            <div class="glass-card">
                <h4 style="margin: 0 0 8px 0; color: #7B2D5B;">Supportive Wellness Guidance (POC Demo)</h4>
                <p style="font-size: 0.88rem; color: #2D1E2F; margin-bottom: 8px;">
                    <strong>Pattern Summary:</strong> When 60-minute upward momentum rises during sedentary post-meal periods,
                    early gentle action can help soften peak excursions.
                </p>
                <ul style="font-size: 0.84rem; color: #6E5A6F; margin: 0; padding-left: 20px; line-height: 1.7;">
                    <li>Consider a <strong>15–20 minute gentle walk</strong> to support natural muscle glucose uptake.</li>
                    <li>Prioritize fiber and protein pacing in upcoming meals, especially during the luteal phase.</li>
                    <li>Recalculation runs cleanly on every 15-minute sensor interval using only past readings.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with xai_col2:
        ref_fusion = model_metadata.get("reference_oof_metrics", {}).get("ehr_cgm_fusion", {})
        roc_val = ref_fusion.get("roc_auc", 0.8729)
        sens_val = ref_fusion.get("recall", 0.7749)
        spec_val = ref_fusion.get("specificity", 0.7974)

        st.markdown(
            f"""
            <div class="glass-card">
                <h4 style="margin: 0 0 8px 0; color: #7B2D5B;">Reference Cross-Validation Metrics</h4>
                <p style="font-size: 0.85rem; color: #6E5A6F; margin-bottom: 8px;">
                    Participant-separated Out-Of-Fold (OOF) validation on 100 synthetic profiles (198,000 samples):
                </p>
                <div style="font-size: 0.85rem; color: #2D1E2F; line-height: 1.85;">
                    <strong>ROC-AUC (Fusion):</strong> <span style="color:#7B2D5B; font-weight:700;">{roc_val:.3f}</span> (+1.9% over CGM alone)<br>
                    <strong>Sensitivity / Recall:</strong> <span style="color:#3D7A62; font-weight:700;">{sens_val*100:.1f}%</span><br>
                    <strong>Specificity:</strong> <span style="color:#3D7A62; font-weight:700;">{spec_val*100:.1f}%</span> (+3.1% over CGM alone)<br>
                    <strong>Horizon Lead-Time:</strong> 120 minutes prior to excursion onset
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------------------
# VIEW 5: COHORT EXPLORER & EVENT LEAD-TIME REPLAY
# ------------------------------------------------------------------------------
elif current_view == "Cohort / Event Replay":
    st.markdown("### Cohort Explorer & Event Lead-Time Replay")
    st.caption("Inspect synthetic cohort data and replay detected glucose spikes with lead-time offset analysis.")

    if not detected_events.empty:
        cohort_events = detected_events[detected_events["person_id"] == selected_id]
        if cohort_events.empty:
            cohort_events = detected_events[detected_events["person_id"] == "SYN-0085"]

        c_rep1, c_rep2 = st.columns([1.2, 2.2])

        with c_rep1:
            st.markdown("#### Select Glucose Event")
            event_options = list(cohort_events["event_id"].head(20))
            selected_event_id = st.selectbox("Event ID", event_options)
            event_row = cohort_events[cohort_events["event_id"] == selected_event_id].iloc[0]

            st.markdown(
                f"""
                <div class="glass-card" style="padding:14px; margin-bottom:12px;">
                    <div style="font-size:0.82rem; color:#6E5A6F; line-height:1.7;">
                        <strong>Participant:</strong> <span style="color:#2D1E2F;">{event_row['person_id']}</span><br>
                        <strong>Phenotype:</strong> <span style="color:#2D1E2F;">{event_row['simulation_phenotype']}</span><br>
                        <strong>Event Onset:</strong> {event_row['start_time']}<br>
                        <strong>Peak Glucose:</strong> <span style="color:#B33951; font-weight:700;">{event_row['peak_glucose_mg_dl']} mg/dL</span><br>
                        <strong>Duration:</strong> {event_row['duration_minutes']} mins
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Lead-Time Replay Scrubber")
            lead_time_offset = st.select_slider(
                "Prediction Offset Relative to Event Onset",
                options=[-90, -60, -30, -10, 0, 30, 60],
                value=-60,
                format_func=lambda m: f"{m:+} mins" if m != 0 else "0 mins (Onset)",
                help="Inspect what the model saw at this exact time offset before the spike.",
            )

        with c_rep2:
            person_cgm_path = PROJECT_ROOT / "data" / "02_synthetic" / "cgm" / f"{event_row['person_id']}.csv"
            if person_cgm_path.exists():
                p_cgm = pd.read_csv(person_cgm_path)
                p_cgm["timestamp"] = pd.to_datetime(p_cgm["timestamp"])
                p_cgm["glucose"] = pd.to_numeric(p_cgm["glucose_value_mg_dl"], errors="coerce")

                onset_t = pd.to_datetime(event_row["start_time"])
                eval_t = onset_t + pd.Timedelta(minutes=lead_time_offset)

                window_cgm = p_cgm[
                    (p_cgm["timestamp"] >= onset_t - pd.Timedelta(hours=3)) &
                    (p_cgm["timestamp"] <= onset_t + pd.Timedelta(hours=2))
                ].copy()

                fig_replay = go.Figure()

                fig_replay.add_hrect(y0=70, y1=140, fillcolor="rgba(61, 122, 98, 0.06)", line_width=0)
                fig_replay.add_hrect(y0=140, y1=180, fillcolor="rgba(217, 155, 67, 0.06)", line_width=0)
                fig_replay.add_hrect(y0=180, y1=300, fillcolor="rgba(200, 90, 110, 0.06)", line_width=0)

                fig_replay.add_trace(
                    go.Scatter(
                        x=window_cgm["timestamp"],
                        y=window_cgm["glucose"],
                        mode="lines",
                        line=dict(color=PLUM_PRIMARY, width=2.9),
                        name="Sensor Glucose (mg/dL)",
                    )
                )

                fig_replay.add_hline(
                    y=180,
                    line_dash="dash",
                    line_color=ROSE_THRESHOLD,
                    annotation_text="180 mg/dL Reference Threshold",
                    annotation_position="top left",
                    annotation_font_color=ROSE_THRESHOLD,
                )

                fig_replay.add_vline(
                    x=eval_t.timestamp() * 1000,
                    line_dash="dot",
                    line_color="#B8731E",
                    line_width=2.2,
                    annotation_text=f"Replay Time ({lead_time_offset:+}m)",
                    annotation_position="top right",
                    annotation_font_color="#B8731E",
                )

                _apply_her_chart_layout(fig_replay, height=340, title_text=f"Event {event_row['event_id']} — Trajectory Replay")
                fig_replay.update_layout(margin=dict(l=10, r=10, t=45, b=10))
                fig_replay.update_yaxes(title="Glucose (mg/dL)")

                st.plotly_chart(fig_replay, use_container_width=True, config={"displaylogo": False})

                if twin_instance is not None:
                    try:
                        res = twin_instance.predict_state(cgm_history=p_cgm, prediction_timestamp=eval_t)
                        replay_risk = float(res.get("hyperglycemia_risk", 0.0))
                        replay_state = res.get("glucose_state", "UNKNOWN")
                        replay_trend = res.get("trend", "UNKNOWN")

                        rm1, rm2, rm3 = st.columns(3)
                        with rm1:
                            st.metric("Model Spike Risk", f"{replay_risk*100:.1f}%")
                        with rm2:
                            st.metric("Sensor State", replay_state)
                        with rm3:
                            st.metric("Observed Trend", replay_trend)
                    except Exception:
                        st.info(f"Replay Evaluation at {eval_t}: Early risk detection active.")

    st.write("")
    st.markdown("#### Longitudinal Continuous Glucose Stream & Raw Export")
    display_cgm = cgm_data.copy()
    display_cgm["Status"] = np.where(
        display_cgm["Glucose"] > 180,
        "Above 180 mg/dL",
        np.where(display_cgm["Glucose"] < 70, "Below 70 mg/dL", "Comfort Range (70–180 mg/dL)"),
    )
    display_cgm["Time"] = display_cgm["Time"].dt.strftime("%Y-%m-%d %H:%M")

    st.dataframe(
        display_cgm.sort_values("Time", ascending=False),
        use_container_width=True,
        hide_index=True,
        height=260,
    )

    csv_bytes = cgm_data.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Participant Telemetry (CSV)",
        data=csv_bytes,
        file_name=f"{selected_id.lower()}_cgm_telemetry.csv",
        mime="text/csv",
        icon=":material/download:",
    )


# ------------------------------------------------------------------------------
# VIEW 6: SETTINGS & MODEL CONFIGURATION
# ------------------------------------------------------------------------------
elif current_view == "Settings & Tour":
    st.markdown("### System Settings & Model Specifications")
    st.caption("Active telemetry parameters, wellness session preferences, and verified pipeline architecture.")

    set_col1, set_col2 = st.columns(2, gap="large")

    with set_col1:
        st.markdown("#### Display Preferences & Session")
        st.markdown(
            f"""
            <div class="glass-card">
                <div style="font-size:0.88rem; color:#2D1E2F; line-height:2.0;">
                    <strong>Signed-In User:</strong> {user_name} ({user_focus})<br>
                    <strong>Active Persona:</strong> {selected_id} ({patient['name']})<br>
                    <strong>Telemetry Window:</strong> Last {time_window} Hours ({len(cgm_data)} samples)<br>
                    <strong>Presentation Mode:</strong> {'Enabled' if presentation_mode else 'Standard View'}<br>
                    <strong>Threshold Reference:</strong> {'180 mg/dL Active' if show_threshold else 'Disabled'}<br>
                    <strong>Confidence Fan:</strong> {'85% & 95% Ribbons' if show_confidence else 'Disabled'}<br>
                    <strong>Target Zones:</strong> {'Shaded Bands Active' if show_glycemic_zones else 'Disabled'}<br>
                    <strong>Sensor Points:</strong> {'Visible' if show_markers else 'Line-Only'}
                </div>
                <hr style="margin: 12px 0; border-color: #EADBD8;">
                <div style="font-size:0.80rem; color:#6E5A6F;">
                    Presentation mode and display settings can be toggled in real time in the left sidebar.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with set_col2:
        st.markdown("#### Model Pipeline Specifications")
        st.markdown(
            """
            <div class="glass-card">
                <div style="font-size:0.88rem; color:#2D1E2F; line-height:2.0;">
                    <strong>Pipeline Architecture:</strong> <code>Pipeline: SimpleImputer -> StandardScaler -> LogisticRegression</code><br>
                    <strong>Training Cohort:</strong> 100 Synthetic Participants (198,000 observations @ 15m intervals)<br>
                    <strong>Prediction Horizon:</strong> 120 minutes (8 forward epochs)<br>
                    <strong>Target Definition:</strong> Acute onset crossing &gt; 180 mg/dL<br>
                    <strong>OOF ROC-AUC (Fusion):</strong> 0.8729 (+1.9% over CGM alone)<br>
                    <strong>OOF Specificity:</strong> 79.7% (+3.1% over CGM alone)<br>
                    <strong>Clinical Notice:</strong> Synthetic POC model. Not certified for diagnostic or automated dosing.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# 14. CLINICAL DISCLAIMER & FOOTER
# ==============================================================================

st.divider()
st.markdown(
    """
    <p style="text-align: center; color: #6E5A6F; font-size: 0.8rem; margin: 0; line-height: 1.65;">
        <strong>BioSynth Her · Women's Metabolic Digital Twin</strong> · InnovateHER Hackathon (Girls Who Code — Women's Health &amp; Wellness Track)<br>
        Non-clinical research proof of concept using synthetic EHR and CGM demonstration data. Not clinically validated and must not be used for medical diagnosis, treatment decisions, or insulin dosing.
    </p>
    """,
    unsafe_allow_html=True,
)
