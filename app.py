"""
CardioMind AI — Clinical Heart Disease Risk & Explainability App.
Horus University — Egypt (HUE) | Faculty of Artificial Intelligence.
Single-file executive Streamlit app synced 1:1 with the Random Forest pipeline and Power BI.
"""

from __future__ import annotations

import io, json
from pathlib import Path
from typing import Any
import joblib, numpy as np, pandas as pd, plotly.graph_objects as go, shap, streamlit as st

BASE_DIR = Path(__file__).resolve().parent
NAVY, NAVY_DARK, GOLD = "#1B365D", "#112440", "#C59B27"
CRIMSON, AMBER, TEAL, SLATE, BORDER = "#B91C1C", "#D97706", "#0F766E", "#475569", "#E2E8F0"
FONT = "Inter, Segoe UI, -apple-system, sans-serif"

NUM_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope"]
FEATURES = NUM_COLS + CAT_COLS

LABELS = {
    "cp": "Chest Pain Type", "exang": "Exercise Angina", "thalach": "Max Heart Rate",
    "oldpeak": "ST Depression", "age": "Patient Age", "slope": "ST Slope",
    "sex": "Biological Sex", "chol": "Cholesterol", "trestbps": "Resting BP",
    "fbs": "Fasting Blood Sugar", "restecg": "Resting ECG",
}
OPTIONS = {
    "cp": ["Asymptomatic", "Non-Anginal Pain", "Atypical Angina", "Typical Angina"], "exang": ["No", "Yes"],
    "sex": ["Male", "Female"], "fbs": ["Normal (<=120)", "High (>120)"],
    "restecg": ["Normal", "LV Hypertrophy", "ST-T Abnormality"], "slope": ["Upsloping", "Flat", "Downsloping"],
}
UCI_CODES = {
    "sex": {"1": "Male", "1.0": "Male", "m": "Male", "0": "Female", "0.0": "Female", "f": "Female"},
    "cp": {"1": "Typical Angina", "1.0": "Typical Angina", "2": "Atypical Angina", "2.0": "Atypical Angina", "3": "Non-Anginal Pain", "3.0": "Non-Anginal Pain", "4": "Asymptomatic", "4.0": "Asymptomatic"},
    "fbs": {"1": "High (>120)", "1.0": "High (>120)", "high": "High (>120)", "0": "Normal (<=120)", "0.0": "Normal (<=120)", "normal": "Normal (<=120)"},
    "restecg": {"0": "Normal", "0.0": "Normal", "1": "ST-T Abnormality", "1.0": "ST-T Abnormality", "2": "LV Hypertrophy", "2.0": "LV Hypertrophy"},
    "exang": {"1": "Yes", "1.0": "Yes", "0": "No", "0.0": "No"},
    "slope": {"1": "Upsloping", "1.0": "Upsloping", "2": "Flat", "2.0": "Flat", "3": "Downsloping", "3.0": "Downsloping"},
}
PRESETS = {
    "High-Risk Case": {"age": 64, "sex": "Male", "cp": "Asymptomatic", "trestbps": 152, "chol": 286, "fbs": "High (>120)", "restecg": "LV Hypertrophy", "thalach": 112, "exang": "Yes", "oldpeak": 2.4, "slope": "Flat"},
    "Borderline Case (0.40 vs 0.50)": {"age": 56, "sex": "Male", "cp": "Non-Anginal Pain", "trestbps": 138, "chol": 245, "fbs": "Normal (<=120)", "restecg": "Normal", "thalach": 144, "exang": "No", "oldpeak": 1.0, "slope": "Flat"},
    "Low-Risk Case": {"age": 42, "sex": "Female", "cp": "Atypical Angina", "trestbps": 118, "chol": 198, "fbs": "Normal (<=120)", "restecg": "Normal", "thalach": 174, "exang": "No", "oldpeak": 0.0, "slope": "Upsloping"},
}

st.set_page_config(page_title="CardioMind AI — Clinical Risk Support", layout="wide", initial_sidebar_state="collapsed")


def inject_styles() -> None:
    """Applies Inter font, hides default Streamlit chrome, and styles navbar, pills, and cards."""
    st.markdown(f"""<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    header[data-testid="stHeader"], div[data-testid="stToolbar"], div[data-testid="stDecoration"],
    section[data-testid="stSidebar"], button[data-testid="stSidebarCollapsedControl"],
    div[data-testid="collapsedControl"], #MainMenu, footer {{ display: none !important; }}
    .stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp div {{ font-family: {FONT}; }}
    .stApp {{ background: #F8FAFC; color: #0F172A; }}
    .block-container {{ max-width: 1320px; padding: 4.35rem 1.5rem 1.4rem 1.5rem !important; }}
    .cm-nav {{ position: fixed; top: 0; left: 0; right: 0; z-index: 999; background: linear-gradient(90deg, {NAVY} 0%, {NAVY_DARK} 100%); border-bottom: 3px solid {GOLD}; box-shadow: 0 2px 10px rgba(15,23,42,0.14); }}
    .cm-nav-in {{ max-width: 1320px; margin: 0 auto; padding: 0 1.5rem; height: 60px; display: flex; justify-content: space-between; align-items: center; gap: 1rem; }}
    .cm-brand {{ display: flex; align-items: center; gap: 0.7rem; }}
    .cm-brand-ttl {{ font-size: 1.15rem; font-weight: 700; color: {GOLD}; line-height: 1.15; letter-spacing: -0.01em; }} .cm-brand-sub {{ font-size: 0.75rem; color: #CBD5E1; }}
    .cm-nav-badge {{ background: rgba(255,255,255,0.08); border: 1px solid rgba(197,155,39,0.45); color: #F8FAFC; border-radius: 999px; padding: 0.34rem 0.9rem; font-size: 0.78rem; font-weight: 500; white-space: nowrap; }}
    .cm-nav-badge strong {{ color: #FDE68A; font-weight: 600; }}
    div[data-testid="stRadio"] > div[role="radiogroup"] {{ display: inline-flex !important; flex-direction: row !important; gap: 4px; background: #F1F5F9; padding: 4px; border-radius: 10px; border: 1px solid {BORDER}; }}
    div[data-testid="stRadio"] label {{ background: transparent; border-radius: 7px; padding: 0.35rem 0.9rem !important; margin: 0 !important; cursor: pointer; }}
    div[data-testid="stRadio"] label > div:first-child {{ display: none !important; }}
    div[data-testid="stRadio"] label:has(input:checked) {{ background: {NAVY} !important; box-shadow: 0 1px 3px rgba(15,23,42,0.16); }}
    div[data-testid="stRadio"] label:has(input:checked) p {{ color: #FFFFFF !important; font-weight: 600 !important; }}
    div[data-testid="stRadio"] label p {{ color: #334155 !important; font-size: 0.83rem !important; font-weight: 500 !important; white-space: nowrap !important; }}
    [class*="st-key-card_"], .st-key-ctrl_bar {{ background: #FFFFFF !important; border: 1px solid {BORDER} !important; border-radius: 12px !important; box-shadow: 0 1px 4px rgba(15,23,42,0.05) !important; }}
    [class*="st-key-card_"] {{ padding: 1rem 1.25rem !important; }} .st-key-ctrl_bar {{ padding: 0.6rem 1.2rem !important; }}
    .st-key-card_gauge, .st-key-card_verdict {{ overflow: hidden !important; }}
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, section[data-testid="stFileUploaderDropzone"] {{ background: #FFFFFF !important; color: #0F172A !important; border-color: #CBD5E1 !important; border-radius: 8px !important; }}
    section[data-testid="stFileUploaderDropzone"] * {{ color: #1E293B !important; }}
    div[data-testid="stExpander"] {{ background: #FFFFFF; border: 1px solid {BORDER}; border-radius: 12px; box-shadow: 0 1px 4px rgba(15,23,42,0.05); }}
    .stButton > button {{ border-radius: 10px; font-weight: 600; font-size: 0.84rem; background: #FFFFFF; color: {NAVY}; border: 1px solid #CBD5E1; padding: 0.45rem 0.9rem; }}
    .stButton > button:hover {{ border-color: {GOLD}; background: #FFFBEB; color: {NAVY}; }} .stButton > button[kind="primary"] {{ background: #FFFBEB; color: {NAVY}; border: 1.5px solid {GOLD}; }}
    .cm-sec {{ font-size: 0.94rem; font-weight: 700; color: {NAVY}; margin: 0 0 0.5rem 0; letter-spacing: -0.01em; }} .cm-ctrl-lbl {{ font-size: 0.7rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.25rem; }}
    .cm-badge {{ display: inline-block; padding: 0.22rem 0.72rem; border-radius: 999px; font-size: 0.77rem; font-weight: 700; }} .cm-kpi {{ background: #FFFFFF; border: 1px solid {BORDER}; border-radius: 12px; padding: 0.95rem 1.15rem; box-shadow: 0 1px 4px rgba(15,23,42,0.05); margin-bottom: 0.85rem; }}
    .cm-kl {{ font-size: 0.72rem; font-weight: 700; color: {SLATE}; text-transform: uppercase; letter-spacing: 0.05em; }} .cm-kv {{ font-size: 1.75rem; font-weight: 700; color: {NAVY}; margin: 0.14rem 0; }} .cm-ks {{ font-size: 0.75rem; color: #64748B; }}
    .cm-audit {{ background: #FFFBEB; border: 1px solid #FDE68A; border-left: 4px solid {GOLD}; border-radius: 10px; padding: 0.7rem 1rem; margin-bottom: 0.85rem; font-size: 0.84rem; color: #1E293B; }}
    .cm-footer {{ margin-top: 1.25rem; padding-top: 0.8rem; border-top: 1px solid {BORDER}; text-align: center; font-size: 0.77rem; color: #64748B; }}
    </style>""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    """Loads the zero-leakage sklearn Pipeline, TreeSHAP explainer, and verified metadata."""
    pipeline = joblib.load(BASE_DIR / "models" / "cardiomind_rf_pipeline.joblib")
    return pipeline, shap.TreeExplainer(pipeline.named_steps["classifier"]), json.loads((BASE_DIR / "models" / "cardiomind_metadata.json").read_text(encoding="utf-8"))


def sanitize_inputs(df_in: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Stage-A deterministic cleaning: flags impossible zeros as NaN and normalizes labels."""
    out, audit = pd.DataFrame(index=df_in.index), {"impossible_zeros": 0, "missing_cells": 0}
    for col in NUM_COLS:
        s = pd.to_numeric(df_in[col], errors="coerce").astype("float64") if col in df_in.columns else pd.Series(np.nan, index=df_in.index, dtype="float64")
        if col in ("chol", "trestbps"):
            bad = s.notna() & (s <= 0)
            audit["impossible_zeros"] += int(bad.sum())
            s = s.mask(bad, np.nan)
        out[col] = s
    for col in CAT_COLS:
        lookup = {**{opt.lower(): opt for opt in OPTIONS[col]}, **UCI_CODES[col]}
        vals = [np.nan if pd.isna(v) else lookup.get(str(v).strip().lower(), np.nan) for v in df_in[col].tolist()] if col in df_in.columns else [np.nan] * len(df_in)
        out[col] = pd.Series(vals, index=df_in.index, dtype="object")
    audit["missing_cells"] = int(out.isna().sum().sum())
    return out[FEATURES], audit


def compute_shap_drivers(pipeline: Any, explainer: Any, X_df: pd.DataFrame) -> tuple[float, pd.Series]:
    """Computes exact TreeSHAP values for class 1 and sums one-hot columns back to parent features."""
    pre = pipeline.named_steps["preprocessor"]
    X_trans = pre.transform(X_df)
    all_names = NUM_COLS + list(pre.named_transformers_["cat"].named_steps["encoder"].get_feature_names_out(CAT_COLS))
    raw_sv = explainer.shap_values(X_trans)
    arr = np.asarray(raw_sv[1] if isinstance(raw_sv, list) else raw_sv, dtype=float)
    sv = arr[:, :, 1] if arr.ndim == 3 else arr
    exp = explainer.expected_value
    base_val = float(np.asarray(exp).ravel()[1]) if isinstance(exp, (list, tuple, np.ndarray)) else float(exp)
    return base_val, pd.Series({f: float(sv[0, all_names.index(f)]) if f in NUM_COLS else float(sv[0, [i for i, n in enumerate(all_names) if n.startswith(f + "_")]].sum()) for f in FEATURES})


def classify_tier(prob: float, cutoff: float = 0.40) -> tuple[str, str, str]:
    """Returns (Risk Tier, badge CSS, Clinical Action)."""
    if prob >= 0.65:
        return "High Risk", f"background:#FEF2F2;color:{CRIMSON};border:1px solid #FECACA;", "Urgent Cardiology Review"
    if prob >= cutoff:
        return "Moderate Risk", f"background:#FFFBEB;color:{AMBER};border:1px solid #FDE68A;", "Diagnostic Follow-Up"
    return "Low Risk", f"background:#F0FDFA;color:{TEAL};border:1px solid #99F6E4;", "Routine Preventive Care"


def make_gauge(prob: float, cutoff: float) -> go.Figure:
    """Risk probability gauge with crisp Inter font and unclipped 0-100 ticks at 1280px+."""
    bar_col = CRIMSON if prob >= 0.65 else (AMBER if prob >= cutoff else TEAL)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 30, "color": NAVY, "family": FONT}},
        title={"text": "CAD Risk Probability", "font": {"size": 13, "color": SLATE, "family": FONT}},
        gauge={"axis": {"range": [0, 100], "tickmode": "array", "tickvals": [0, 20, 40, 60, 80, 100], "tickfont": {"size": 11, "color": SLATE, "family": FONT}},
               "bar": {"color": bar_col, "thickness": 0.30}, "bgcolor": "#FFFFFF", "bordercolor": BORDER,
               "steps": [{"range": [0, cutoff * 100], "color": "#CCFBF1"}, {"range": [cutoff * 100, 65], "color": "#FEF3C7"}, {"range": [65, 100], "color": "#FEE2E2"}],
               "threshold": {"line": {"color": NAVY, "width": 3}, "thickness": 0.85, "value": cutoff * 100}},
    ))
    fig.update_layout(height=252, margin=dict(l=30, r=30, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT))
    return fig


def make_top5_shap_bar(shap_row: pd.Series, patient: dict) -> go.Figure:
    """Horizontal bar chart of Top 5 SHAP risk drivers with symmetric non-overlapping bounds."""
    top5 = shap_row.reindex(shap_row.abs().sort_values(ascending=False).head(5).index).iloc[::-1]
    vals = top5.values * 100
    y_labels = [f"{LABELS[k]} ({'Imputed' if pd.isna(patient[k]) else patient[k]})" for k in top5.index]
    bound = max(float(np.abs(vals).max()), 8.0) * 1.45
    fig = go.Figure(go.Bar(
        x=vals, y=y_labels, orientation="h", cliponaxis=False,
        marker_color=[CRIMSON if v > 0 else TEAL for v in vals],
        text=[f"{v:+.1f}%" for v in vals], textposition="outside", textfont=dict(size=11, family=FONT, color="#1E293B"),
    ))
    fig.update_layout(
        title=dict(text="Top 5 SHAP Risk Drivers<br><span style='font-size:11px;color:#64748B;font-weight:500;'>Red: Increases Risk  |  Teal: Protective</span>", font=dict(size=13.5, color=NAVY, family=FONT), x=0, xanchor="left"),
        xaxis=dict(title=dict(text="Risk Impact (percentage points)", font=dict(size=11.5, color=SLATE, family=FONT)), range=[-bound, bound], gridcolor="#E2E8F0", zeroline=True, zerolinecolor=NAVY, tickfont=dict(size=11, family=FONT)),
        yaxis=dict(automargin=True, tickfont=dict(size=11.5, family=FONT, color="#1E293B"), ticks="outside", ticklen=6, tickcolor="rgba(0,0,0,0)"),
        height=296, margin=dict(l=20, r=55, t=54, b=46), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(family=FONT),
    )
    return fig


def apply_preset(preset_name: str) -> None:
    """on_click callback: directly overwrites all p_* widget keys before widgets render."""
    vals = PRESETS[preset_name]
    for k, v in vals.items():
        st.session_state[f"p_{k}"] = float(v) if k == "oldpeak" else (int(v) if k in NUM_COLS else str(v))
    st.session_state["p_chol_unknown"] = False
    st.session_state["saved_patient"], st.session_state["saved_chol_unknown"], st.session_state["active_preset"] = dict(vals), False, preset_name


def ensure_patient_keys() -> None:
    """Initializes or restores p_* widget keys cleanly on first load or after switching tabs."""
    if "saved_patient" not in st.session_state:
        apply_preset("High-Risk Case")
    elif "p_age" not in st.session_state:
        for k, v in st.session_state["saved_patient"].items():
            st.session_state[f"p_{k}"] = float(v) if k == "oldpeak" else (int(v) if k in NUM_COLS else str(v))
        st.session_state["p_chol_unknown"] = bool(st.session_state.get("saved_chol_unknown", False))


def render_patient_screening(pipeline: Any, explainer: Any, meta: dict, cutoff: float) -> None:
    """Tab 1: Single-patient screening with Top 5 predictors, equal-height verdict, and Top 5 SHAP."""
    ensure_patient_keys()
    active = st.session_state.get("active_preset", "")
    for col, name in zip(st.columns(3, gap="small"), PRESETS.keys()):
        col.button(name, key=f"btn_{name}", on_click=apply_preset, args=(name,), type="primary" if active == name else "secondary", width="stretch")

    left, right = st.columns([1.0, 1.35], gap="large")
    with left:
        with st.container(border=True, key="card_inputs"):
            st.markdown('<div class="cm-sec">Primary Clinical Predictors (Top 5 Drivers)</div>', unsafe_allow_html=True)
            cp = st.selectbox("Chest Pain Type (cp)", OPTIONS["cp"], key="p_cp")
            exang = st.selectbox("Exercise-Induced Angina (exang)", OPTIONS["exang"], key="p_exang")
            thalach = st.slider("Max Heart Rate Achieved (thalach, bpm)", min_value=60, max_value=210, step=1, key="p_thalach")
            oldpeak = st.slider("Exercise ST Depression (oldpeak, mm)", min_value=-2.0, max_value=6.5, step=0.1, key="p_oldpeak")
            age = st.slider("Patient Age (age, years)", min_value=28, max_value=85, step=1, key="p_age")
        with st.expander("Additional Clinical Readings (Optional)", expanded=False):
            c1, c2 = st.columns(2)
            sex, slope = c1.selectbox("Biological Sex (sex)", OPTIONS["sex"], key="p_sex"), c2.selectbox("Peak Exercise ST Slope (slope)", OPTIONS["slope"], key="p_slope")
            trestbps = st.slider("Resting Blood Pressure (trestbps, mm Hg)", min_value=80, max_value=210, step=1, key="p_trestbps")
            chol_unknown = st.checkbox("Leave Cholesterol Blank (Demonstrate Zero-Leakage Imputer)", key="p_chol_unknown")
            chol_val = st.slider("Serum Cholesterol (chol, mg/dl)", min_value=100, max_value=560, step=1, disabled=chol_unknown, key="p_chol")
            c3, c4 = st.columns(2)
            fbs, restecg = c3.selectbox("Fasting Blood Sugar > 120 (fbs)", OPTIONS["fbs"], key="p_fbs"), c4.selectbox("Resting ECG (restecg)", OPTIONS["restecg"], key="p_restecg")

        chol = np.nan if chol_unknown else chol_val
        patient = {"age": age, "trestbps": trestbps, "chol": chol, "thalach": thalach, "oldpeak": oldpeak, "sex": sex, "cp": cp, "fbs": fbs, "restecg": restecg, "exang": exang, "slope": slope}
        st.session_state["saved_patient"], st.session_state["saved_chol_unknown"] = {**patient, "chol": int(chol_val)}, bool(chol_unknown)

    X_clean, _ = sanitize_inputs(pd.DataFrame([patient]))
    prob = float(pipeline.predict_proba(X_clean)[0, 1])
    base_val, shap_row = compute_shap_drivers(pipeline, explainer, X_clean)
    tier, badge_css, action = classify_tier(prob, meta["screening_threshold"])
    is_pos = prob >= cutoff

    with right:
        g_col, v_col = st.columns([1.0, 1.05], gap="medium")
        with g_col, st.container(border=True, height=296, key="card_gauge"):
            st.plotly_chart(make_gauge(prob, cutoff), width="stretch", config={"displayModeBar": False})
        with v_col, st.container(border=True, height=296, key="card_verdict"):
            v_color, v_text = (CRIMSON, "Positive — Flag for Follow-Up") if is_pos else (TEAL, "Negative — Routine Care")
            note = f"<div style='margin-top:.55rem;padding:.4rem .6rem;background:#FFFBEB;border-left:3px solid {GOLD};border-radius:6px;font-size:.76rem;color:#1E293B;'><b>Cutoff Impact:</b> Flagged at 0.40, missed at 0.50.</div>" if 0.40 <= prob < 0.50 else ""
            st.markdown(f'<div class="cm-sec">Clinical Verdict</div><div style="margin:.35rem 0 .6rem 0;"><span class="cm-badge" style="{badge_css}">{tier}</span></div><div style="font-size:1.02rem;font-weight:700;color:{v_color};margin-bottom:.6rem;">{v_text}</div><div style="font-size:.83rem;color:{SLATE};line-height:1.78;"><b>Action:</b> {action}<br><b>At 0.40:</b> {"Positive" if prob>=0.40 else "Negative"} &nbsp;|&nbsp; <b>At 0.50:</b> {"Positive" if prob>=0.50 else "Negative"}<br><b>Baseline Risk:</b> {base_val*100:.1f}% &nbsp;|&nbsp; <b>Net Shift:</b> {(prob-base_val)*100:+.1f}%</div>{note}', unsafe_allow_html=True)
        with st.container(border=True, key="card_shap"):
            st.plotly_chart(make_top5_shap_bar(shap_row, patient), width="stretch", config={"displayModeBar": False})
            st.caption(f"Exact TreeSHAP Additivity: Baseline ({base_val*100:.1f}%) + All 11 Features ({float(shap_row.sum())*100:+.1f}%) = {prob*100:.1f}%")


def render_batch_screening(pipeline: Any, meta: dict, cutoff: float) -> None:
    """Tab 2: Upload new CSV/Excel cohorts for automated zero-leakage cleaning and triage."""
    demo_path = BASE_DIR / "data" / "sample_batch.csv"
    with st.container(border=True, key="card_upload"):
        c_up, c_btn = st.columns([2.2, 1.0], gap="medium")
        uploaded = c_up.file_uploader("Upload Patient File (CSV or Excel — human labels or raw UCI codes)", type=["csv", "xlsx"])
        with c_btn:
            st.markdown('<div style="height:1.65rem;"></div>', unsafe_allow_html=True)
            if st.button("Load 25-Patient Demo Batch", type="primary", width="stretch"):
                st.session_state["use_demo_batch"] = True

    raw_df, src_name = None, ""
    if uploaded is not None:
        st.session_state["use_demo_batch"] = False
        raw_df = pd.read_excel(uploaded) if uploaded.name.lower().endswith(".xlsx") else pd.read_csv(uploaded)
        src_name = uploaded.name
    elif st.session_state.get("use_demo_batch") and demo_path.is_file():
        raw_df, src_name = pd.read_csv(demo_path), "sample_batch.csv (Demo Batch)"
    if raw_df is None:
        st.info("Upload a CSV/Excel file with the 11 clinical attributes, or click 'Load 25-Patient Demo Batch'.")
        return

    X_clean, audit = sanitize_inputs(raw_df)
    probs = pipeline.predict_proba(X_clean)[:, 1]
    scored = X_clean.copy()
    scored.insert(0, "patient_id", raw_df["patient_id"].astype(str).values if "patient_id" in raw_df.columns else [f"NEW-{i:03d}" for i in range(1, len(scored) + 1)])
    scored["age_group"] = pd.cut(scored["age"], bins=[0, 39, 49, 59, 69, 120], labels=["<40", "40-49", "50-59", "60-69", "70+"]).astype(str)
    scored["ml_risk_probability"], scored["risk_pct"] = np.round(probs, 4), np.round(probs * 100, 1)
    scored["screening_verdict"] = np.where(probs >= cutoff, "Positive", "Negative")
    tiers = [classify_tier(p, meta["screening_threshold"]) for p in probs]
    scored["risk_tier"], scored["action_flag"] = [t[0] for t in tiers], [t[2] for t in tiers]
    scored = scored.sort_values("ml_risk_probability", ascending=False).reset_index(drop=True)

    st.markdown(f'<div class="cm-audit"><b>Data Audit ({src_name}):</b> Screened <b>{len(scored)}</b> patients | Fixed <b>{audit["impossible_zeros"]}</b> impossible zero(s) | Auto-imputed <b>{audit["missing_cells"]}</b> missing value(s) inside training-fit Pipeline.</div>', unsafe_allow_html=True)
    kpis = [
        ("Patients Screened", len(scored), NAVY, f"Flagged at {cutoff:.2f}: {int((probs >= cutoff).sum())}"),
        ("High Risk", int((scored["risk_tier"] == "High Risk").sum()), CRIMSON, "Probability >= 65%"),
        ("Moderate Risk", int((scored["risk_tier"] == "Moderate Risk").sum()), AMBER, "Probability 40% - 65%"),
        ("Low Risk", int((scored["risk_tier"] == "Low Risk").sum()), TEAL, "Probability < 40%"),
    ]
    for col, (lbl, val, color, sub) in zip(st.columns(4), kpis):
        col.markdown(f'<div class="cm-kpi"><div class="cm-kl">{lbl}</div><div class="cm-kv" style="color:{color};">{val}</div><div class="cm-ks">{sub}</div></div>', unsafe_allow_html=True)
    with st.container(border=True, key="card_watch"):
        st.markdown('<div class="cm-sec">Prioritized Clinical Watchlist</div>', unsafe_allow_html=True)
        cols_view = ["patient_id", "age", "sex", "cp", "exang", "thalach", "oldpeak", "risk_pct", "risk_tier", "screening_verdict", "action_flag"]
        st.dataframe(scored[cols_view].rename(columns={"patient_id": "ID", "age": "Age", "sex": "Sex", "cp": "Chest Pain", "exang": "ExAng", "thalach": "Max HR", "oldpeak": "Oldpeak", "risk_pct": "Risk %", "risk_tier": "Tier", "screening_verdict": "Verdict", "action_flag": "Action"}), width="stretch", hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("Download Scored CSV", data=scored.to_csv(index=False).encode("utf-8"), file_name="cardiomind_scored_batch.csv", mime="text/csv", width="stretch")
        xl = io.BytesIO()
        with pd.ExcelWriter(xl, engine="openpyxl") as w:
            scored.to_excel(w, sheet_name="Patients_Scored", index=False)
        d2.download_button("Download Power BI Excel (.xlsx)", data=xl.getvalue(), file_name="cardiomind_scored_powerbi.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")


def main() -> None:
    inject_styles()
    pipeline, explainer, meta = load_artifacts()
    rf_sc = meta["rf_test_screening"]
    st.markdown(f'<div class="cm-nav"><div class="cm-nav-in"><div class="cm-brand"><svg width="34" height="22" viewBox="0 0 64 40" fill="none"><path d="M4 22H16L21 10L28 32L35 6L41 26L46 22H60" stroke="{GOLD}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg><div><div class="cm-brand-ttl">CardioMind AI</div><div class="cm-brand-sub">Heart Disease Decision Support</div></div></div><div class="cm-nav-badge"><strong>Random Forest Tuned</strong> &nbsp;|&nbsp; ROC-AUC <strong>{rf_sc["ROC-AUC"]:.3f}</strong> &nbsp;|&nbsp; Recall <strong>{rf_sc["Recall"]*100:.1f}%</strong> @ 0.40</div></div></div>', unsafe_allow_html=True)

    with st.container(border=True, key="ctrl_bar"):
        c_tab, c_cut = st.columns([1.0, 1.25], gap="medium")
        with c_tab:
            st.markdown('<div class="cm-ctrl-lbl">Workspace</div>', unsafe_allow_html=True)
            tab = st.radio("Workspace", ["Patient Screening", "Batch Screening"], horizontal=True, label_visibility="collapsed", key="nav_tab")
        with c_cut:
            st.markdown('<div class="cm-ctrl-lbl">Decision Cutoff</div>', unsafe_allow_html=True)
            cutoff_lbl = st.radio("Decision Cutoff", ["Clinical Screening (0.40)", "Standard Cutoff (0.50)"], horizontal=True, label_visibility="collapsed", key="cutoff_mode")
    cutoff = 0.40 if "0.40" in cutoff_lbl else 0.50

    if tab == "Patient Screening":
        render_patient_screening(pipeline, explainer, meta, cutoff)
    else:
        render_batch_screening(pipeline, meta, cutoff)

    st.markdown('<div class="cm-footer">Horus University — Egypt (HUE) | Faculty of Artificial Intelligence &bull; Academic clinical decision support prototype (UCI n = 918).</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
