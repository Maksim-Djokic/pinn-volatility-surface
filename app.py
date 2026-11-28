# app.py
import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import torch
from plotly.subplots import make_subplots
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.pinn_model import OptionPricingPINN  # noqa: E402

# =============================================================================
# CONFIGURATION
# =============================================================================
R_RATE = 0.043   # 3-month US Treasury yield
Q_DIV = 0.012    # S&P 500 continuous dividend yield

# Penalty weights used in training (src/train.py). Keep in sync.
LAMBDAS = {"fly": 10.0, "cal": 2.0, "bull": 1.0, "bounds": 10.0}

PINN_PATH = "models/pinn_spy_surface.pth"
BASE_PATH = "models/baseline_spy_surface.pth"
CSV_PATH = "data/options_cache/spy_cleaned.csv"

SPLIT_FRAC = 0.80
SPLIT_SEED = 42        # must match the split used in training
AUDIT_GRID = 100       # N x N audit grid
TOL = 1e-6             # numerical tolerance for violation counting

# IV RMSE is computed offline by scripts/eval_iv_rmse.py and read from results/results.json.
# It is not recomputed inside the app.
RESULTS_PATH = "results/results.json"
SEEDS_PATH = "results/seed_results.json"


def load_json(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return {}


RESULTS = load_json(RESULTS_PATH)
SEEDS = load_json(SEEDS_PATH)
_shipped = RESULTS.get("shipped", {})
_seed_sum = SEEDS.get("summary", {})

if "pinn" in _seed_sum and "baseline" in _seed_sum:
    _n = _seed_sum["pinn"]["n_seeds"]
    IV_RMSE_TEST = {"PINN": _seed_sum["pinn"]["test_iv_rmse"]["mean"], "Baseline": _seed_sum["baseline"]["test_iv_rmse"]["mean"]}
    IV_RMSE_TRAIN = {"PINN": _seed_sum["pinn"]["train_iv_rmse"]["mean"], "Baseline": _seed_sum["baseline"]["train_iv_rmse"]["mean"]}
    TEST_LABEL = TRAIN_LABEL = f"{_n}-Seed Mean"
elif _shipped:
    IV_RMSE_TEST = {k: v["test"] for k, v in _shipped.items()}
    IV_RMSE_TRAIN = {k: v["train"] for k, v in _shipped.items()}
    TEST_LABEL = TRAIN_LABEL = "Shipped Checkpoint"
else:
    IV_RMSE_TEST, IV_RMSE_TRAIN, TEST_LABEL, TRAIN_LABEL = {}, {}, "", ""
HAVE_IV = bool(IV_RMSE_TEST)

# Extended moneyness range used to probe extrapolation outside the quoted strikes.
EXT_M_LO, EXT_M_HI = 0.6, 1.5

# Data snapshot context shown in the header box. Keep in sync with the cached CSV.
SPOT_REF = 762.63
SNAPSHOT_LABEL = "September 2026"

# Fixed display range for the Dupire surface (display only; the data is not clipped).
SIGMA_DISPLAY_MAX = 1.0

COLOR_PINN = "#00E5FF"
COLOR_BASE = "#FF5252"

# Dupire is evaluated only for T >= DUPIRE_T_MIN: ∂c/∂T and quote density are unreliable at ultra-short expiries.
DUPIRE_T_MIN = 0.10


def fast_iv(c_norm: float, m: float, T_val: float) -> float:
    """Black-Scholes implied vol (decimal) from a normalized call price; NaN if below intrinsic or no root."""
    intrinsic = max(0.0, np.exp(-Q_DIV * T_val) - m * np.exp(-R_RATE * T_val))
    if not np.isfinite(c_norm) or c_norm <= intrinsic or c_norm <= 0:
        return np.nan

    def obj(v):
        d1 = (-np.log(m) + (R_RATE - Q_DIV + 0.5 * v ** 2) * T_val) / (v * np.sqrt(T_val))
        d2 = d1 - v * np.sqrt(T_val)
        return np.exp(-Q_DIV * T_val) * norm.cdf(d1) - m * np.exp(-R_RATE * T_val) * norm.cdf(d2) - c_norm

    try:
        return brentq(obj, 1e-4, 3.0)
    except (ValueError, RuntimeError):
        return np.nan

# =============================================================================
# PAGE SETUP & STYLING
# =============================================================================
st.set_page_config(
    page_title="SPY Option Surface Calibration (PINN)",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    [data-testid="collapsedControl"] { display: none; }
    div[data-baseweb="tab-list"] {
        background-color: #0E1117; border: 2px solid #30363D;
        border-radius: 8px; padding: 6px; gap: 8px;
    }
    button[data-baseweb="tab"] {
        border-radius: 6px !important; background-color: #161B22 !important;
        color: #8B949E !important; font-weight: 700 !important;
        font-size: 0.95rem !important; padding: 10px 20px !important;
        border: 1px solid #30363D !important; transition: all 0.2s ease-in-out;
    }
    button[data-baseweb="tab"]:hover {
        color: #FFFFFF !important; background-color: #21262D !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #0d2b35 !important; color: #00E5FF !important;
        border: 1px solid #00E5FF !important;
        box-shadow: 0 0 10px rgba(0, 229, 255, 0.2);
    }
</style>
""",
    unsafe_allow_html=True,
)

# Let the mouse wheel scroll the page when hovering over Plotly canvases.
components.html(
    """
    <script>
    const parentDoc = window.parent.document;
    function enablePlotlyScroll() {
        const scrollTarget = parentDoc.querySelector('[data-testid="stAppViewContainer"]') || window.parent;
        const plots = parentDoc.querySelectorAll('.js-plotly-plot, .gl-container, canvas');
        plots.forEach(el => {
            if (el._wheelFixed) return;
            el._wheelFixed = true;
            el.addEventListener('wheel', function(e) {
                if (scrollTarget && scrollTarget.scrollBy) {
                    scrollTarget.scrollBy({ top: e.deltaY, behavior: 'auto' });
                } else if (scrollTarget) {
                    scrollTarget.scrollTop += e.deltaY;
                }
            }, { passive: true, capture: true });
        });
    }
    setInterval(enablePlotlyScroll, 300);
    </script>
    """,
    height=0,
    width=0,
)

PLOTLY_3D_CONFIG = {
    "scrollZoom": False, "displayModeBar": True, "displaylogo": False,
    "modeBarButtonsToRemove": [
        "orbitRotation", "zoom3d", "pan3d", "resetCameraDefault3d",
        "resetCameraLastSave3d", "hoverClosest3d",
    ],
}
PLOTLY_2D_CONFIG = {"scrollZoom": False, "displayModeBar": False}


# =============================================================================
# LOADERS
# =============================================================================
def _load_checkpoint(path: str) -> OptionPricingPINN:
    """Load a model from a checkpoint that is either {'model_state_dict': ...} or a raw state dict."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch without weights_only
        ckpt = torch.load(path, map_location="cpu")
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = OptionPricingPINN()
    model.load_state_dict(state)
    model.eval()
    return model


@st.cache_resource
def load_models():
    for p in (PINN_PATH, BASE_PATH):
        if not os.path.exists(p):
            st.error(f"Model checkpoint missing: `{p}`. Run `python src/train.py` first.")
            st.stop()
    return {"PINN": _load_checkpoint(PINN_PATH), "Baseline": _load_checkpoint(BASE_PATH)}


@st.cache_data
def load_market_data():
    if not os.path.exists(CSV_PATH):
        st.error(f"Cached market dataset missing: `{CSV_PATH}`. Run `python src/data_loader.py` first.")
        st.stop()
    df = pd.read_csv(CSV_PATH)
    df_train = df.sample(frac=SPLIT_FRAC, random_state=SPLIT_SEED)
    df_test = df.drop(df_train.index)
    return df, df_train, df_test


# =============================================================================
# AUTOGRAD DERIVATIVES
# =============================================================================
def derivatives(model, T_np: np.ndarray, m_np: np.ndarray):
    """Return c, dc/dT, dc/dm, d2c/dm2 as flat numpy arrays (autograd, exact w.r.t. the network)."""
    with torch.enable_grad():
        x = torch.tensor(
            np.column_stack([T_np.ravel(), m_np.ravel()]), dtype=torch.float32, requires_grad=True
        )
        c = model(x)
        g = torch.autograd.grad(c, x, grad_outputs=torch.ones_like(c), create_graph=True)[0]
        c_T, c_m = g[:, 0:1], g[:, 1:2]
        g2 = torch.autograd.grad(c_m, x, grad_outputs=torch.ones_like(c_m))[0]
        c_mm = g2[:, 1:2]
    f = lambda t: t.detach().numpy().ravel()
    return f(c), f(c_T), f(c_m), f(c_mm)


def constraint_fields(T, m, c, c_T, c_m, c_mm):
    """Residual fields; a violation is a residual below -TOL."""
    lower_bound = np.maximum(0.0, np.exp(-Q_DIV * T) - m * np.exp(-R_RATE * T))
    calendar = c_T + Q_DIV * c + (R_RATE - Q_DIV) * m * c_m
    return {
        "Butterfly: ∂²c/∂m² ≥ 0": c_mm,
        "Calendar: Dupire numerator ≥ 0": calendar,
        "Bull (upper): ∂c/∂m ≤ 0": -c_m,
        "Bull (lower): ∂c/∂m ≥ −e^{−rT}": c_m + np.exp(-R_RATE * T),
        "Price bound: c ≥ max(0, e^{−qT} − m e^{−rT})": c - lower_bound,
    }


@st.cache_data
def audit_grid(model_key: str, T_lo: float, T_hi: float, m_lo: float, m_hi: float, n: int = AUDIT_GRID):
    model = load_models()[model_key]
    T_mesh, m_mesh = np.meshgrid(np.linspace(T_lo, T_hi, n), np.linspace(m_lo, m_hi, n))
    T, m = T_mesh.ravel(), m_mesh.ravel()
    c, c_T, c_m, c_mm = derivatives(model, T, m)
    fields = constraint_fields(T, m, c, c_T, c_m, c_mm)
    rows = {}
    for name, res in fields.items():
        rows[name] = (float((res < -TOL).mean() * 100.0), float(res.min()))
    return rows


@st.cache_data
def dupire_surface(model_key: str, T_lo: float, T_hi: float, m_lo: float, m_hi: float, res: int):
    model = load_models()[model_key]
    T_mesh, m_mesh = np.meshgrid(np.linspace(max(DUPIRE_T_MIN, T_lo), T_hi, res), np.linspace(m_lo, m_hi, res))
    T, m = T_mesh.ravel(), m_mesh.ravel()
    c, c_T, c_m, c_mm = derivatives(model, T, m)

    numerator = 2.0 * (c_T + Q_DIV * c + (R_RATE - Q_DIV) * m * c_m)
    denom = (m ** 2) * c_mm
    with np.errstate(divide="ignore", invalid="ignore"):
        var_loc = numerator / denom
    valid = (var_loc > 0) & (denom > 1e-6) & (numerator >= 0)
    sigma = np.sqrt(np.where(valid, var_loc, np.nan))
    return T_mesh, m_mesh, sigma.reshape(res, res), float(valid.mean() * 100.0)


# =============================================================================
# DATA
# =============================================================================
models = load_models()
df_market, df_train, df_test = load_market_data()
T_LO, T_HI = float(df_market["T"].min()), float(df_market["T"].max())
M_LO, M_HI = float(df_market["moneyness"].min()), float(df_market["moneyness"].max())

# =============================================================================
# HEADER
# =============================================================================
st.title("SPY Option Surface Calibration with Arbitrage Penalties")
st.caption(
    "A PyTorch network fit to SPY option quotes, with static-arbitrage conditions penalized on a collocation grid "
    "using autograd. Arbitrage diagnostics and surfaces are recomputed from the loaded checkpoints; "
    "IV RMSE figures come from an offline evaluation run."
)

st.markdown(
    f"""
    <div style="border-top:1px solid #30363D;border-bottom:1px solid #30363D;padding:10px 4px;margin-top:10px;margin-bottom:30px;
                display:flex;justify-content:space-between;align-items:center;font-family:monospace;font-size:0.85rem;white-space:nowrap;gap:16px;">
        <div><span style="color:#8B949E;">ASSET:</span> <span style="color:#F0F6FC;font-weight:600;">SPY (OTM)</span></div>
        <div><span style="color:#8B949E;">SPLIT:</span> <span style="color:#F0F6FC;font-weight:600;">{len(df_train):,} TR / {len(df_test):,} TE</span></div>
        <div><span style="color:#8B949E;">RATES:</span> <span style="color:#F0F6FC;font-weight:600;">r={R_RATE*100:.2f}%, q={Q_DIV*100:.2f}%</span></div>
        <div><span style="color:#8B949E;">PENALTIES:</span> <span style="color:#00E5FF;font-weight:600;">
            λ_fly={LAMBDAS['fly']:g}, λ_cal={LAMBDAS['cal']:g}, λ_bull={LAMBDAS['bull']:g}, λ_bounds={LAMBDAS['bounds']:g}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    f"**Data.** SPY option chain, {SNAPSHOT_LABEL}. Spot \\${SPOT_REF:,.2f}, r = {R_RATE*100:.1f}%, q = {Q_DIV*100:.1f}%.\n\n"
    "**American exercise.** SPY options are American-style, but put-call parity and Dupire's formula assume European "
    "exercise. The early-exercise premium biases the parity-converted quotes on the m < 1 side. A production calibration "
    "would correct for this with a binomial or PDE pricer first; this project does not.\n\n"
    "**Test split.** The test set is a random 20% of quotes inside the quoted strikes, so it measures interpolation. "
    "Behavior outside the quoted range is examined in the extended-domain audit."
)

tab_ablation, tab_dupire, tab_3d, tab_notes = st.tabs(
    ["Arbitrage Audit", "Local Volatility", "Price Surface", "Methodology"]
)

def audit_table(m_lo: float, m_hi: float) -> pd.DataFrame:
    a_p = audit_grid("PINN", T_LO, T_HI, m_lo, m_hi)
    a_b = audit_grid("Baseline", T_LO, T_HI, m_lo, m_hi)
    return pd.DataFrame(
        {
            "Constraint": list(a_p.keys()),
            "Baseline violations (%)": [a_b[k][0] for k in a_p],
            "PINN violations (%)": [a_p[k][0] for k in a_p],
            "Baseline min residual": [a_b[k][1] for k in a_p],
            "PINN min residual": [a_p[k][1] for k in a_p],
        }
    )


def style_audit(df: pd.DataFrame):
    return df.style.format(
        {
            "Baseline violations (%)": "{:.2f}", "PINN violations (%)": "{:.2f}",
            "Baseline min residual": "{:.3e}", "PINN min residual": "{:.3e}",
        }
    )


# =============================================================================
# TAB 1: ARBITRAGE AUDIT
# =============================================================================
with tab_ablation:
    st.subheader("Cross-Sectional Arbitrage Audit")

    # ---- Global grid audit (dynamic) ----
    st.markdown(f"##### Global Audit: {AUDIT_GRID}×{AUDIT_GRID} Grid over the Observed Domain")
    st.dataframe(style_audit(audit_table(M_LO, M_HI)), use_container_width=True, hide_index=True)
    st.caption(
        f"A grid node counts as a violation if its residual is below -{TOL:g}. "
        "The baseline result depends on its random initialization; the shipped checkpoint is one draw."
    )
    with st.expander("Extended-domain audit: m from 0.6 to 1.5 (outside the quoted strikes)"):
        st.dataframe(style_audit(audit_table(EXT_M_LO, EXT_M_HI)), use_container_width=True, hide_index=True)
        st.caption("Pure extrapolation. Nothing in the data constrains the surface here.")

    if not HAVE_IV:
        st.info("IV RMSE results not found. Run `python scripts/eval_iv_rmse.py` to create results/results.json.")
    else:
        f1, f2, f3, f4 = st.columns(4)
        _gap = IV_RMSE_TEST["Baseline"] - IV_RMSE_TEST["PINN"]
        f1.metric(f"Baseline Test IV RMSE ({TEST_LABEL})", f"{IV_RMSE_TEST['Baseline']:.2f} vol pts",
                  delta=f"{'+' if _gap >= 0 else '-'}{abs(_gap):.2f} pts vs PINN", delta_color="inverse")
        f2.metric(f"PINN Test IV RMSE ({TEST_LABEL})", f"{IV_RMSE_TEST['PINN']:.2f} vol pts")
        f3.metric(f"Baseline Train IV RMSE ({TRAIN_LABEL})", f"{IV_RMSE_TRAIN['Baseline']:.2f} vol pts")
        f4.metric(f"PINN Train IV RMSE ({TRAIN_LABEL})", f"{IV_RMSE_TRAIN['PINN']:.2f} vol pts")

        if _seed_sum:
            def _ms(d, k, fmt="{:.2f}"):
                v = d.get(k)
                return "n/a" if v is None else f"{fmt.format(v['mean'])} ± {fmt.format(v['std'])}"

            def _pretty(v):
                return (v.replace("baseline", "Baseline MLP").replace("pinn", "PINN")
                         .replace("_wide", " + wide collocation").replace("_vega", " + vega-weighted loss"))

            seed_rows = [
                {
                    "Variant": _pretty(v), "Seeds": d["n_seeds"], "Test IV RMSE (vol pts)": _ms(d, "test_iv_rmse"),
                    "Quotes scored (%)": _ms(d, "test_coverage", "{:.0f}"),
                    "Butterfly (%)": _ms(d, "viol_butterfly"), "Calendar (%)": _ms(d, "viol_calendar"),
                    "Bull upper (%)": _ms(d, "viol_bull_upper"), "Bull lower (%)": _ms(d, "viol_bull_lower"),
                    "Price bound (%)": _ms(d, "viol_price_bound"),
                    "Price bound, extended (%)": _ms(d, "ext_viol_price_bound"),
                }
                for v, d in _seed_sum.items()
            ]
            st.markdown("##### Multi-seed summary (mean ± std over training seeds)")
            st.dataframe(pd.DataFrame(seed_rows), use_container_width=True, hide_index=True)
            st.caption(
                "Seeds vary initialization and collocation sampling; the train/test split is fixed. Violation rates are the share "
                f"of a {AUDIT_GRID}×{AUDIT_GRID} grid over the quoted domain (extended: m from {EXT_M_LO} to {EXT_M_HI}). "
                "IV RMSE is scored on quotes where the model and the market both have an implied vol, so the scored share differs by model."
            )

        quad = RESULTS.get("quadratic")
        meta = RESULTS.get("meta", {})
        if quad and _shipped:
            def _row(name, d):
                return {
                    "Model": name, "Test IV RMSE": d.get("test"), "ATM (|m-1| ≤ 5%)": d.get("test_atm"),
                    "Wings": d.get("test_wings"), "Test points": d.get("n_test"),
                }
            bench = pd.DataFrame(
                [_row("Per-expiry quadratic", quad), _row("Baseline MLP", _shipped["Baseline"]), _row("PINN", _shipped["PINN"])]
            )
            st.markdown("##### Held-out IV RMSE by model (vol pts, shipped checkpoints)")
            st.dataframe(bench.style.format({"Test IV RMSE": "{:.2f}", "ATM (|m-1| ≤ 5%)": "{:.2f}", "Wings": "{:.2f}"}),
                         use_container_width=True, hide_index=True)
            cap = (
                f"Same held-out quotes and the same Black-Scholes inversion for every row. "
                f"{meta.get('n_test_common', '?')} of {meta.get('n_test_total', '?')} test quotes are scored; quotes where the "
                "market price or any model price is at or below intrinsic (no implied vol) are dropped for all rows. "
                "The quadratic is fit per expiry on the training split and has no cross-maturity structure."
            )
            boot = RESULTS.get("bootstrap", {})
            if boot.get("PINN_minus_Baseline"):
                lo, hi = boot["PINN_minus_Baseline"]
                cap += f" 95% bootstrap interval for PINN minus baseline RMSE: [{lo:.2f}, {hi:.2f}] vol pts (resampling test quotes, one training seed)."
            st.caption(cap)
            if quad.get("butterfly_viol_pct") is not None:
                st.caption(
                    f"The quadratic fit is not arbitrage-free by construction. Inside each expiry's quoted strikes, "
                    f"{quad['butterfly_viol_pct']:.2f}% of density nodes are negative and {quad['calendar_viol_pct']:.2f}% of "
                    f"adjacent-expiry nodes violate calendar monotonicity ({quad.get('n_expiries', '?')} expiries)."
                )
            bm = {k: v.get("by_maturity") for k, v in _shipped.items()}
            if quad.get("by_maturity"):
                bm["Per-expiry quadratic"] = quad["by_maturity"]
            bm = {k: v for k, v in bm.items() if v}
            if bm:
                with st.expander("Held-out IV RMSE by maturity bucket (vol pts)"):
                    st.dataframe(pd.DataFrame(bm).T.style.format("{:.2f}"), use_container_width=True)

    st.markdown("---")

    # ---- Slice audit ----
    col_slider, col_toggle = st.columns([2, 1])
    with col_slider:
        selected_T = st.slider(
            "Maturity Horizon Slice (T in Years)", T_LO, T_HI, float(np.clip(0.45, T_LO, T_HI)), step=0.01,
            help="Evaluate pricing curves and convexity at a specific expiration.", key="slider_t",
        )
    with col_toggle:
        st.markdown("<br>", unsafe_allow_html=True)
        extended_domain = st.toggle(
            "Extend Moneyness Domain (Show Deep Wings)", key="extended_domain",
            help="Evaluates m ∈ [0.6, 1.5], well beyond the quoted strikes. This is pure extrapolation.",
        )

    if extended_domain:
        m_slice = np.linspace(EXT_M_LO, EXT_M_HI, 250)
        st.caption("Extended domain: nodes outside the quoted strike range are extrapolation, not fit.")
    else:
        m_slice = np.linspace(M_LO, M_HI, 250)
    T_slice = np.full_like(m_slice, selected_T)
    out = {}
    for key in ("PINN", "Baseline"):
        c, c_T, c_m, c_mm = derivatives(models[key], T_slice, m_slice)
        out[key] = {"c": c, "c_mm": c_mm, "fields": constraint_fields(T_slice, m_slice, c, c_T, c_m, c_mm)}

    intrinsic = np.maximum(0.0, np.exp(-Q_DIV * selected_T) - m_slice * np.exp(-R_RATE * selected_T))

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Evaluated Moneyness Nodes", len(m_slice))
    s2.metric("PINN Butterfly Violations", int((out["PINN"]["c_mm"] < -TOL).sum()))
    s3.metric("Baseline Butterfly Violations", int((out["Baseline"]["c_mm"] < -TOL).sum()))
    s4.metric(
        "Sub-Intrinsic Nodes (PINN / Base)",
        f"{int((out['PINN']['c'] < intrinsic - TOL).sum())} / {int((out['Baseline']['c'] < intrinsic - TOL).sum())}",
    )

    fig_ab = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Normalized Price: c(m)", "Convexity: ∂²c/∂m²", "Implied Volatility Smile"),
        horizontal_spacing=0.08,
    )
    win = df_market[(df_market["T"] - selected_T).abs() <= 0.03]

    # Implied vols (NaN where a model price is at/below intrinsic: left as gaps, not patched)
    iv_pinn = [fast_iv(c_, m_, selected_T) for c_, m_ in zip(out["PINN"]["c"], m_slice)]
    iv_base = [fast_iv(c_, m_, selected_T) for c_, m_ in zip(out["Baseline"]["c"], m_slice)]
    iv_mkt = [fast_iv(c_, m_, selected_T) for c_, m_ in zip(win["normalized_price"], win["moneyness"])]
    fig_ab.add_trace(
        go.Scatter(x=win["moneyness"], y=win["normalized_price"], mode="markers", name="Market quotes (|ΔT| ≤ 0.03)",
                   marker=dict(size=5, color="#8B949E", opacity=0.7)), row=1, col=1)
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=intrinsic, mode="lines", name="Lower bound",
                   line=dict(color="#B0BEC5", width=1, dash="dot")), row=1, col=1)
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=out["PINN"]["c"], mode="lines", name="PINN",
                   line=dict(color=COLOR_PINN, width=3)), row=1, col=1)
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=out["Baseline"]["c"], mode="lines", name="Baseline",
                   line=dict(color=COLOR_BASE, width=2, dash="dash")), row=1, col=1)
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=out["PINN"]["c_mm"], mode="lines", name="PINN convexity",
                   line=dict(color=COLOR_PINN, width=2), showlegend=False), row=1, col=2)
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=out["Baseline"]["c_mm"], mode="lines", name="Baseline convexity",
                   line=dict(color=COLOR_BASE, width=2, dash="dash"), showlegend=False), row=1, col=2)
    fig_ab.add_hline(y=0.0, line_dash="dot", line_color="#B0BEC5", row=1, col=2,
                     annotation_text="∂²c/∂m² = 0", annotation_position="bottom right")

    fig_ab.add_trace(
        go.Scatter(x=win["moneyness"], y=iv_mkt, mode="markers", name="Market IV",
                   marker=dict(size=5, color="#8B949E", opacity=0.7), showlegend=False), row=1, col=3)
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=iv_pinn, mode="lines", name="PINN IV",
                   line=dict(color=COLOR_PINN, width=3), showlegend=False), row=1, col=3)
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=iv_base, mode="lines", name="Baseline IV",
                   line=dict(color=COLOR_BASE, width=2, dash="dash"), showlegend=False), row=1, col=3)

    for col in (1, 2, 3):
        fig_ab.update_xaxes(fixedrange=True, title_text="Moneyness (m = K / S₀)", row=1, col=col)
    fig_ab.update_yaxes(fixedrange=True, title_text="Normalized Price (c)", row=1, col=1)
    fig_ab.update_yaxes(fixedrange=True, title_text="∂²c/∂m² (∝ density)", row=1, col=2)
    fig_ab.update_yaxes(fixedrange=True, title_text="Implied Volatility", tickformat=".0%", row=1, col=3)
    fig_ab.update_layout(
        template="plotly_dark", dragmode=False, height=440, margin=dict(l=25, r=25, b=70, t=45),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=11)),
    )
    st.plotly_chart(fig_ab, use_container_width=True, config=PLOTLY_2D_CONFIG, key="plot_ablation")

    st.markdown("#### Observations")
    o1, o2 = st.columns(2)
    with o1:
        st.info(
            f"**Density at T = {selected_T:.2f} y (about {selected_T*365:.0f} days).** "
            "By Breeden-Litzenberger, ∂²c/∂m² is proportional to the risk-neutral density, so negative values mean "
            "negative probability mass. Butterfly violations at this slice: "
            f"PINN {int((out['PINN']['c_mm'] < -TOL).sum())}, baseline {int((out['Baseline']['c_mm'] < -TOL).sum())} "
            f"of {len(m_slice)} nodes."
        )
    with o2:
        ext_p = audit_grid("PINN", T_LO, T_HI, EXT_M_LO, EXT_M_HI)
        ext_b = audit_grid("Baseline", T_LO, T_HI, EXT_M_LO, EXT_M_HI)
        pb = next(k for k in ext_p if k.startswith("Price bound"))
        msg = (
            f"**Extrapolation (m from {EXT_M_LO} to {EXT_M_HI}).** Price-bound violations on "
            f"{ext_p[pb][0]:.1f}% of PINN grid nodes and {ext_b[pb][0]:.1f}% of baseline nodes. "
            "The penalties are soft and only act where the collocation grid samples."
        )
        (st.warning if (ext_p[pb][0] > 0 or ext_b[pb][0] > 0) else st.info)(msg)

# =============================================================================
# TAB 2: DUPIRE LOCAL VOLATILITY
# =============================================================================
with tab_dupire:
    st.subheader("Dupire Local Volatility Surface: σ_loc(T, m)")
    st.latex(
        r"\sigma_{\text{loc}}(T, m) = \sqrt{\frac{2\left[\frac{\partial c}{\partial T} + q c + (r - q)\, m \frac{\partial c}{\partial m}\right]}"
        r"{m^2 \frac{\partial^2 c}{\partial m^2}}}"
    )

    plot_c2, ctrl_c2 = st.columns([9, 2])
    with ctrl_c2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Surface Controls**")
        dup_model = st.radio("Model", ["PINN", "Baseline"], horizontal=True, key="dup_model")
        zoom_dup = st.slider("Camera Magnification", 1.0, 3.0, 2.2, step=0.1, key="zoom_dup")
        res_dup = st.slider("Mesh Resolution", 30, 100, 60, step=5, key="res_dup")

    T_mesh, m_mesh, sig_loc, valid_pct = dupire_surface(dup_model, T_LO, T_HI, M_LO, M_HI, res_dup)

    with ctrl_c2:
        n_valid = int(np.sum(~np.isnan(sig_loc)))
        n_over = int(np.sum(sig_loc > SIGMA_DISPLAY_MAX))  # NaN compares False
        over_pct = (n_over / n_valid * 100.0) if n_valid > 0 else 0.0
        st.metric("Valid Nodes", f"{valid_pct:.1f}%",
                  help="Share of grid nodes passing: var > 0, m²·∂²c/∂m² > 1e-6, numerator ≥ 0. Others are left blank.")
        st.metric(f"Valid Nodes > {SIGMA_DISPLAY_MAX:.0%} Vol", f"{over_pct:.1f}%",
                  help="Share of valid nodes above the plotted ceiling. Spikes typically reflect division by near-zero density.")

    fig_dup = go.Figure(
        go.Surface(
            x=m_mesh, y=T_mesh, z=sig_loc, colorscale="Plasma",
            cmin=0.0, cmax=SIGMA_DISPLAY_MAX,  # fixed color scale limits
            colorbar=dict(title="σ_loc", len=0.65),
            hovertemplate="m: %{x:.2f}<br>T: %{y:.2f} yrs<br>σ_loc: %{z:.2%}<extra></extra>",
        )
    )
    d = 2.2 / zoom_dup
    fig_dup.update_layout(
        template="plotly_dark", uirevision=f"zoom_{zoom_dup}",
        scene=dict(
            dragmode="turntable", xaxis_title="Moneyness (m = K / S₀)", yaxis_title="Maturity (T, years)",
            zaxis_title="Local Volatility (σ_loc)",
            zaxis=dict(range=[0, SIGMA_DISPLAY_MAX]),  # fixed Z-axis height
            aspectmode="manual", aspectratio=dict(x=1.1, y=1.1, z=0.55),
            camera=dict(eye=dict(x=-1.2 * d, y=-1.2 * d, z=0.7 * d), center=dict(x=0, y=0, z=-0.15)),
        ),
        height=600, margin=dict(l=10, r=10, b=50, t=10),
    )
    with plot_c2:
        st.plotly_chart(fig_dup, use_container_width=True, config=PLOTLY_3D_CONFIG, key="plot_dupire")

    st.markdown("#### Notes")
    st.write(
        f"* The plotted range is fixed at σ_loc between 0 and {SIGMA_DISPLAY_MAX:.1f} so the two models can be compared. "
        "Values above the ceiling are computed but not drawn; the second metric above reports how many.\n"
        f"* Maturities below T = {DUPIRE_T_MIN:.2f} are excluded: ∂c/∂T and quote density are unreliable at very short expiries.\n"
        "* Nothing is clipped or smoothed. Nodes with a negative numerator (calendar violation), a denominator "
        "at or below 1e-6, or non-positive variance are left blank.\n"
        "* σ_loc depends on second derivatives in strike, so it is noisy where quotes are sparse. Treat values "
        "near blank regions with caution."
    )

# =============================================================================
# TAB 3: 3D PRICING SURFACE
# =============================================================================
with tab_3d:
    st.subheader("Fitted Price Surface and Held-out Quotes")

    plot_c3, ctrl_c3 = st.columns([9, 2])
    with ctrl_c3:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Surface Controls**")
        price_model = st.radio("Model", ["PINN", "Baseline"], horizontal=True, key="price_model")
        zoom_price = st.slider("Camera Magnification", 1.0, 3.0, 2.2, step=0.1, key="zoom_price")
        res_price = st.slider("Mesh Resolution", 30, 100, 55, step=5, key="res_price")
        if HAVE_IV:
            st.metric(f"Train IV RMSE ({TRAIN_LABEL})", f"{IV_RMSE_TRAIN[price_model]:.2f} vol pts")
            st.metric(f"Test IV RMSE ({TEST_LABEL})", f"{IV_RMSE_TEST[price_model]:.2f} vol pts")

    Tm, mm = np.meshgrid(np.linspace(T_LO, T_HI, res_price), np.linspace(M_LO, M_HI, res_price))
    with torch.no_grad():
        c_grid = models[price_model](
            torch.tensor(np.column_stack([Tm.ravel(), mm.ravel()]), dtype=torch.float32)
        ).numpy().reshape(res_price, res_price)

    fig_p = go.Figure()
    fig_p.add_trace(
        go.Surface(
            x=mm, y=Tm, z=c_grid, colorscale="Viridis", opacity=0.85,
            colorbar=dict(title="c = C/S₀", len=0.65),
            hovertemplate="m: %{x:.2f}<br>T: %{y:.2f} yrs<br>c: %{z:.4f}<extra></extra>",
        )
    )
    fig_p.add_trace(
        go.Scatter3d(
            x=df_train["moneyness"], y=df_train["T"], z=df_train["normalized_price"], mode="markers",
            marker=dict(size=2.5, color="#8B949E", opacity=0.45),
            name=f"Training quotes ({len(df_train):,})",
            hovertemplate="Train<br>m: %{x:.2f}<br>T: %{y:.2f}<br>c: %{z:.4f}<extra></extra>",
        )
    )
    fig_p.add_trace(
        go.Scatter3d(
            x=df_test["moneyness"], y=df_test["T"], z=df_test["normalized_price"], mode="markers",
            marker=dict(size=4.0, color=COLOR_PINN, opacity=0.95),
            name=f"Held-out test quotes ({len(df_test):,})",
            hovertemplate="Test (unseen)<br>m: %{x:.2f}<br>T: %{y:.2f}<br>c: %{z:.4f}<extra></extra>",
        )
    )
    d = 2.2 / zoom_price
    fig_p.update_layout(
        template="plotly_dark", uirevision=f"zoom_{zoom_price}",
        scene=dict(
            dragmode="turntable", xaxis_title="Moneyness (m = K / S₀)", yaxis_title="Maturity (T, years)",
            zaxis_title="Normalized Price (c)", aspectmode="manual", aspectratio=dict(x=1.1, y=1.1, z=0.55),
            camera=dict(eye=dict(x=-1.2 * d, y=-1.2 * d, z=0.7 * d), center=dict(x=0, y=0, z=-0.15)),
        ),
        height=620, margin=dict(l=10, r=10, b=90, t=10),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    with plot_c3:
        st.plotly_chart(fig_p, use_container_width=True, config=PLOTLY_3D_CONFIG, key="plot_oos")

    st.markdown("#### Notes")
    st.write(
        f"* {SPLIT_FRAC:.0%} of quotes are used for training (grey) and {1-SPLIT_FRAC:.0%} are held out (cyan). "
        f"The split is random with seed {SPLIT_SEED}.\n"
        "* Test points sit between training quotes, so this measures interpolation, not extrapolation to unquoted "
        "strikes and maturities.\n"
        "* The two fitted surfaces look almost identical in price space. The difference is in the derivatives; "
        "see the convexity panel and the local volatility surface."
    )

# =============================================================================
# TAB 4: METHODOLOGY
# =============================================================================
with tab_notes:
    st.subheader("Methodology & Model Notes")

    st.markdown("### 1. Notation")
    st.markdown(
        r"""
| Variable | Notation | Description |
| :--- | :--- | :--- |
| **Spot** | $S_0$ | Underlying (SPY) spot price. |
| **Strike** | $K$ | Option strike. |
| **Moneyness** | $m = K/S_0$ | $m<1$: ITM call / OTM put; $m>1$: OTM call. |
| **Maturity** | $T$ | Time to expiry in years. |
| **Normalized price** | $c = C/S_0$ | Call price scaled by spot. |
| **Butterfly** | $\partial^2 c/\partial m^2$ | Proportional to the risk-neutral density. |
| **Calendar term** | $\partial_T c + qc + (r-q)m\,\partial_m c$ | Dupire numerator; must be non-negative. |
| **Local vol** | $\sigma_{\text{loc}}(T,m)$ | Dupire diffusion coefficient. |
"""
    )

    st.markdown("---")
    st.markdown("### 2. Model & Loss")
    c1, c2 = st.columns(2)
    with c1:
        st.write(
            "A 4-hidden-layer, 64-unit MLP with Softplus activations (smooth, so second derivatives are well-defined). "
            "Inputs $(T, m)$ are standardized inside the forward pass. The output is the normalized call price $c$. "
            "An earlier architecture with a hard intrinsic-value floor was abandoned: dividing by near-zero vega in the deep OTM "
            "wings caused gradient collapse."
        )
        st.write(
            "Training minimizes data MSE plus soft penalties, evaluated by autograd on a collocation grid:"
        )
        st.latex(
            r"\mathcal{L} = \mathcal{L}_{\text{MSE}} + \lambda_{\text{fly}}\,\mathcal{L}_{\text{fly}} + \lambda_{\text{cal}}\,\mathcal{L}_{\text{cal}} "
            r"+ \lambda_{\text{bull}}\,\mathcal{L}_{\text{bull}} + \lambda_{\text{bounds}}\,\mathcal{L}_{\text{bounds}}"
        )
    with c2:
        st.latex(r"\text{Butterfly: } \frac{\partial^2 c}{\partial m^2} \ge 0")
        st.latex(r"\text{Calendar: } \frac{\partial c}{\partial T} + qc + (r-q)\,m\frac{\partial c}{\partial m} \ge 0")
        st.latex(r"\text{Bull: } -e^{-rT} \le \frac{\partial c}{\partial m} \le 0")
        st.latex(r"\text{Bounds: } \mathcal{L}_{\text{bounds}} = \text{ReLU}(\text{intrinsic} - c)^2 + \text{ReLU}(-c)^2")

    st.markdown("---")
    st.markdown("### 3. Data")
    st.write(
        "Strictly OTM SPY options: calls for $m \\ge 1$ and put-call-parity-converted puts for $m < 1$. "
        "Quotes require valid bid/ask and a relative spread of at most 25%. Mid prices are normalized by spot."
    )

    st.markdown("---")
    st.markdown("### 4. Findings and Limitations")
    findings = []
    if "pinn" in _seed_sum and "baseline" in _seed_sum:
        _p, _b = _seed_sum["pinn"], _seed_sum["baseline"]
        findings.append(
            f"Over {_p['n_seeds']} training seeds (fixed split), butterfly violations cover "
            f"{_b['viol_butterfly']['mean']:.1f}% ± {_b['viol_butterfly']['std']:.1f}% of the quoted-domain grid for the baseline MLP "
            f"and {_p['viol_butterfly']['mean']:.1f}% ± {_p['viol_butterfly']['std']:.1f}% for the penalized network; "
            f"calendar violations {_b['viol_calendar']['mean']:.1f}% ± {_b['viol_calendar']['std']:.1f}% versus "
            f"{_p['viol_calendar']['mean']:.1f}% ± {_p['viol_calendar']['std']:.1f}%."
        )
    else:
        findings.append("Multi-seed results are not loaded. Run `python scripts/run_seeds.py` to generate them.")
    findings.append("The live audit in the first tab recomputes the violation rates from the shipped checkpoints.")
    _q = RESULTS.get("quadratic")
    if _q and _shipped:
        findings.append(
            f"On shared held-out quotes, a per-expiry quadratic fit has lower IV RMSE ({_q['test']:.2f} vol pts) than the PINN "
            f"({_shipped['PINN']['test']:.2f}) and the baseline MLP ({_shipped['Baseline']['test']:.2f}). The quadratic cannot "
            "price a new maturity, has no cross-maturity structure, and does not yield a local volatility surface. "
            "The networks trade fit accuracy for a single continuous surface."
        )
    findings += [
        "The constraints are soft penalties, not guarantees, and are enforced only where the collocation grid samples. "
        "Outside the quoted strikes both models still produce price-bound violations; the extended-domain audit reports the rates.",
        "Local volatility is numerically fragile. Invalid nodes are masked, not clipped.",
        "The data is a single-day snapshot with constant r and q, and the American-exercise bias is not corrected.",
        "IV RMSE comes from `scripts/eval_iv_rmse.py` (one training seed). The app recomputes only the arbitrage "
        "diagnostics and the surfaces.",
    ]
    st.write("\n".join(f"* {f}" for f in findings))