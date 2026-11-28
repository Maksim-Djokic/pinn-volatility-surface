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
from src.train import LAMBDAS, Q_DIV, R_RATE, SPLIT_FRAC, SPLIT_SEED, bs_call_norm  # noqa: E402

PINN_PATH = "models/pinn_spy_surface.pth"
BASE_PATH = "models/baseline_spy_surface.pth"
CSV_PATH = "data/options_cache/spy_cleaned.csv"
RESULTS_PATH = "results/results.json"
SEED_AUDIT_PATH = "results/seed_audit.json"

AUDIT_GRID = 100
TOL = 1e-6
DUPIRE_T_MIN = 0.10
SIGMA_DISPLAY_MAX = 1.0

COLOR_PINN = "#00E5FF"
COLOR_BASE = "#FF5252"

st.set_page_config(
    page_title="PINN Volatility Surface",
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
    "scrollZoom": False,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "orbitRotation",
        "zoom3d",
        "pan3d",
        "resetCameraDefault3d",
        "resetCameraLastSave3d",
        "hoverClosest3d",
    ],
}
PLOTLY_2D_CONFIG = {"scrollZoom": False, "displayModeBar": False}


def _load_checkpoint(path: str) -> OptionPricingPINN:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = OptionPricingPINN()
    model.load_state_dict(state)
    model.eval()
    return model


@st.cache_resource
def load_models():
    for p in (PINN_PATH, BASE_PATH):
        if not os.path.exists(p):
            st.error(f"Model checkpoint missing: `{p}`. Run `python -m src.train` from the repo root first.")
            st.stop()
    return {"PINN": _load_checkpoint(PINN_PATH), "Baseline": _load_checkpoint(BASE_PATH)}


@st.cache_data
def load_market_data():
    if not os.path.exists(CSV_PATH):
        st.error(f"Cached market dataset missing: `{CSV_PATH}`. Run `python -m src.data_loader` from the repo root first.")
        st.stop()
    df = pd.read_csv(CSV_PATH)
    df_train = df.sample(frac=SPLIT_FRAC, random_state=SPLIT_SEED)
    df_test = df.drop(df_train.index)
    return df, df_train, df_test


@st.cache_data
def load_results():
    if not os.path.exists(RESULTS_PATH):
        st.error(f"`{RESULTS_PATH}` missing. Run `python -m scripts.eval_iv_rmse` first.")
        st.stop()
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_seed_audit():
    if not os.path.exists(SEED_AUDIT_PATH):
        return None
    with open(SEED_AUDIT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def fast_iv(c_norm: float, m: float, t_val: float) -> float:
    intrinsic = max(0.0, float(np.exp(-Q_DIV * t_val) - m * np.exp(-R_RATE * t_val)))
    if np.isnan(c_norm) or c_norm <= intrinsic + 1e-8 or t_val <= 0.0 or m <= 0.0:
        return np.nan
    try:
        return float(brentq(lambda v: bs_call_norm(v, m, t_val, R_RATE, Q_DIV) - c_norm, 1e-4, 3.0, maxiter=100))
    except Exception:
        return np.nan


def derivatives(model, t_np: np.ndarray, m_np: np.ndarray):
    with torch.enable_grad():
        x = torch.tensor(np.column_stack([t_np.ravel(), m_np.ravel()]), dtype=torch.float32, requires_grad=True)
        c = model(x)
        g = torch.autograd.grad(c, x, grad_outputs=torch.ones_like(c), create_graph=True)[0]
        c_t, c_m = g[:, 0:1], g[:, 1:2]
        g2 = torch.autograd.grad(c_m, x, grad_outputs=torch.ones_like(c_m))[0]
        c_mm = g2[:, 1:2]
    f = lambda t: t.detach().numpy().ravel()
    return f(c), f(c_t), f(c_m), f(c_mm)


def constraint_fields(t_arr, m_arr, c, c_t, c_m, c_mm):
    lower_bound = np.maximum(0.0, np.exp(-Q_DIV * t_arr) - m_arr * np.exp(-R_RATE * t_arr))
    calendar = c_t + Q_DIV * c + (R_RATE - Q_DIV) * m_arr * c_m
    return {
        "Butterfly: ∂²c/∂m² ≥ 0": c_mm,
        "Calendar: Dupire numerator ≥ 0": calendar,
        "Bull (upper): ∂c/∂m ≤ 0": -c_m,
        "Bull (lower): ∂c/∂m ≥ −e^{−rT}": c_m + np.exp(-R_RATE * t_arr),
        "Price bound: c ≥ max(0, e^{−qT} − m e^{−rT})": c - lower_bound,
    }


@st.cache_data
def audit_grid(model_key: str, t_lo: float, t_hi: float, m_lo: float, m_hi: float, n: int = AUDIT_GRID):
    model = load_models()[model_key]
    t_mesh, m_mesh = np.meshgrid(np.linspace(t_lo, t_hi, n), np.linspace(m_lo, m_hi, n))
    t_flat, m_flat = t_mesh.ravel(), m_mesh.ravel()
    c, c_t, c_m, c_mm = derivatives(model, t_flat, m_flat)
    fields = constraint_fields(t_flat, m_flat, c, c_t, c_m, c_mm)
    return {name: (float((res < -TOL).mean() * 100.0), float(res.min())) for name, res in fields.items()}


@st.cache_data
def dupire_surface(model_key: str, t_lo: float, t_hi: float, m_lo: float, m_hi: float, res: int):
    model = load_models()[model_key]
    t_start = max(DUPIRE_T_MIN, t_lo)
    t_mesh, m_mesh = np.meshgrid(np.linspace(t_start, t_hi, res), np.linspace(m_lo, m_hi, res))
    t_flat, m_flat = t_mesh.ravel(), m_mesh.ravel()
    c, c_t, c_m, c_mm = derivatives(model, t_flat, m_flat)

    numerator = 2.0 * (c_t + Q_DIV * c + (R_RATE - Q_DIV) * m_flat * c_m)
    denom = (m_flat**2) * c_mm
    with np.errstate(divide="ignore", invalid="ignore"):
        var_loc = numerator / denom
    valid = (var_loc > 0) & (denom > 1e-6) & (numerator >= 0)
    sigma = np.sqrt(np.where(valid, var_loc, np.nan))
    valid_count = int(np.sum(valid))
    over_ceil_pct = float((sigma[valid] > SIGMA_DISPLAY_MAX).mean() * 100.0) if valid_count > 0 else 0.0
    return t_mesh, m_mesh, sigma.reshape(res, res), float(valid.mean() * 100.0), over_ceil_pct


models = load_models()
df_market, df_train, df_test = load_market_data()
results_data = load_results()
seed_audit = load_seed_audit()

t_lo, t_hi = float(df_market["T"].min()), float(df_market["T"].max())
m_lo, m_hi = float(df_market["moneyness"].min()), float(df_market["moneyness"].max())
spot_ref = float(df_market["spot"].iloc[0]) if "spot" in df_market.columns else 762.63
snap_time = str(df_market["snapshot_time"].iloc[0])[:10] if "snapshot_time" in df_market.columns else "2026-09"

st.title("SPY Option Surface Calibration with Arbitrage Penalties")
st.caption(
    "PyTorch MLP fit to SPY option quotes with static-arbitrage differential inequalities penalized on a collocation "
    "grid via autograd. Grid diagnostics and surfaces are computed from loaded checkpoints; IV RMSE metrics are read from results/results.json."
)

st.markdown(
    f"""
    <div style="border-top:1px solid #30363D;border-bottom:1px solid #30363D;padding:10px 4px;margin-top:10px;margin-bottom:16px;
                display:flex;justify-content:space-between;align-items:center;font-family:monospace;font-size:0.85rem;white-space:nowrap;gap:16px;">
        <div><span style="color:#8B949E;">SPOT:</span> <span style="color:#F0F6FC;font-weight:600;">${spot_ref:.2f}</span></div>
        <div><span style="color:#8B949E;">SPLIT:</span> <span style="color:#F0F6FC;font-weight:600;">{len(df_train):,} TR / {len(df_test):,} TE</span></div>
        <div><span style="color:#8B949E;">RATES:</span> <span style="color:#F0F6FC;font-weight:600;">r={R_RATE*100:.2f}%, q={Q_DIV*100:.2f}%</span></div>
        <div><span style="color:#8B949E;">PENALTIES:</span> <span style="color:#00E5FF;font-weight:600;">
            λ_fly={LAMBDAS['fly']:g}, λ_cal={LAMBDAS['cal']:g}, λ_bull={LAMBDAS['bull']:g}, λ_bounds={LAMBDAS['bounds']:g}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    f"**Data & Methodological Context:** Snapshot date {snap_time}, SPY spot \\${spot_ref:.2f}, r={R_RATE*100:.1f}%, q={Q_DIV*100:.1f}%. "
    "SPY options are American-style, whereas put-call parity and Dupire's formula assume European exercise. "
    "The 80/20 test split is inside the quoted strikes (interpolation); out-of-range behavior is checked in the extended-domain audit."
)

tab_ablation, tab_dupire, tab_3d, tab_notes = st.tabs(
    ["Arbitrage Audit", "Local Volatility", "Price Surface", "Methodology"]
)

with tab_ablation:
    st.subheader("Cross-Sectional Arbitrage Audit")

    audit_pinn = audit_grid("PINN", t_lo, t_hi, m_lo, m_hi)
    audit_base = audit_grid("Baseline", t_lo, t_hi, m_lo, m_hi)

    audit_df = pd.DataFrame(
        {
            "Constraint": list(audit_pinn.keys()),
            "Baseline violations (%)": [audit_base[k][0] for k in audit_pinn],
            "PINN violations (%)": [audit_pinn[k][0] for k in audit_pinn],
            "Baseline min residual": [audit_base[k][1] for k in audit_pinn],
            "PINN min residual": [audit_pinn[k][1] for k in audit_pinn],
        }
    )
    st.dataframe(
        audit_df.style.format(
            {
                "Baseline violations (%)": "{:.2f}",
                "PINN violations (%)": "{:.2f}",
                "Baseline min residual": "{:.3e}",
                "PINN min residual": "{:.3e}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Extended-domain audit: m from 0.6 to 1.5 (outside quoted strikes)"):
        ext_pinn = audit_grid("PINN", t_lo, t_hi, 0.6, 1.5)
        ext_base = audit_grid("Baseline", t_lo, t_hi, 0.6, 1.5)
        ext_df = pd.DataFrame(
            {
                "Constraint": list(ext_pinn.keys()),
                "Baseline violations (%)": [ext_base[k][0] for k in ext_pinn],
                "PINN violations (%)": [ext_pinn[k][0] for k in ext_pinn],
            }
        )
        st.dataframe(ext_df.style.format({"Baseline violations (%)": "{:.2f}", "PINN violations (%)": "{:.2f}"}), use_container_width=True, hide_index=True)

    ckpt_metrics = results_data.get("shipped_checkpoint", {})
    test_iv = ckpt_metrics.get("test_iv_rmse_vol_pts", {})
    train_iv = ckpt_metrics.get("train_iv_rmse_vol_pts", {})

    b_test = float(test_iv["Baseline"])
    p_test = float(test_iv["PINN"])
    b_train = float(train_iv["Baseline"])
    p_train = float(train_iv["PINN"])
    delta_pts = p_test - b_test

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Baseline Test IV RMSE", f"{b_test:.2f} vol pts", help="Shipped checkpoint")
    f2.metric("PINN Test IV RMSE", f"{p_test:.2f} vol pts", delta=f"{delta_pts:+.2f} pts vs Base", delta_color="inverse", help="Shipped checkpoint")
    f3.metric("Baseline Train IV RMSE", f"{b_train:.2f} vol pts", help="Shipped checkpoint")
    f4.metric("PINN Train IV RMSE", f"{p_train:.2f} vol pts", help="Shipped checkpoint")

    if "atm_test_iv_rmse_vol_pts" in ckpt_metrics:
        st.markdown("##### Held-out IV RMSE by model (vol pts, shipped checkpoints)")
        bench_rows = []
        for m_name in ("Quadratic", "Baseline", "PINN"):
            bench_rows.append(
                {
                    "Model": m_name,
                    "Test IV RMSE": ckpt_metrics["test_iv_rmse_vol_pts"].get(m_name),
                    "ATM (|m-1| <= 5%)": ckpt_metrics["atm_test_iv_rmse_vol_pts"].get(m_name),
                    "Wings": ckpt_metrics["wings_test_iv_rmse_vol_pts"].get(m_name),
                    "Test points": results_data.get("n_test_common"),
                }
            )
        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

    if seed_audit is None:
        st.info(f"No multi-seed result yet. Run `python -m scripts.seed_audit` to create `{SEED_AUDIT_PATH}`.")
    else:
        n_seeds = len(seed_audit["seeds"])
        st.markdown(f"##### Mean held-out IV RMSE over {n_seeds} seeds (vol pts, {seed_audit['epochs']} epochs, new split per seed)")
        st.dataframe(
            pd.DataFrame(
                {
                    "Model": ["Baseline", "PINN"],
                    "Mean": [seed_audit["mean"][k]["iv_rmse"] for k in ("Base", "PINN")],
                    "Std": [seed_audit["std"][k]["iv_rmse"] for k in ("Base", "PINN")],
                }
            ).style.format({"Mean": "{:.2f}", "Std": "{:.2f}"}),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")

    col_slider, col_toggle = st.columns([3, 1])
    with col_slider:
        selected_t = st.slider(
            "Maturity Horizon Slice (T in Years)",
            t_lo,
            t_hi,
            float(np.clip(0.45, t_lo, t_hi)),
            step=0.01,
            key="slider_t",
        )
    with col_toggle:
        st.markdown("<br>", unsafe_allow_html=True)
        extended_domain = st.toggle("Extend Moneyness Domain (Show Deep Wings)", value=False)

    m_slice = np.linspace(0.6, 1.5, 250) if extended_domain else np.linspace(m_lo, m_hi, 250)
    t_slice = np.full_like(m_slice, selected_t)
    out = {}
    for key in ("PINN", "Baseline"):
        c, c_t, c_m, c_mm = derivatives(models[key], t_slice, m_slice)
        out[key] = {"c": c, "c_mm": c_mm}

    intrinsic = np.maximum(0.0, np.exp(-Q_DIV * selected_t) - m_slice * np.exp(-R_RATE * selected_t))

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Evaluated Moneyness Nodes", len(m_slice))
    s2.metric("PINN Butterfly Violations", int((out["PINN"]["c_mm"] < -TOL).sum()))
    s3.metric("Baseline Butterfly Violations", int((out["Baseline"]["c_mm"] < -TOL).sum()))
    s4.metric(
        "Sub-Intrinsic Nodes (PINN / Base)",
        f"{int((out['PINN']['c'] < intrinsic - TOL).sum())} / {int((out['Baseline']['c'] < intrinsic - TOL).sum())}",
    )

    win = df_market[(df_market["T"] - selected_t).abs() <= 0.03]
    iv_pinn = [fast_iv(float(c_val), float(m_val), float(selected_t)) for c_val, m_val in zip(out["PINN"]["c"], m_slice)]
    iv_base = [fast_iv(float(c_val), float(m_val), float(selected_t)) for c_val, m_val in zip(out["Baseline"]["c"], m_slice)]
    iv_mkt = [fast_iv(float(c_val), float(m_val), float(t_val)) for c_val, m_val, t_val in zip(win["normalized_price"], win["moneyness"], win["T"])]

    fig_ab = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Normalized Call Price: c(m)", "Convexity: ∂²c/∂m²", "Implied Volatility Smile"),
        horizontal_spacing=0.08,
    )
    fig_ab.add_trace(
        go.Scatter(
            x=win["moneyness"],
            y=win["normalized_price"],
            mode="markers",
            name="Market quotes (|ΔT| ≤ 0.03)",
            marker=dict(size=5, color="#8B949E", opacity=0.7),
        ),
        row=1,
        col=1,
    )
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=intrinsic, mode="lines", name="Lower bound", line=dict(color="#B0BEC5", width=1, dash="dot")),
        row=1,
        col=1,
    )
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=out["PINN"]["c"], mode="lines", name="PINN", line=dict(color=COLOR_PINN, width=3)),
        row=1,
        col=1,
    )
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=out["Baseline"]["c"], mode="lines", name="Baseline", line=dict(color=COLOR_BASE, width=2, dash="dash")),
        row=1,
        col=1,
    )
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=out["PINN"]["c_mm"], mode="lines", line=dict(color=COLOR_PINN, width=2), showlegend=False),
        row=1,
        col=2,
    )
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=out["Baseline"]["c_mm"], mode="lines", line=dict(color=COLOR_BASE, width=2, dash="dash"), showlegend=False),
        row=1,
        col=2,
    )
    fig_ab.add_hline(y=0.0, line_dash="dot", line_color="#B0BEC5", row=1, col=2)

    fig_ab.add_trace(
        go.Scatter(x=win["moneyness"], y=iv_mkt, mode="markers", marker=dict(size=5, color="#8B949E", opacity=0.7), showlegend=False),
        row=1,
        col=3,
    )
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=iv_pinn, mode="lines", line=dict(color=COLOR_PINN, width=3), showlegend=False),
        row=1,
        col=3,
    )
    fig_ab.add_trace(
        go.Scatter(x=m_slice, y=iv_base, mode="lines", line=dict(color=COLOR_BASE, width=2, dash="dash"), showlegend=False),
        row=1,
        col=3,
    )

    for col in (1, 2, 3):
        fig_ab.update_xaxes(fixedrange=True, title_text="Moneyness (m = K / S₀)", row=1, col=col)
    fig_ab.update_yaxes(fixedrange=True, title_text="Normalized Price (c)", row=1, col=1)
    fig_ab.update_yaxes(fixedrange=True, title_text="∂²c/∂m² (∝ density)", row=1, col=2)
    fig_ab.update_yaxes(fixedrange=True, title_text="Implied Volatility", tickformat=".0%", row=1, col=3)
    fig_ab.update_layout(
        template="plotly_dark",
        dragmode=False,
        height=440,
        margin=dict(l=25, r=25, b=70, t=45),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=11)),
    )
    st.plotly_chart(fig_ab, use_container_width=True, config=PLOTLY_2D_CONFIG, key="plot_ablation")

    pinn_sub_cnt = int((out["PINN"]["c"] < intrinsic - TOL).sum())
    base_sub_cnt = int((out["Baseline"]["c"] < intrinsic - TOL).sum())
    st.caption(
        f"Slice T={selected_t:.2f}y sub-intrinsic nodes: PINN={pinn_sub_cnt}, Baseline={base_sub_cnt}. "
        "Gaps in the IV smile occur where predicted prices fall at or below intrinsic value."
    )

with tab_dupire:
    st.subheader("Dupire Local Volatility Surface: σ_loc(T, m)")
    st.latex(
        r"\sigma_{\text{loc}}(T, m) = \sqrt{\frac{2\left[\frac{\partial c}{\partial T} + q c + (r - q)\, m \frac{\partial c}{\partial m}\right]}"
        r"{m^2 \frac{\partial^2 c}{\partial m^2}}}"
    )

    plot_c2, ctrl_c2 = st.columns([9, 2])
    with ctrl_c2:
        st.markdown("<br>", unsafe_allow_html=True)
        dup_model = st.radio("Model", ["PINN", "Baseline"], horizontal=True, key="dup_model")
        zoom_dup = st.slider("Camera Magnification", 1.0, 3.0, 2.2, step=0.1, key="zoom_dup")
        res_dup = st.slider("Mesh Resolution", 30, 100, 60, step=5, key="res_dup")

    t_mesh, m_mesh, sig_loc, valid_pct, over_ceil_pct = dupire_surface(dup_model, t_lo, t_hi, m_lo, m_hi, res_dup)

    with ctrl_c2:
        st.metric("Valid Nodes", f"{valid_pct:.1f}%")
        st.metric(f"Valid Nodes > {SIGMA_DISPLAY_MAX:.0%}", f"{over_ceil_pct:.1f}%")

    fig_dup = go.Figure(
        go.Surface(
            x=m_mesh,
            y=t_mesh,
            z=sig_loc,
            colorscale="Plasma",
            cmin=0.0,
            cmax=SIGMA_DISPLAY_MAX,
            colorbar=dict(title="σ_loc", len=0.65),
            hovertemplate="m: %{x:.2f}<br>T: %{y:.2f} yrs<br>σ_loc: %{z:.2%}<extra></extra>",
        )
    )
    d = 2.2 / zoom_dup
    fig_dup.update_layout(
        template="plotly_dark",
        uirevision=f"zoom_{zoom_dup}",
        scene=dict(
            dragmode="turntable",
            xaxis_title="Moneyness (m = K / S₀)",
            yaxis_title="Maturity (T, years)",
            zaxis_title="Local Volatility (σ_loc)",
            zaxis=dict(range=[0.0, SIGMA_DISPLAY_MAX]),
            aspectmode="manual",
            aspectratio=dict(x=1.1, y=1.1, z=0.55),
            camera=dict(eye=dict(x=-1.2 * d, y=-1.2 * d, z=0.7 * d), center=dict(x=0, y=0, z=-0.15)),
        ),
        height=600,
        margin=dict(l=10, r=10, b=50, t=10),
    )
    with plot_c2:
        st.plotly_chart(fig_dup, use_container_width=True, config=PLOTLY_3D_CONFIG, key="plot_dupire")

    st.caption(f"Evaluated for T >= {DUPIRE_T_MIN:.2f} years. Invalid nodes (non-positive variance or near-zero density) are masked as NaN.")

with tab_3d:
    st.subheader("Pricing Surface Fit (Interpolation on Quoted Domain)")

    plot_c3, ctrl_c3 = st.columns([9, 2])
    with ctrl_c3:
        st.markdown("<br>", unsafe_allow_html=True)
        price_model = st.radio("Model", ["PINN", "Baseline"], horizontal=True, key="price_model")
        zoom_price = st.slider("Camera Magnification", 1.0, 3.0, 2.2, step=0.1, key="zoom_price")
        res_price = st.slider("Mesh Resolution", 30, 100, 55, step=5, key="res_price")
        st.metric("Train IV RMSE", f"{train_iv.get(price_model, 0.0):.2f} vol pts", help="Shipped checkpoint")
        st.metric("Test IV RMSE", f"{test_iv.get(price_model, 0.0):.2f} vol pts", help="Shipped checkpoint")

    tm, mm = np.meshgrid(np.linspace(t_lo, t_hi, res_price), np.linspace(m_lo, m_hi, res_price))
    with torch.no_grad():
        c_grid = models[price_model](
            torch.tensor(np.column_stack([tm.ravel(), mm.ravel()]), dtype=torch.float32)
        ).numpy().reshape(res_price, res_price)

    fig_p = go.Figure()
    fig_p.add_trace(
        go.Surface(
            x=mm,
            y=tm,
            z=c_grid,
            colorscale="Viridis",
            opacity=0.85,
            colorbar=dict(title="c = C/S₀", len=0.65),
        )
    )
    fig_p.add_trace(
        go.Scatter3d(
            x=df_train["moneyness"],
            y=df_train["T"],
            z=df_train["normalized_price"],
            mode="markers",
            marker=dict(size=2.5, color="#8B949E", opacity=0.45),
            name=f"Train ({len(df_train):,})",
        )
    )
    fig_p.add_trace(
        go.Scatter3d(
            x=df_test["moneyness"],
            y=df_test["T"],
            z=df_test["normalized_price"],
            mode="markers",
            marker=dict(size=4.0, color=COLOR_PINN, opacity=0.95),
            name=f"Test ({len(df_test):,})",
        )
    )
    d = 2.2 / zoom_price
    fig_p.update_layout(
        template="plotly_dark",
        uirevision=f"zoom_{zoom_price}",
        scene=dict(
            dragmode="turntable",
            xaxis_title="Moneyness (m = K / S₀)",
            yaxis_title="Maturity (T, years)",
            zaxis_title="Normalized Price (c)",
            aspectmode="manual",
            aspectratio=dict(x=1.1, y=1.1, z=0.55),
            camera=dict(eye=dict(x=-1.2 * d, y=-1.2 * d, z=0.7 * d), center=dict(x=0, y=0, z=-0.15)),
        ),
        height=620,
        margin=dict(l=10, r=10, b=90, t=10),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    with plot_c3:
        st.plotly_chart(fig_p, use_container_width=True, config=PLOTLY_3D_CONFIG, key="plot_oos")

with tab_notes:
    st.subheader("Methodology & Model Notes")
    st.latex(r"\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda_{\text{fly}}\,\mathcal{L}_{\text{fly}} + \lambda_{\text{cal}}\,\mathcal{L}_{\text{cal}} + \lambda_{\text{bull}}\,\mathcal{L}_{\text{bull}} + \lambda_{\text{bounds}}\,\mathcal{L}_{\text{bounds}}")
    st.latex(r"\mathcal{L}_{\text{bounds}} = \text{ReLU}(\text{intrinsic} - c)^2 + \text{ReLU}(-c)^2")
    st.write(
        "- **Architecture:** 4 hidden layers, 64 units per layer, Softplus activation, internal input standardization.\n"
        "- **Constraints:** Soft penalty terms via PyTorch autograd over resampled collocation points; not hard guarantees.\n"
        "- **Limitations:** American exercise on SPY vs. European assumptions in parity/Dupire; deep wing extrapolation remains imperfect."
    )
