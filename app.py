"""Streamlit app: results, arbitrage audit and Dupire local vol for the SPY surface models.

Run from the repo root:  streamlit run app.py
Numbers in the Results tab are read from results/*.json (written by the scripts); the slice
explorer, grid audit and surfaces are recomputed here from the shipped seed-42 checkpoints.
"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.bs_utils import implied_vol
from src.config import (CSV_PATH, GRID_N, LAMBDAS, MODEL_DIR, Q_DIV, R_RATE, RESULTS_DIR, SPLIT_FRAC,
                        SPLIT_SEED, TOL, WIDE_M_RANGE)
from src.smiles import fit_quadratics, smile_iv as quadratic_iv
from src.surface import (derivatives, grid, load_model, local_vol, market_iv, model_iv, residuals, split_quotes,
                         violation_rates)

DUPIRE_T_MIN = 0.10      # dc/dT and quote density are unreliable at the shortest expiries
SIGMA_COLOR_MAX = 0.6   # local-vol colour scale saturates here; the share above is reported

INK, PINN_C, BASE_C, MUTED, GRID_C = "#1B1F24", "#1F4E79", "#B5523B", "#6B7078", "#E6E3DC"
FONT = "IBM Plex Sans, -apple-system, Helvetica, Arial, sans-serif"
MODEL_COLORS = {"PINN": PINN_C, "Baseline": BASE_C}
CONSTRAINT_LABELS = {
    "butterfly": "Butterfly  ∂²c/∂m² ≥ 0",
    "calendar": "Calendar  ∂c/∂T + qc + (r−q)m ∂c/∂m ≥ 0",
    "bull_upper": "Bull spread  ∂c/∂m ≤ 0",
    "bull_lower": "Bull spread  ∂c/∂m ≥ −e^(−rT)",
    "price_bound": "Price bound  c ≥ max(0, e^(−qT) − m e^(−rT))",
    "price_upper": "Upper bound  c ≤ e^(−qT)",
}
VARIANT_LABELS = {
    "baseline": "Baseline MLP (data loss only)",
    "pinn": "Penalized network",
    "pinn_wide": "Penalized, wide collocation",
    "pinn_vega": "Penalized, vega-weighted loss",
}
PLOT_2D = {"displayModeBar": False, "scrollZoom": False}

st.set_page_config(page_title="SPY volatility surface · arbitrage penalties", layout="wide")
# Table numerals line up in columns (the only custom style in the app).
st.html("<style>table td, table th { font-variant-numeric: tabular-nums; }</style>")


# ----------------------------------------------------------------------------- loading
@st.cache_resource
def load_models():
    paths = {"PINN": MODEL_DIR / "pinn_spy_surface.pth", "Baseline": MODEL_DIR / "baseline_spy_surface.pth"}
    missing = [str(p.relative_to(MODEL_DIR.parent)) for p in paths.values() if not p.exists()]
    if missing:
        st.error(f"Missing checkpoint {', '.join(missing)}. Train them with `python -m src.train`.")
        st.stop()
    return {k: load_model(p) for k, p in paths.items()}


@st.cache_data
def load_quotes():
    if not CSV_PATH.exists():
        st.error("Missing data/options_cache/spy_cleaned.csv. Rebuild it with `python -m src.data_loader`.")
        st.stop()
    df = pd.read_csv(CSV_PATH)
    df_train, df_test = split_quotes(df)
    return df, df_train, df_test


@st.cache_data
def load_results(name: str):
    path = RESULTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def audit(model_key: str, m_lo: float, m_hi: float):
    return violation_rates(load_models()[model_key], T_LO, T_HI, m_lo, m_hi)


@st.cache_data
def heldout_errors():
    """Implied-vol error (vol pts) of each model on the held-out quotes; NaN where undefined."""
    d_train, d_test = df_train.copy(), df_test.copy()
    d_train["market_iv"] = market_iv(d_train)
    iv_mkt = market_iv(d_test)
    ivs = {"Per-expiry quadratic": quadratic_iv(fit_quadratics(d_train), d_test),
           "Baseline MLP": model_iv(models["Baseline"], d_test), "Penalized network": model_iv(models["PINN"], d_test)}
    return {k: (v - iv_mkt) * 100.0 for k, v in ivs.items()}


@st.cache_data
def dupire_grid(model_key: str, n: int = 70):
    T_mesh, m_mesh = grid(max(DUPIRE_T_MIN, T_LO), T_HI, M_LO, M_HI, n)
    c, c_T, c_m, c_mm = derivatives(load_models()[model_key], T_mesh, m_mesh)
    return T_mesh, m_mesh, local_vol(m_mesh.ravel(), c, c_T, c_m, c_mm).reshape(n, n)


def style(fig, height):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=INK), margin=dict(l=10, r=10, t=36, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0, font=dict(size=12)),
        hoverlabel=dict(font_family=FONT), dragmode=False,
    )
    fig.update_xaxes(gridcolor=GRID_C, zeroline=False, linecolor="#C9C5BC", ticks="outside", tickcolor="#C9C5BC")
    fig.update_yaxes(gridcolor=GRID_C, zeroline=False, linecolor="#C9C5BC", ticks="outside", tickcolor="#C9C5BC")
    return fig


def prose(text, caption=False):
    """Body text at a readable line length (about 90 characters) inside the wide layout."""
    col, _ = st.columns([5, 2])
    (col.caption if caption else col.markdown)(text)


def mean_std(summary, variant, key, fmt="{:.2f}"):
    d = summary.get(variant, {}).get(key)
    return "–" if d is None else f"{fmt.format(d['mean'])} ± {fmt.format(d['std'])}"


models = load_models()
df_market, df_train, df_test = load_quotes()
T_LO, T_HI = float(df_market["T"].min()), float(df_market["T"].max())
M_LO, M_HI = float(df_market["moneyness"].min()), float(df_market["moneyness"].max())
SNAPSHOT = pd.Timestamp(df_market["snapshot_time"].iloc[0])
SPOT = float(df_market["spot"].iloc[0])
RESULTS = load_results("results.json")
SEEDS = load_results("seed_results.json")
HOLDOUT = load_results("holdout_expiries.json")

# ----------------------------------------------------------------------------- header
st.title("SPY volatility surface with static-arbitrage penalties")
prose(
    "A neural network fitted to one day of SPY option quotes, trained with penalties that push the price surface "
    "towards having no butterfly, calendar or bull-spread arbitrage. Its derivatives give a Dupire local volatility "
    "surface. Each result is compared against an unpenalized network and a per-expiry quadratic in implied variance."
)
st.caption(
    f"Snapshot {SNAPSHOT:%d %b %Y}, {SNAPSHOT:%H:%M} UTC · SPY ${SPOT:,.2f} · {len(df_market):,} out-of-the-money quotes, "
    f"{df_market['T'].round(6).nunique()} expiries · r = {R_RATE:.1%}, q = {Q_DIV:.1%} (flat) · "
    f"λ butterfly {LAMBDAS['fly']:g}, calendar {LAMBDAS['cal']:g}, bull {LAMBDAS['bull']:g}, bounds {LAMBDAS['bounds']:g}"
)

tab_results, tab_slice, tab_dupire, tab_errors, tab_method = st.tabs(
    ["Results", "Slice explorer", "Local volatility", "Held-out errors", "Method and limitations"]
)

# ----------------------------------------------------------------------------- results
with tab_results:
    if not (RESULTS and SEEDS):
        st.warning("No results yet. Run `python -m scripts.eval_iv_rmse` and `python -m scripts.run_seeds`.")
    else:
        summ = SEEDS["summary"]
        variants = [v for v in VARIANT_LABELS if v in summ]
        n_seeds = summ[variants[0]]["n_seeds"]

        st.subheader("Arbitrage")
        prose(
            "The penalties do what they are for: inside the quoted range, negative risk-neutral density almost "
            "disappears. Outside it, violations come back, because nothing samples there."
        )
        short = {"baseline": "Baseline MLP", "pinn": "Penalized", "pinn_wide": "Penalized, wide", "pinn_vega": "Penalized, vega"}
        ext = f", m {WIDE_M_RANGE[0]}–{WIDE_M_RANGE[1]}"
        rows = [("Butterfly", "viol_butterfly"), ("Calendar", "viol_calendar"), ("Bull spread, upper", "viol_bull_upper"),
                ("Bull spread, lower", "viol_bull_lower"), ("Price bound", "viol_price_bound"),
                ("Butterfly" + ext, "ext_viol_butterfly"), ("Price bound" + ext, "ext_viol_price_bound")]
        arb = pd.DataFrame({short[v]: {label: mean_std(summ, v, key, "{:.1f}") for label, key in rows} for v in variants})
        arb.index.name = "% of grid nodes"
        st.table(arb)
        quad = RESULTS["quadratic"]
        prose(caption=True, text=
            f"Percent of a {GRID_N}×{GRID_N} (T, m) grid where the condition fails (residual below −{TOL:g}), "
            f"mean ± std over {n_seeds} training seeds on the same split. The last two rows extend the strike range "
            f"beyond the quotes. For reference, the per-expiry quadratic has {quad['butterfly_viol_pct']:.0f}% butterfly "
            f"and {quad['calendar_viol_pct']:.0f}% calendar violations inside each expiry's quoted strikes, but it is "
            f"{quad['n_expiries']} separate curves, not a surface."
        )

        st.subheader("Fit to implied volatility")
        net_errors = [summ[v]["test_iv_rmse"]["mean"] for v in ("baseline", "pinn")]
        ratios = [e / quad["test"] for e in net_errors]
        if HOLDOUT:
            hq = HOLDOUT["summary"]["Quadratic + interpolation"]["mean"]
            ratios += [HOLDOUT["summary"][k]["mean"] / hq for k in ("Baseline MLP", "Penalized network")]
        prose(
            f"The networks do not win on accuracy. A quadratic per expiry is {min(ratios):.0f} to {max(ratios):.0f} "
            "times closer to the market, both between quotes and on whole expiries the models never saw."
        )
        fit_rows = {"Per-expiry quadratic in implied variance": {
            "Random 20% of quotes": f"{quad['test']:.2f}",
            "Six held-out expiries": f"{HOLDOUT['summary']['Quadratic + interpolation']['mean']:.2f}" if HOLDOUT else "–",
            "Quotes scored (random split)": f"{quad['n_test']} / {RESULTS['meta']['n_test_total']}",
        }}
        holdout_names = {"baseline": "Baseline MLP", "pinn": "Penalized network"}
        for v in variants:
            h = HOLDOUT["summary"].get(holdout_names.get(v)) if HOLDOUT else None
            fit_rows[VARIANT_LABELS[v]] = {
                "Random 20% of quotes": mean_std(summ, v, "test_iv_rmse"),
                "Six held-out expiries": "–" if h is None else f"{h['mean']:.2f} ± {h['std']:.2f}",
                "Quotes scored (random split)": mean_std(summ, v, "test_coverage", "{:.0f}") + "%",
            }
        st.table(pd.DataFrame(fit_rows).T)
        prose(caption=True, text=
            f"Root-mean-square implied-vol error in vol points (1 = 1% vol), mean ± std over training seeds. "
            "Networks are scored on the test quotes where their price has an implied vol; a price at or below "
            "intrinsic has none, which is why some quotes are not scored. The held-out-expiry quadratic "
            "interpolates total variance between neighbouring expiries at fixed forward moneyness."
        )

        st.subheader("What this means")
        prose(
            "- The case for the penalized network is not accuracy. It is a single smooth (T, m) surface with "
            "near-zero density violations where the data is, which makes the Dupire formula usable.\n"
            "- Its accuracy is capacity-limited: train and test errors are about equal, so the network underfits "
            "the smile rather than overfitting the quotes.\n"
            "- The penalties barely change the fit. The difference between the two networks is smaller than the "
            "seed-to-seed spread.\n"
            f"- The price lower bound is still broken on {summ['pinn']['viol_price_bound']['mean']:.0f}% of the quoted "
            "grid by the penalized network. In the shipped checkpoint every such node is at a maturity under "
            "0.21 years, where prices are small."
        )

# ----------------------------------------------------------------------------- slice explorer
with tab_slice:
    st.subheader("One maturity at a time")
    if RESULTS:
        sh = RESULTS["shipped"]
        prose(
            f"These are the shipped seed-42 checkpoints. On the {sh['PINN']['n_test']} test quotes every model "
            f"can price, their implied-vol error is {sh['PINN']['test']:.2f} (penalized) and "
            f"{sh['Baseline']['test']:.2f} (baseline) vol points, against {RESULTS['quadratic']['test']:.2f} "
            "for the quadratic. That is one seed; the Results tab has the spread over seeds."
        )
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c1:
        T_sel = st.slider("Maturity T (years)", T_LO, T_HI, float(np.clip(0.45, T_LO, T_HI)), step=0.01)
    with c2:
        wide = st.toggle(f"Wide strikes, m {WIDE_M_RANGE[0]}–{WIDE_M_RANGE[1]}",
                         help="Extend the strike range beyond the quotes. Out there the surface is pure extrapolation.")

    m_s = np.linspace(*(WIDE_M_RANGE if wide else (M_LO, M_HI)), 250)
    T_s = np.full_like(m_s, T_sel)
    curves = {}
    for k, mdl in models.items():
        c, c_T, c_m, c_mm = derivatives(mdl, T_s, m_s)
        curves[k] = {"c": c, "c_mm": c_mm, "iv": [implied_vol(ci, mi, T_sel) for ci, mi in zip(c, m_s)],
                     "res": residuals(T_s, m_s, c, c_T, c_m, c_mm)}
    lower = np.maximum(0.0, np.exp(-Q_DIV * T_sel) - m_s * np.exp(-R_RATE * T_sel))
    near = df_market[(df_market["T"] - T_sel).abs() <= 0.03]
    near_iv = [implied_vol(c, m, T) for c, m, T in zip(near["normalized_price"], near["moneyness"], near["T"])]

    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("Price c = C/S₀", "Convexity ∂²c/∂m² (density)", "Implied volatility"))
    quote_marker = dict(size=5, color=MUTED, opacity=0.55)
    fig.add_trace(go.Scatter(x=near["moneyness"], y=near["normalized_price"], mode="markers",
                             name="Quotes within ±0.03 y", marker=quote_marker), 1, 1)
    fig.add_trace(go.Scatter(x=m_s, y=lower, mode="lines", name="No-arbitrage lower bound",
                             line=dict(color=MUTED, width=1, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=near["moneyness"], y=near_iv, mode="markers", showlegend=False,
                             marker=quote_marker), 1, 3)
    for k, label, dash in (("PINN", "Penalized network", "solid"), ("Baseline", "Baseline MLP", "dash")):
        line = dict(color=MODEL_COLORS[k], width=2.2, dash=dash)
        fig.add_trace(go.Scatter(x=m_s, y=curves[k]["c"], mode="lines", name=label, line=line), 1, 1)
        fig.add_trace(go.Scatter(x=m_s, y=curves[k]["c_mm"], mode="lines", showlegend=False, line=line), 1, 2)
        fig.add_trace(go.Scatter(x=m_s, y=curves[k]["iv"], mode="lines", showlegend=False, line=line), 1, 3)
    fig.add_hline(y=0, line=dict(color=INK, width=0.8), row=1, col=2)
    fig.update_xaxes(title_text="m = K/S₀", fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_yaxes(tickformat=".0%", row=1, col=3)
    fig.update_annotations(font=dict(size=13, family=FONT))
    st.plotly_chart(style(fig, 420), width="stretch", config=PLOT_2D)

    n_fly = {k: int((v["res"]["butterfly"] < -TOL).sum()) for k, v in curves.items()}
    n_sub = {k: int((v["res"]["price_bound"] < -TOL).sum()) for k, v in curves.items()}
    prose(caption=True, text=
        f"At T = {T_sel:.2f} ({T_sel * 365:.0f} days), of {len(m_s)} strike nodes: negative density on "
        f"{n_fly['PINN']} (penalized) and {n_fly['Baseline']} (baseline); price below the lower bound on "
        f"{n_sub['PINN']} and {n_sub['Baseline']}. Gaps in the implied-vol curves are prices with no implied vol."
    )

    st.subheader("Whole-grid audit of these two checkpoints")
    for title, rng in (("Quoted strikes", (M_LO, M_HI)), (f"Extended strikes, m {WIDE_M_RANGE[0]}–{WIDE_M_RANGE[1]}", WIDE_M_RANGE)):
        a_p, a_b = audit("PINN", *rng), audit("Baseline", *rng)
        tbl = pd.DataFrame({"Baseline MLP": a_b, "Penalized network": a_p}).rename(index=CONSTRAINT_LABELS)
        st.markdown(f"**{title}**, % of a {GRID_N}×{GRID_N} grid")
        st.table(tbl.style.format("{:.2f}"))

# ----------------------------------------------------------------------------- local vol
with tab_dupire:
    st.subheader("Dupire local volatility")
    st.latex(r"\sigma_{\mathrm{loc}}^2(T, m) = \frac{2\left(\partial_T c + q\,c + (r - q)\, m\, \partial_m c\right)}"
             r"{m^2\, \partial_{mm} c}")
    fig_d = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                          subplot_titles=("Penalized network", "Baseline MLP"))
    stats = {}
    for col, key in ((1, "PINN"), (2, "Baseline")):
        T_mesh, m_mesh, sig = dupire_grid(key)
        ok = np.isfinite(sig)
        stats[key] = (ok.mean(), (sig[ok] > SIGMA_COLOR_MAX).mean() if ok.any() else 0.0)
        # grid() rows are m and columns are T; Heatmap wants z[T][m], hence sig.T
        fig_d.add_trace(go.Heatmap(
            x=m_mesh[:, 0], y=T_mesh[0], z=sig.T, zmin=0, zmax=SIGMA_COLOR_MAX, colorscale="Cividis",
            showscale=col == 1, colorbar=dict(title="σ_loc", tickformat=".0%", thickness=12, len=0.9),
            hovertemplate="m %{x:.3f}<br>T %{y:.2f} y<br>σ_loc %{z:.1%}<extra></extra>",
        ), 1, col)
    fig_d.update_xaxes(title_text="m = K/S₀", fixedrange=True, showgrid=False)
    fig_d.update_yaxes(fixedrange=True, showgrid=False)
    fig_d.update_yaxes(title_text="T (years)", row=1, col=1)
    fig_d.update_annotations(font=dict(size=13, family=FONT))
    st.plotly_chart(style(fig_d, 480), width="stretch", config=PLOT_2D)
    prose(caption=True, text=
        f"Blank cells are where local vol is undefined: the numerator is not positive (calendar arbitrage) or the "
        f"density is at or below 1e-6. They are masked, not clipped or smoothed. Defined on {stats['PINN'][0]:.0%} of "
        f"the grid for the penalized network and {stats['Baseline'][0]:.0%} for the baseline (T ≥ {DUPIRE_T_MIN}). "
        f"The colour scale saturates at {SIGMA_COLOR_MAX:.0%}, which {stats['PINN'][1]:.1%} and "
        f"{stats['Baseline'][1]:.1%} of defined cells exceed. Second derivatives are noisy where quotes are sparse."
    )

# ----------------------------------------------------------------------------- held-out errors
with tab_errors:
    st.subheader("Where each model misses")
    errs = heldout_errors()
    fig_e = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=list(errs))
    for col, (name, e) in enumerate(errs.items(), start=1):
        ok = np.isfinite(e)
        fig_e.add_trace(go.Scatter(
            x=df_test["moneyness"][ok], y=df_test["T"][ok], mode="markers", showlegend=False,
            marker=dict(size=6, color=e[ok], cmin=-5, cmax=5, line=dict(width=0),
                        colorscale=[[0, BASE_C], [0.5, "#EFEDE7"], [1, PINN_C]],
                        showscale=col == 1, colorbar=dict(title="model − market<br>(vol pts)", thickness=12, len=0.9)),
            hovertemplate="m %{x:.3f}<br>T %{y:.2f} y<br>error %{marker.color:.2f} vol pts<extra></extra>",
        ), 1, col)
        if (~ok).any():
            fig_e.add_trace(go.Scatter(
                x=df_test["moneyness"][~ok], y=df_test["T"][~ok], mode="markers", showlegend=col == 2,
                name="No implied vol (price at or below intrinsic)",
                marker=dict(symbol="x-thin", size=6, line=dict(width=1, color=MUTED)), hoverinfo="skip",
            ), 1, col)
    fig_e.update_xaxes(title_text="m = K/S₀", fixedrange=True)
    fig_e.update_yaxes(fixedrange=True, type="log", tickvals=[0.02, 0.05, 0.1, 0.25, 0.5, 1])
    fig_e.update_yaxes(title_text="T (years, log scale)", row=1, col=1)
    fig_e.update_annotations(font=dict(size=13, family=FONT))
    st.plotly_chart(style(fig_e, 460), width="stretch", config=PLOT_2D)
    prose(caption=True, text=
        f"The {len(df_test)} held-out quotes of the random split (seed {SPLIT_SEED}), coloured by implied-vol error of "
        "the shipped seed-42 networks and of the quadratic fit on the training quotes. Blue: model too high, red: too "
        "low; the scale is clipped at ±5 vol points. Crosses are quotes where the model price is at or below "
        "intrinsic, so it has no implied vol; they are left out of every error figure."
    )

# ----------------------------------------------------------------------------- method
with tab_method:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Model and training")
        st.markdown(
            "An MLP with 4 hidden layers of 64 units and Softplus activations, so second derivatives exist "
            "everywhere. Input (T, m), output the normalized call price c = C/S₀ with m = K/S₀.\n\n"
            "Loss: relative squared price error on the training quotes, plus squared hinge penalties on each "
            "no-arbitrage condition, evaluated by autograd at 2,000 random collocation points redrawn every epoch "
            "over the quoted (T, m) box. Full-batch Adam, learning rate 3e-3 with cosine decay, 4,000 epochs. "
            "The baseline is the same network and seed without the penalties."
        )
        st.latex(r"\mathcal{L} = \mathcal{L}_{\mathrm{data}} + \sum_{k} \lambda_k \, \frac{1}{N}\sum_{i=1}^{N} "
                 r"\mathrm{ReLU}\big(-g_k(T_i, m_i)\big)^2")
        st.markdown(
            "Each $g_k$ is one condition written as $g_k \\ge 0$ (butterfly, calendar, the two bull-spread bounds, "
            "the price bound) and $(T_i, m_i)$ are the $N = 2000$ collocation points."
        )
        st.subheader("Data")
        st.markdown(
            f"SPY option chain from Yahoo Finance via yfinance, captured {SNAPSHOT:%d %B %Y} at {SNAPSHOT:%H:%M} UTC, "
            "after the US close. Expiries from 8 to 477 days, strikes within ±20% of spot. Quotes need a bid, an ask "
            "above it, open interest of at least 10 and a spread of at most 25% of mid. Calls are used above spot; "
            "puts below spot are converted to calls with put-call parity. Prices are bid-ask mids divided by spot."
        )
    with right:
        st.subheader("Limitations")
        st.markdown(
            "- **American exercise.** SPY options are American; put-call parity and Dupire assume European "
            "exercise. The early-exercise premium biases the converted puts. Not corrected.\n"
            "- **Soft constraints.** Penalties reduce violations where collocation points land. They guarantee "
            "nothing, and outside the quoted strikes violations return.\n"
            "- **One snapshot.** One day, flat r and q, after-hours quotes, no bid-ask-aware loss.\n"
            "- **Accuracy.** The networks are several times less accurate than a per-expiry quadratic, including on "
            "unseen expiries (Results tab). Training on price error weights short, low-vega options poorly in vol terms.\n"
            "- **Local vol is fragile.** It divides by a second derivative. Nodes are masked where it is undefined, "
            "and maturities below 0.10 years are left out."
        )
        st.subheader("Checks")
        st.markdown(
            "`python -m scripts.sanity_test` feeds an exact Black-Scholes surface (σ = 20%) through the same autograd "
            "and local-vol code used here and recovers 20% to within 1e-14. It tests the formula, not a trained "
            "network. `python -m pytest` runs the unit tests."
        )
