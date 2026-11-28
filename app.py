"""Streamlit app: results, slice explorer, Dupire local vol and held-out errors.

Run from the repo root:  streamlit run app.py
Every number in the Results tab is read from results/*.json (written by the scripts). The
slice explorer, grid audit and surfaces are recomputed here from the shipped seed-42 checkpoints.
"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.bs_utils import implied_vol
from src.config import (CSV_PATH, EPOCHS, GRID_N, HIDDEN_DIM, LAMBDAS, LR, LR_MIN, MODEL_DIR, N_COLLOCATION, NUM_LAYERS,
                        Q_DIV, R_RATE, RESULTS_DIR, SPLIT_FRAC, SPLIT_SEED, TOL, WIDE_M_RANGE)
from src.data_loader import M_RANGE, MAX_REL_SPREAD, MIN_OPEN_INTEREST
from src.smiles import fit_quadratics, smile_iv
from src.surface import derivatives, grid, load_model, local_vol, market_iv, residuals, split_quotes, violation_rates

DUPIRE_T_MIN = 0.10     # dc/dT and quote density are unreliable at the shortest expiries
SIGMA_COLOR_MAX = 0.6   # local-vol colour scale saturates here; the share above is reported
N_SLICE_T, N_SLICE_M = 80, 150  # slice explorer: maturities (slider steps) x strikes per curve

INK, PINN_C, BASE_C, HARD_C, MUTED, GRID_C = "#1B1F24", "#1F4E79", "#B5523B", "#2F6B52", "#6B7078", "#E6E3DC"
NETS = {"Hard": ("Hard floor", HARD_C, "solid"), "PINN": ("Penalized network", PINN_C, "solid"),
        "Baseline": ("Baseline MLP", BASE_C, "dash")}  # shipped seed-42 checkpoints shown in the app
FONT = "IBM Plex Sans, -apple-system, Helvetica, Arial, sans-serif"
CONSTRAINT_LABELS = {
    "butterfly": "Butterfly  ∂²c/∂m² ≥ 0",
    "calendar": "Calendar  ∂c/∂T + qc + (r−q)m ∂c/∂m ≥ 0",
    "bull_upper": "Bull spread  ∂c/∂m ≤ 0",
    "bull_lower": "Bull spread  ∂c/∂m ≥ −e^(−rT)",
    "price_bound": "Lower bound  c ≥ max(0, e^(−qT) − m e^(−rT))",
    "price_upper": "Upper bound  c ≤ e^(−qT)",
}
VARIANTS = {  # seed-study variant -> (table label, short column label)
    "baseline": ("Baseline MLP (data loss only)", "Baseline MLP"),
    "pinn": ("Penalized network", "Penalized"),
    "pinn_hard": ("Penalized, hard price floor", "Hard floor"),
    "pinn_wide": ("Penalized, wide collocation", "Wide colloc."),
    "pinn_vega": ("Penalized, vega-weighted loss", "Vega-weighted"),
}
PLOT_2D = {"displayModeBar": False, "scrollZoom": False}

st.set_page_config(page_title="SPY volatility surface · arbitrage penalties", layout="wide")
# Table numerals line up in columns (the only custom style in the app).
st.html("<style>table td, table th { font-variant-numeric: tabular-nums; }</style>")


# ----------------------------------------------------------------------------- loading
@st.cache_resource
def load_models():
    paths = {"PINN": MODEL_DIR / "pinn_spy_surface.pth", "Baseline": MODEL_DIR / "baseline_spy_surface.pth",
             "Hard": MODEL_DIR / "pinn_hard_spy_surface.pth"}
    missing = [str(p.relative_to(MODEL_DIR.parent)) for p in paths.values() if not p.exists()]
    if missing:
        st.error(f"Missing checkpoint {', '.join(missing)}. Train them with "
                 "`python -m src.train --variants baseline pinn pinn_hard`.")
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
def lower_bound_violation_max_T():
    """Longest maturity at which the shipped penalized network breaks the price lower bound."""
    T_mesh, m_mesh = grid(T_LO, T_HI, M_LO, M_HI)
    T, m = T_mesh.ravel(), m_mesh.ravel()
    bad = residuals(T, m, *derivatives(load_models()["PINN"], T, m))["price_bound"] < -TOL
    return float(T[bad].max()) if bad.any() else None


@st.cache_data
def heldout_errors():
    """Implied-vol error (vol pts) of each model on the held-out quotes; NaN where undefined."""
    d_train = df_train.assign(market_iv=market_iv(df_train))
    iv_mkt = market_iv(df_test)
    m, T = df_test["moneyness"].values, df_test["T"].values
    ivs = {"Per-expiry quadratic": smile_iv(fit_quadratics(d_train), df_test),
           "Baseline MLP": implied_vol(derivatives(models["Baseline"], T, m)[0], m, T),
           "Penalized network": implied_vol(derivatives(models["PINN"], T, m)[0], m, T),
           "Hard floor": implied_vol(derivatives(models["Hard"], T, m)[0], m, T)}
    return {k: (v - iv_mkt) * 100.0 for k, v in ivs.items()}


@st.cache_data
def dupire_grid(model_key: str, n: int = 70):
    T_mesh, m_mesh = grid(max(DUPIRE_T_MIN, T_LO), T_HI, M_LO, M_HI, n)
    c, c_T, c_m, c_mm = derivatives(load_models()[model_key], T_mesh, m_mesh)
    return T_mesh, m_mesh, local_vol(m_mesh.ravel(), c, c_T, c_m, c_mm).reshape(n, n)


@st.cache_data
def slice_frames(m_lo: float, m_hi: float):
    """Price, convexity and implied vol of both checkpoints on N_SLICE_T maturities, computed once."""
    T_grid = np.linspace(T_LO, T_HI, N_SLICE_T)
    m = np.linspace(m_lo, m_hi, N_SLICE_M)
    T_mesh, m_mesh = np.meshgrid(T_grid, m, indexing="ij")
    out = {"T": T_grid, "m": m}
    for key, model in load_models().items():
        c, c_T, c_m, c_mm = (a.reshape(N_SLICE_T, N_SLICE_M) for a in derivatives(model, T_mesh, m_mesh))
        res = residuals(T_mesh, m_mesh, c, c_T, c_m, c_mm)
        out[key] = {"c": c, "c_mm": c_mm, "iv": implied_vol(c, m_mesh, T_mesh),
                    "n_fly": (res["butterfly"] < -TOL).sum(1), "n_low": (res["price_bound"] < -TOL).sum(1)}
    out["lower"] = np.maximum(0.0, np.exp(-Q_DIV * T_mesh) - m_mesh * np.exp(-R_RATE * T_mesh))
    return out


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


def ms(d, fmt="{:.2f}"):
    """'mean ± std' for a {'mean', 'std'} dict, or the formatted number."""
    if d is None:
        return "–"
    return f"{fmt.format(d['mean'])} ± {fmt.format(d['std'])}" if isinstance(d, dict) else fmt.format(d)


def r4(a, digits=5):
    """Round for the browser payload; NaN becomes None (a gap in the curve)."""
    a = np.round(np.asarray(a, dtype=float), digits)
    return [None if not np.isfinite(v) else float(v) for v in a]


models = load_models()
df_market, df_train, df_test = load_quotes()
T_LO, T_HI = float(df_market["T"].min()), float(df_market["T"].max())
M_LO, M_HI = float(df_market["moneyness"].min()), float(df_market["moneyness"].max())
SNAPSHOT = pd.Timestamp(df_market["snapshot_time"].iloc[0])
SPOT = float(df_market["spot"].iloc[0])
DAYS = (df_market["T"].min() * 365.25, df_market["T"].max() * 365.25)
RESULTS = load_results("results.json")
SEEDS = load_results("seed_results.json")
HOLDOUT = load_results("holdout_expiries.json")
SANITY = load_results("sanity_test.json")

# ----------------------------------------------------------------------------- header
st.title("SPY volatility surface with static-arbitrage penalties")
prose(
    "A neural network fitted to one day of SPY option quotes. It is trained PINN-style: the no-arbitrage conditions "
    "(butterfly, calendar, bull spread, price bounds) are enforced as autograd penalties at collocation points, "
    "as in physics-informed neural networks, except that the constraints here are inequalities instead of a PDE "
    "residual. The network's derivatives then give a Dupire local volatility surface. Every result is compared "
    "with the same network trained without penalties and with per-expiry quadratic and SVI smile fits."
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
        st.warning("No results yet. Run `python -m scripts.run_seeds` and `python -m scripts.eval_iv_rmse`.")
    else:
        summ, cfg = SEEDS["summary"], SEEDS["config"]
        variants = [v for v in VARIANTS if v in summ]
        n_seeds = summ["pinn"]["n_seeds"]
        b, p = summ["baseline"], summ["pinn"]

        st.subheader("Arbitrage")
        prose(
            f"The penalties make the surface usable for Dupire: negative risk-neutral density falls from "
            f"{b['viol_butterfly']['mean']:.0f}% of the quoted grid to {p['viol_butterfly']['mean']:.2f}%. Outside "
            "the quoted strikes violations come back, because no collocation point samples there."
        )
        ext = f", m {WIDE_M_RANGE[0]}–{WIDE_M_RANGE[1]}"
        rows = [("Butterfly", "viol_butterfly"), ("Calendar", "viol_calendar"), ("Bull spread, upper", "viol_bull_upper"),
                ("Bull spread, lower", "viol_bull_lower"), ("Lower price bound", "viol_price_bound"),
                ("Upper price bound", "viol_price_upper"),
                ("Butterfly" + ext, "ext_viol_butterfly"), ("Lower price bound" + ext, "ext_viol_price_bound")]
        arb = pd.DataFrame({VARIANTS[v][1]: {label: ms(summ[v].get(key)) for label, key in rows} for v in variants})
        arb.index.name = "% of grid nodes"
        st.table(arb)
        sa = RESULTS["smile_arbitrage"]
        prose(caption=True, text=
            f"Percent of a {GRID_N}×{GRID_N} (T, m) grid where the condition fails (residual below −{TOL:g}), mean ± std "
            f"over {n_seeds} training seeds on the same split. The last two rows extend the strike range beyond the "
            f"quotes. The per-expiry smiles have {sa['Quadratic']['butterfly_viol_pct']:.0f}% (quadratic) and "
            f"{sa['SVI']['butterfly_viol_pct']:.0f}% (SVI) butterfly violations inside each expiry's quoted strikes, but "
            f"each is {sa['SVI']['n_expiries']} separate curves, not a surface."
        )

        st.subheader("Fit")
        smiles = SEEDS["smiles"]
        hs = HOLDOUT["summary"] if HOLDOUT else {}
        fit_text = (
            f"Soft penalties cost accuracy instead of buying it: {p['test_iv_rmse']['mean']:.2f} vs "
            f"{b['test_iv_rmse']['mean']:.2f} vol points for the unpenalized network, both far from per-expiry SVI "
            f"({smiles['SVI']['iv_rmse']:.2f})."
        )
        if "pinn_hard" in summ:
            h = summ["pinn_hard"]
            fit_text += (
                f" Building the price floor into the network closes most of that gap: the hard-floor network scores "
                f"{h['test_iv_rmse']['mean']:.2f} on the same quotes, prices every quote, and has the lowest price "
                f"error of all models (${h['test_price_rmse_usd']['mean']:.2f} vs ${smiles['SVI']['price_rmse_usd']:.2f} "
                f"for SVI). On every test quote, including the short-dated ones the other networks cannot price, it is "
                f"still about {h['test_iv_rmse_own']['mean'] / smiles['SVI']['iv_rmse_own']:.1f} times SVI's error "
                f"({h['test_iv_rmse_own']['mean']:.2f} vs {smiles['SVI']['iv_rmse_own']:.2f})."
            )
        prose(fit_text)
        fit_rows = {}
        for name, label in (("SVI", "Per-expiry SVI"), ("Quadratic", "Per-expiry quadratic")):
            fit_rows[label] = {"IV RMSE, random split": ms(smiles[name]["iv_rmse"]),
                               "Coverage": f"{smiles[name]['coverage']:.0f}%",
                               "IV RMSE, all quotes it prices": ms(smiles[name]["iv_rmse_own"]),
                               "Price RMSE, all quotes": ms(smiles[name]["price_rmse_usd"], "${:.2f}"),
                               "IV RMSE, held-out expiries": ms(hs.get(name, {}).get("iv_rmse"))}
        for v in variants:
            h = hs.get(v)
            fit_rows[VARIANTS[v][0]] = {
                "IV RMSE, random split": ms(summ[v]["test_iv_rmse"]),
                "Coverage": ms(summ[v]["test_coverage"], "{:.0f}") + "%",
                "IV RMSE, all quotes it prices": ms(summ[v]["test_iv_rmse_own"]),
                "Price RMSE, all quotes": ms(summ[v]["test_price_rmse_usd"], "${:.2f}"),
                "IV RMSE, held-out expiries": ms(h["iv_rmse"]) if h else "–",
            }
        st.table(pd.DataFrame(fit_rows).T)
        held_note = (f" Held-out expiries: {HOLDOUT['config']['n_test_common']} of {HOLDOUT['config']['n_test_total']} "
                     "quotes, smiles interpolated in total variance between neighbouring expiries.") if HOLDOUT else ""
        prose(caption=True, text=
            f"Implied-vol RMSE in vol points (1 = 1% vol), mean ± std over seeds, all models scored on the same "
            f"{cfg['n_test_common']} of {cfg['n_test_total']} test quotes: those where the market and every model have "
            "an implied vol (a price at or below intrinsic has none). Coverage is the share of test quotes a model can "
            "price in implied vol; the next column is the error over all of those, comparable only between rows with "
            "the same coverage. Price RMSE is in dollars per share over all test quotes, so no quote is dropped."
            + held_note
        )

        st.subheader("What this means")
        shipped = RESULTS["models"]
        max_T = lower_bound_violation_max_T()
        bullets = [
            "Soft penalties give a single smooth (T, m) surface with almost no density violations where the data is, "
            "which makes the Dupire formula usable. They do not improve the fit.",
            f"The soft networks underfit rather than overfit: train and test errors are close "
            f"({shipped['Penalized network']['train_iv_rmse']:.2f} vs {shipped['Penalized network']['test_iv_rmse']:.2f} "
            f"penalized, {shipped['Baseline MLP']['train_iv_rmse']:.2f} vs {shipped['Baseline MLP']['test_iv_rmse']:.2f} "
            "baseline, shipped checkpoints).",
            f"They still break the lower price bound on {p['viol_price_bound']['mean']:.0f}% of the quoted grid"
            + (f"; in the shipped penalized checkpoint, only at maturities up to {max_T:.2f} years." if max_T else "."),
        ]
        if "pinn_hard" in summ:
            h = summ["pinn_hard"]
            bullets.append(
                "The hard floor uses the same network, data and training; only the output changes, to a smoothed "
                "intrinsic value plus a positive network term. The lower bound then holds by construction, every "
                f"quote gets an implied vol, and the common-quote error falls from {p['test_iv_rmse']['mean']:.2f} to "
                f"{h['test_iv_rmse']['mean']:.2f}. That suggests the soft networks' underfit came from having to learn "
                "the intrinsic-value kink, not from network size."
            )
        prose("\n".join(f"- {x}" for x in bullets))

# ----------------------------------------------------------------------------- slice explorer
with tab_slice:
    st.subheader("One maturity at a time")
    if RESULTS:
        sh = RESULTS["models"]
        prose(
            f"The shipped seed-42 checkpoints. On the {RESULTS['common_mask']['n_test']} common test quotes their "
            f"implied-vol error is {sh['Hard floor']['test_iv_rmse']:.2f} (hard floor), "
            f"{sh['Penalized network']['test_iv_rmse']:.2f} (penalized) and {sh['Baseline MLP']['test_iv_rmse']:.2f} "
            f"(baseline) vol points, against {sh['SVI']['test_iv_rmse']:.2f} for SVI. One seed; the Results tab has "
            "the spread over seeds."
        )
    wide = st.toggle(f"Wide strikes, m {WIDE_M_RANGE[0]}–{WIDE_M_RANGE[1]}",
                     help="Extend the strike range beyond the quotes. Out there the surface is pure extrapolation.")
    sl = slice_frames(*(WIDE_M_RANGE if wide else (M_LO, M_HI)))
    m_s, T_grid = sl["m"], sl["T"]
    quote_iv = market_iv(df_market)

    def frame_data(i, with_x=False):
        """Traces for maturity i. Frames merge into the existing traces, so the fixed strike
        grid is sent once (with_x=True for the first draw) and frames carry only y values."""
        near = (df_market["T"] - T_grid[i]).abs().values <= 0.03
        xs = {"x": r4(m_s, 4)} if with_x else {}
        data = [go.Scatter(x=r4(df_market["moneyness"].values[near], 4), y=r4(df_market["normalized_price"].values[near])),
                go.Scatter(y=r4(sl["lower"][i]), **xs),
                go.Scatter(x=r4(df_market["moneyness"].values[near], 4), y=r4(quote_iv[near], 4))]
        for k in NETS:
            data += [go.Scatter(y=r4(sl[k]["c"][i]), **xs), go.Scatter(y=r4(sl[k]["c_mm"][i], 3), **xs),
                     go.Scatter(y=r4(sl[k]["iv"][i], 4), **xs)]
        return data

    def label(i):
        T = T_grid[i]
        fly = " / ".join(str(sl[k]["n_fly"][i]) for k in NETS)
        low = " / ".join(str(sl[k]["n_low"][i]) for k in NETS)
        return (f"T = {T:.2f} y ({T * 365.25:.0f} d) · of {N_SLICE_M} strikes, negative density on {fly} and below "
                f"the lower bound on {low} (hard floor / penalized / baseline)")

    i0 = int(np.argmin(np.abs(T_grid - 0.45)))
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("Price c = C/S₀", "Convexity ∂²c/∂m² (density)", "Implied volatility"))
    quote_marker = dict(size=5, color=MUTED, opacity=0.55)
    first = frame_data(i0, with_x=True)
    specs = [(dict(mode="markers", name="Quotes within ±0.03 y", marker=quote_marker), 1),
             (dict(mode="lines", name="No-arbitrage lower bound", line=dict(color=MUTED, width=1, dash="dot")), 1),
             (dict(mode="markers", showlegend=False, marker=quote_marker), 3)]
    for k, (name, color, dash) in NETS.items():
        line = dict(color=color, width=2.2, dash=dash)
        specs += [(dict(mode="lines", name=name, line=line), 1), (dict(mode="lines", showlegend=False, line=line), 2),
                  (dict(mode="lines", showlegend=False, line=line), 3)]
    for trace, (kw, col) in zip(first, specs):
        trace.update(**kw, hoverinfo="skip")
        fig.add_trace(trace, 1, col)
    fig.frames = [go.Frame(name=str(i), data=frame_data(i)) for i in range(N_SLICE_T)]
    fig.add_hline(y=0, line=dict(color=INK, width=0.8), row=1, col=2)

    # Fixed axes over all maturities, so the curves move and the axes do not.
    def span(*arrays, pad=0.05):
        v = np.concatenate([np.asarray(a, float).ravel() for a in arrays])
        lo, hi = np.nanpercentile(v, 0.5), np.nanpercentile(v, 99.5)
        return [lo - pad * (hi - lo), hi + pad * (hi - lo)]
    fig.update_yaxes(range=span(sl["PINN"]["c"], df_market["normalized_price"]), row=1, col=1)
    fig.update_yaxes(range=span(*(sl[k]["c_mm"] for k in NETS)), row=1, col=2)
    fig.update_yaxes(range=span(sl["PINN"]["iv"], quote_iv[quote_iv < 1.0]), tickformat=".0%", row=1, col=3)
    fig.update_xaxes(title_text="m = K/S₀", fixedrange=True, range=[m_s[0], m_s[-1]])
    fig.update_yaxes(fixedrange=True)
    fig.update_annotations(font=dict(size=13, family=FONT))
    fig.update_layout(sliders=[dict(
        active=i0, x=0, len=1, y=-0.32, pad=dict(t=0), ticklen=0, tickcolor="rgba(0,0,0,0)",
        font=dict(color="rgba(0,0,0,0)", size=1), bgcolor="#E6E3DC", bordercolor="#C9C5BC", activebgcolor=PINN_C,
        currentvalue=dict(prefix="", font=dict(size=13, color=INK, family=FONT), xanchor="left"),
        steps=[dict(method="animate", label=label(i),
                    args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                         transition=dict(duration=0))]) for i in range(N_SLICE_T)],
    )])
    style(fig, 520)
    fig.update_layout(margin=dict(b=120), legend=dict(y=-0.16))
    st.plotly_chart(fig, width="stretch", config=PLOT_2D)
    prose(caption=True, text=
        f"Drag the slider: the curves update in the browser across {N_SLICE_T} precomputed maturities from "
        f"{T_LO:.2f} to {T_HI:.2f} years. Gaps in the implied-vol curves are prices with no implied vol."
    )

    st.subheader("Whole-grid audit of these checkpoints")
    for title, rng in (("Quoted strikes", (M_LO, M_HI)), (f"Extended strikes, m {WIDE_M_RANGE[0]}–{WIDE_M_RANGE[1]}", WIDE_M_RANGE)):
        tbl = pd.DataFrame({NETS[k][0]: audit(k, *rng) for k in reversed(NETS)}).rename(index=CONSTRAINT_LABELS)
        st.markdown(f"**{title}**, % of a {GRID_N}×{GRID_N} grid")
        st.table(tbl.style.format("{:.2f}"))

# ----------------------------------------------------------------------------- local vol
with tab_dupire:
    st.subheader("Dupire local volatility")
    st.latex(r"\sigma_{\mathrm{loc}}^2(T, m) = \frac{2\left(\partial_T c + q\,c + (r - q)\, m\, \partial_m c\right)}"
             r"{m^2\, \partial_{mm} c}")
    fig_d = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03,
                          subplot_titles=[v[0] for v in NETS.values()])
    stats = {}
    for col, key in enumerate(NETS, start=1):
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
        f"density is at or below 1e-6. They are masked, not clipped or smoothed. Defined on "
        + ", ".join(f"{stats[k][0]:.0%} ({NETS[k][0].lower()})" for k in NETS)
        + f" of the grid for T ≥ {DUPIRE_T_MIN}. The colour scale saturates at {SIGMA_COLOR_MAX:.0%}, which "
        + ", ".join(f"{stats[k][1]:.1%}" for k in NETS)
        + " of defined cells exceed. The hard floor fits prices best but its local vol has a ridge along the "
        "forward (m ≈ e^((r−q)T)): its smoothed price floor bends sharply there and Dupire divides by that "
        "curvature. The soft-penalty network gives the cleanest surface. Second derivatives are noisy where quotes "
        "are sparse."
    )

# ----------------------------------------------------------------------------- held-out errors
with tab_errors:
    st.subheader("Where each model misses")
    errs = heldout_errors()
    fig_e = make_subplots(rows=1, cols=len(errs), shared_yaxes=True, horizontal_spacing=0.025,
                          subplot_titles=list(errs))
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
        "intrinsic, so it has no implied vol; the price RMSE in the Results tab still counts them."
    )

# ----------------------------------------------------------------------------- method
with tab_method:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Model and training")
        st.markdown(
            f"An MLP with {NUM_LAYERS} hidden layers of {HIDDEN_DIM} units and Softplus activations, so second "
            "derivatives exist everywhere. Input (T, m), output the normalized call price c = C/S₀ with m = K/S₀.\n\n"
            "Loss: relative squared price error on the training quotes, plus squared hinge penalties on each "
            f"no-arbitrage condition, evaluated by autograd at {N_COLLOCATION:,} random collocation points redrawn every "
            f"epoch over the quoted (T, m) box. Full-batch Adam, learning rate {LR:g} with cosine decay to {LR_MIN:g}, "
            f"{EPOCHS:,} epochs. The baseline is the same network and seed without the penalties."
        )
        st.latex(r"\mathcal{L} = \mathcal{L}_{\mathrm{data}} + \sum_{k} \lambda_k \, \frac{1}{N}\sum_{i=1}^{N} "
                 r"\mathrm{ReLU}\big(-g_k(T_i, m_i)\big)^2")
        st.markdown(
            "Each $g_k$ is one condition written as $g_k \\ge 0$ (butterfly, calendar, the two bull-spread bounds, "
            f"the price bound) and $(T_i, m_i)$ are the $N = {N_COLLOCATION}$ collocation points. The hard-floor variant "
            "writes the price as a smoothed intrinsic value plus a non-negative network term, so the lower bound "
            "holds by construction."
        )
        st.subheader("Data")
        st.markdown(
            f"SPY option chain from Yahoo Finance via yfinance, captured {SNAPSHOT:%d %B %Y} at {SNAPSHOT:%H:%M} UTC, "
            f"after the US close. Expiries from {DAYS[0]:.0f} to {DAYS[1]:.0f} days, strikes from {M_RANGE[0]:.0%} to "
            f"{M_RANGE[1]:.0%} of spot. Quotes need a bid, an ask above it, open interest of at least "
            f"{MIN_OPEN_INTEREST} and a spread of at most {MAX_REL_SPREAD:.0%} of mid. Calls are used above spot; puts "
            "below spot are converted to calls with put-call parity. Prices are bid-ask mids divided by spot."
        )
    with right:
        st.subheader("Limitations")
        st.markdown(
            "- **American exercise.** SPY options are American; put-call parity and Dupire assume European "
            "exercise. The early-exercise premium biases the converted puts. Not corrected.\n"
            "- **Soft constraints.** Penalties reduce violations where collocation points land. They guarantee "
            "nothing, and outside the quoted strikes violations return.\n"
            "- **Hyperparameters.** Penalty weights, epochs, learning rate and network size were set by hand during "
            "development, with no separate validation split, so they may be tuned to this snapshot.\n"
            "- **One snapshot.** One day, flat r and q, after-hours quotes, no bid-ask-aware loss.\n"
            "- **Accuracy.** The networks are several times less accurate than per-expiry smile fits, including on "
            "unseen expiries (Results tab). Training on price error weights short, low-vega options poorly in vol "
            "terms.\n"
            f"- **Local vol is fragile.** It divides by a second derivative. Nodes are masked where it is undefined, "
            f"and maturities below {DUPIRE_T_MIN:.2f} years are left out."
        )
        st.subheader("Checks")
        sanity = (f"recovers {SANITY['input_vol']:.0%} with a maximum error of {SANITY['max_abs_error']:.1e}"
                  if SANITY else "checks the recovered vol (run it to write results/sanity_test.json)")
        st.markdown(
            "`python -m scripts.sanity_test` feeds an exact Black-Scholes surface (σ = 20%) through the same autograd "
            f"and local-vol code used here and {sanity}. It tests the formula, not a trained network. "
            "`python -m pytest` runs the unit tests."
        )
