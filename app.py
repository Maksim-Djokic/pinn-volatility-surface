"""Streamlit app: results, slice explorer, Dupire local vol and held-out errors.

Run from the repo root:  streamlit run app.py
Every number in the Results tab is read from results/*.json (written by the scripts). The
slice explorer, grid audit and surfaces are recomputed here from the seed-42 models in models/.
"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.bs_utils import implied_vol
from src.config import (CSV_PATH, EPOCHS, GRID_N, HIDDEN_DIM, LAMBDAS, LR, LR_MIN, MODEL_DIR, N_COLLOCATION, NUM_LAYERS,
                        Q_DIV, R_RATE, RESULTS_DIR, SPLIT_SEED, TOL, WIDE_M_RANGE)
from src.data_loader import M_RANGE, MAX_REL_SPREAD, MIN_OPEN_INTEREST
from src.surface import derivatives, grid, load_model, local_vol, market_iv, residuals, violation_rates

DUPIRE_T_MIN = 0.10     # dc/dT and quote density are unreliable at the shortest expiries
SIGMA_COLOR_MAX = 0.6   # local-vol colour scale saturates here; the share above is reported
N_SLICE_T, N_SLICE_M = 80, 150  # slice explorer: evenly spaced maturities (plus the 19 expiries) x strikes
GITHUB_URL = "https://github.com/Maksim-Djokic/pinn-volatility-surface"
LINKEDIN_URL = "https://www.linkedin.com/in/maksim-djokic-815388402/"

INK, PINN_C, BASE_C, HARD_C, MUTED, GRID_C = "#1B1F24", "#1F4E79", "#B5523B", "#2F6B52", "#6B7078", "#E6E3DC"
NETS = {"Hard": ("Hard floor", HARD_C, "solid"), "PINN": ("Penalized network", PINN_C, "solid"),
        "Baseline": ("Baseline MLP", BASE_C, "dash")}  # seed-42 models shown in the app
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
    "pinn_wide": ("Penalized, wide collocation", "Wide collocation"),
    "pinn_vega": ("Penalized, vega-weighted loss", "Vega-weighted"),
}
PLOT_2D = {"displayModeBar": False, "scrollZoom": False}

st.set_page_config(page_title="Arbitrage-aware SPY volatility surface", layout="wide")
# Two style rules: table numerals line up, and Streamlit's 6rem default top padding shrinks to 4.5rem, still
# enough to clear Streamlit Community Cloud's fixed toolbar (about 60 px).
st.html("<style>table td, table th { font-variant-numeric: tabular-nums; }"
        "[data-testid='stMainBlockContainer'] { padding-top: 4.5rem; } h1 { padding-top: 0 !important; }</style>")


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
    return pd.read_csv(CSV_PATH)


@st.cache_data
def load_results(name: str):
    path = RESULTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def audit(model_key: str, m_lo: float, m_hi: float):
    return violation_rates(load_models()[model_key], T_LO, T_HI, m_lo, m_hi)


@st.cache_data
def lower_bound_violation_max_T():
    """Longest maturity at which the seed-42 penalized network breaks the price lower bound."""
    T_mesh, m_mesh = grid(T_LO, T_HI, M_LO, M_HI)
    T, m = T_mesh.ravel(), m_mesh.ravel()
    bad = residuals(T, m, *derivatives(load_models()["PINN"], T, m))["price_bound"] < -TOL
    return float(T[bad].max()) if bad.any() else None


@st.cache_data
def heldout_errors():
    """Per-quote implied-vol error (vol pts) on the test split, from results/test_quote_ivs.csv
    (written by scripts/eval_iv_rmse.py). NaN where a model price has no implied vol."""
    q = pd.read_csv(RESULTS_DIR / "test_quote_ivs.csv")
    names = {"SVI": "Per-expiry SVI", "Baseline MLP": "Baseline MLP", "Penalized network": "Penalized network",
             "Hard floor": "Hard floor"}
    return q[["T", "moneyness"]], {label: (q[col] - q["market"]).values * 100.0 for col, label in names.items()}


@st.cache_data
def dupire_grid(model_key: str, n: int = 70):
    T_mesh, m_mesh = grid(max(DUPIRE_T_MIN, T_LO), T_HI, M_LO, M_HI, n)
    c, c_T, c_m, c_mm = derivatives(load_models()[model_key], T_mesh, m_mesh)
    return T_mesh, m_mesh, local_vol(m_mesh.ravel(), c, c_T, c_m, c_mm).reshape(n, n)


@st.cache_data
def slice_figure(m_lo: float, m_hi: float, narrow: bool = False) -> go.Figure:
    """Price, convexity and implied vol of the three seed-42 models, one Plotly frame per maturity.

    Built once and cached. Frames sit on an even grid plus the 19 real expiries; quotes are drawn only
    on an expiry's own frame, so they are never compared with curves at a different maturity.
    Frames merge into the existing traces, so after the first draw they carry only y values.
    On a phone (narrow) the three panels stack instead of sitting side by side.
    """
    SLICE_T, SLICE_B = 112, (150 if narrow else 135)  # px; controls stack above the panels, legend sits below the axis title
    STRIP = 36  # px, the two-line counts strip
    PANEL_H, GAP_PX = 190, 64  # phone only: height of one stacked panel, gap that holds its title and tick labels
    PLOT_H = STRIP + 3 * PANEL_H + 3 * GAP_PX if narrow else 408
    SLICE_H = SLICE_T + PLOT_H + SLICE_B
    pos = (lambda p: (p + 1, 1)) if narrow else (lambda p: (2, p))  # panel 1..3 -> (row, col)
    expiries = np.sort(df_market["T"].round(6).unique())
    T_grid = np.unique(np.concatenate([np.linspace(T_LO, T_HI, N_SLICE_T), expiries]))
    m = np.linspace(m_lo, m_hi, N_SLICE_M)
    T_mesh, m_mesh = np.meshgrid(T_grid, m, indexing="ij")
    curves = {}
    for key, model in load_models().items():
        c, c_T, c_m, c_mm = (a.reshape(len(T_grid), N_SLICE_M) for a in derivatives(model, T_mesh, m_mesh))
        res = residuals(T_mesh, m_mesh, c, c_T, c_m, c_mm)
        curves[key] = {"c": c, "c_mm": c_mm, "iv": implied_vol(c, m_mesh, T_mesh),
                       "n_fly": (res["butterfly"] < -TOL).sum(1), "n_low": (res["price_bound"] < -TOL).sum(1)}
    lower = np.maximum(0.0, np.exp(-Q_DIV * T_mesh) - m_mesh * np.exp(-R_RATE * T_mesh))
    quote_iv = market_iv(df_market)
    T_quote = df_market["T"].round(6).values

    def span(*arrays, pad=0.05):
        v = np.concatenate([np.asarray(x, float).ravel() for x in arrays])
        lo, hi = np.nanpercentile(v, 0.5), np.nanpercentile(v, 99.5)
        return [lo - pad * (hi - lo), hi + pad * (hi - lo)]
    y_ranges = [span(curves["PINN"]["c"], df_market["normalized_price"]),
                span(*(curves[k]["c_mm"] for k in NETS)),
                span(curves["PINN"]["iv"], quote_iv[quote_iv < 1.0])]

    def frame_data(i, with_x=False):
        on_expiry = T_quote == round(float(T_grid[i]), 6)
        qm = r4(df_market["moneyness"].values[on_expiry], 4)
        xs = {"x": r4(m, 4)} if with_x else {}
        data = [go.Scatter(x=qm, y=r4(df_market["normalized_price"].values[on_expiry])),
                go.Scatter(y=r4(lower[i]), **xs),
                go.Scatter(x=qm, y=r4(quote_iv[on_expiry], 4)),
                go.Scatter(x=[0], y=[0.5], text=[badge_line(i)])]
        for k in NETS:
            data += [go.Scatter(y=r4(curves[k]["c"][i]), **xs), go.Scatter(y=r4(curves[k]["c_mm"][i], 3), **xs),
                     go.Scatter(y=r4(curves[k]["iv"][i], 4), **xs)]
        return data

    def badge_line(i):
        """One line above the panels: strikes with negative density / below the price bound, per model."""
        counts = "  ".join(f"<span style='color:{c}'><b>{short}</b> {curves[k]['n_fly'][i]} / {curves[k]['n_low'][i]}</span>"
                            for k, (short, c) in BADGES.items())
        return f"Strikes with density &lt; 0 / below the price bound:<br>{counts}"

    def step_label(i):
        T = T_grid[i]
        quoted = (T_quote == round(float(T), 6)).any()
        return f"T = {T:.2f} y ({T * 365.25:.0f} days)" + (" · expiry with quotes" if quoted else "")

    BADGES = {k: (short, NETS[k][1]) for k, short in (("Hard", "Hard"), ("PINN", "Penalized"), ("Baseline", "Baseline"))}
    i0 = int(np.argmin(np.abs(T_grid - expiries[np.argmin(np.abs(expiries - 0.45))])))  # an expiry, so quotes show
    # row 1 is a thin strip for the per-model counts, row 2 holds the three panels (titles sit in the gap)
    gap = (GAP_PX if narrow else 40) / PLOT_H
    titles = ("", "Price c = C/S₀", "Convexity ∂²c/∂m²", "Implied vol.")
    if narrow:
        fig = make_subplots(rows=4, cols=1, vertical_spacing=gap, row_heights=[STRIP] + [PANEL_H] * 3, subplot_titles=titles)
    else:
        fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.07, vertical_spacing=gap,
                            row_heights=[STRIP, PLOT_H * (1 - gap) - STRIP], specs=[[dict(colspan=3), None, None], [{}, {}, {}]],
                            subplot_titles=titles)
    quote_marker = dict(size=6, color=INK, opacity=0.45)
    specs = [(dict(mode="markers", name="Market quotes", marker=quote_marker), 1),
             (dict(mode="lines", name="Price lower bound", line=dict(color=MUTED, width=1, dash="dot")), 1),
             (dict(mode="markers", showlegend=False, marker=quote_marker), 3),
             (dict(mode="text", showlegend=False, textposition="middle right",
                   textfont=dict(size=12, family=FONT, color=INK)), 1)]
    for k, (name, color, dash) in NETS.items():
        line = dict(color=color, width=2.2, dash=dash)
        specs += [(dict(mode="lines", name=name, line=line), 1), (dict(mode="lines", showlegend=False, line=line), 2),
                  (dict(mode="lines", showlegend=False, line=line), 3)]
    for trace, (kw, col) in zip(frame_data(i0, with_x=True), specs):
        trace.update(**kw, hoverinfo="skip")
        fig.add_trace(trace, *((1, 1) if kw["mode"] == "text" else pos(col)))
    fig.frames = [go.Frame(name=str(i), data=frame_data(i)) for i in range(len(T_grid))]
    fig.add_hline(y=0, line=dict(color=INK, width=0.8), row=pos(2)[0], col=pos(2)[1])
    for p, rng in enumerate(y_ranges, start=1):
        fig.update_yaxes(range=rng, row=pos(p)[0], col=pos(p)[1])
    fig.update_yaxes(tickformat=".0%", row=pos(3)[0], col=pos(3)[1])
    fig.update_xaxes(fixedrange=True, range=[m[0], m[-1]])
    for p in ((3,) if narrow else (1, 2, 3)):  # stacked panels share m, so only the bottom one gets the axis title
        fig.update_xaxes(title_text="m = K/S₀", row=pos(p)[0], col=pos(p)[1])
    fig.update_yaxes(fixedrange=True)
    fig.update_xaxes(visible=False, range=[0, 1], row=1, col=1)  # the counts strip: no ticks, no title
    fig.update_yaxes(visible=False, range=[0, 1], row=1, col=1)
    fig.update_annotations(font=dict(size=13, family=FONT))
    animate = dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))
    fig.update_layout(
        sliders=[dict(
            active=i0, x=0, len=1, y=1 + 10 / PLOT_H, yanchor="bottom", pad=dict(t=0, b=0), ticklen=0,
            tickcolor="rgba(0,0,0,0)", font=dict(color="rgba(0,0,0,0)", size=1), bgcolor="#E6E3DC",
            bordercolor="#C9C5BC", activebgcolor=PINN_C,
            currentvalue=dict(prefix="", font=dict(size=14, color=INK, family=FONT), xanchor="left", offset=6),
            steps=[dict(method="animate", label=step_label(i), args=[[str(i)], animate]) for i in range(len(T_grid))],
        )],
        updatemenus=[dict(
            type="buttons", direction="left", x=0, y=1 + 68 / PLOT_H, xanchor="left", yanchor="bottom", pad=dict(t=0, r=6),
            showactive=False, bgcolor="#F2F0EA", bordercolor="#C9C5BC", font=dict(size=12, family=FONT),
            buttons=[dict(label="Play", method="animate",
                          args=[None, dict(mode="immediate", fromcurrent=True, frame=dict(duration=60, redraw=False),
                                           transition=dict(duration=0))]),
                     dict(label="Pause", method="animate", args=[[None], animate])],
        )],
    )
    style(fig, SLICE_H)
    fig.update_layout(margin=dict(t=SLICE_T, b=SLICE_B))
    return fig


def style(fig, height):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=INK), margin=dict(l=10, r=10, t=36, b=10),
        legend=dict(orientation="h", yref="container", y=0, yanchor="bottom", xanchor="left", x=0, font=dict(size=12)),
        hoverlabel=dict(font_family=FONT), dragmode=False,
    )
    fig.update_xaxes(gridcolor=GRID_C, zeroline=False, linecolor="#C9C5BC", ticks="outside", tickcolor="#C9C5BC")
    fig.update_yaxes(gridcolor=GRID_C, zeroline=False, linecolor="#C9C5BC", ticks="outside", tickcolor="#C9C5BC")
    return fig


def on_phone() -> bool:
    """Phones get stacked panels; there is no viewport width on the server, so go by the browser's user agent."""
    ua = st.context.headers.get("User-Agent", "")
    return any(k in ua for k in ("Mobi", "iPhone", "Android"))


PHONE = on_phone()


def prose(text, caption=False):
    """Body text at a readable line length (about 90 characters) inside the wide layout."""
    col, _ = st.columns([5, 2])
    (col.caption if caption else col.markdown)(text)


def ms(d, fmt="{:.2f}"):
    """'mean ± std' for a {'mean', 'std'} dict, or the formatted number. One rule for small values:
    identical on every seed prints the value alone (0 for zero), and a std below the last shown decimal prints as (± <0.01)."""
    if d is None:
        return "–"
    if not isinstance(d, dict):
        return fmt.format(d)
    if d["std"] == 0:  # identical on every seed
        return "0" if d["mean"] == 0 else fmt.format(d["mean"])
    std = fmt.format(d["std"])
    mean = fmt.format(d["mean"])
    return f"{mean} ± {std}" if float(std.strip("$%")) > 0 else f"{mean} (± <0.01)"


def sci(x):
    """5.19e-15 -> '5.2 × 10⁻¹⁵'."""
    mant, exp = f"{x:.1e}".split("e")
    return f"{mant} × 10" + str(int(exp)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def r4(a, digits=5):
    """Round for the browser payload; NaN becomes None (a gap in the curve)."""
    a = np.round(np.asarray(a, dtype=float), digits)
    return [None if not np.isfinite(v) else float(v) for v in a]


models = load_models()
df_market = load_quotes()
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
head, side = st.columns([7, 2], vertical_alignment="center")
with head:
    st.title("Arbitrage-aware SPY volatility surface with a physics-informed network", anchor=False)
    st.markdown("A neural network fitted to one day of SPY option quotes, trained to respect no-arbitrage rules so "
                "that local volatility can be read from it.")
with side:
    st.markdown(f"<div style='text-align:right'>Maksim Djokic · <a href='{GITHUB_URL}'>GitHub</a> · "
                f"<a href='{LINKEDIN_URL}'>LinkedIn</a></div>", unsafe_allow_html=True)
    _, pop = st.columns([1, 3])
    with pop.popover("Data & settings", width="stretch"):
        st.markdown(
            f"**Snapshot** {SNAPSHOT:%d %b %Y}, {SNAPSHOT:%H:%M} UTC  \n**SPY spot** ${SPOT:,.2f}  \n"
            f"**Quotes** {len(df_market):,} out-of-the-money, {df_market['T'].round(6).nunique()} expiries  \n"
            f"**Rates** r = {R_RATE:.1%}, q = {Q_DIV:.1%} (flat)  \n"
            f"**Penalty weights** butterfly {LAMBDAS['fly']:g}, calendar {LAMBDAS['cal']:g}, bull {LAMBDAS['bull']:g}, "
            f"bounds {LAMBDAS['bounds']:g}"
        )

tab_results, tab_slice, tab_dupire, tab_errors, tab_method = st.tabs(
    ["Results", "Slice explorer", "Local volatility", "Held-out errors", "Method and limitations"]
)

# ----------------------------------------------------------------------------- results
with tab_results:
    if not (RESULTS and SEEDS and SANITY):
        st.warning("No results yet. Run `python -m scripts.run_seeds`, `python -m scripts.eval_iv_rmse` and "
                   "`python -m scripts.sanity_test`.")
    else:
        summ, cfg = SEEDS["summary"], SEEDS["config"]
        variants = [v for v in VARIANTS if v in summ]
        main_variants = [v for v in ("baseline", "pinn", "pinn_hard") if v in summ]
        ablations = [v for v in variants if v not in main_variants]
        n_seeds = summ["pinn"]["n_seeds"]
        b, p, h = summ["baseline"], summ["pinn"], summ["pinn_hard"]
        smiles = SEEDS["smiles"]
        hs = HOLDOUT["summary"] if HOLDOUT else {}

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Butterfly violations", f"{b['viol_butterfly']['mean']:.0f}% → {p['viol_butterfly']['mean']:.2f}%")
        k1.caption(f"Share of the quoted grid with negative density, without vs with penalties ({n_seeds} seeds)")
        k2.metric("IV error, hard floor vs SVI", f"{h['test_iv_rmse']['mean']:.2f} vs {smiles['SVI']['iv_rmse']:.2f}")
        k2.caption(f"Vol points on the same {cfg['n_test_common']} test quotes ({n_seeds} seeds)")
        cov_lo = min(b["test_coverage"]["mean"], p["test_coverage"]["mean"])
        cov_hi = max(b["test_coverage"]["mean"], p["test_coverage"]["mean"])
        k3.metric("Quotes priced", f"{h['test_coverage']['mean']:.0f}% vs {cov_lo:.0f}–{cov_hi:.0f}%")
        k3.caption("Test quotes with an implied vol: hard floor vs the networks without it")
        k4.metric("Dupire code check", f"{sci(SANITY['max_abs_error'])}")
        k4.caption(f"Max error recovering a constant {SANITY['input_vol']:.0%} vol from an exact Black-Scholes surface")

        prose(
            "**Why it matters.** Arbitrage in an option-price surface means negative probabilities. A surface without "
            "it can be turned into a local-volatility model, the input for pricing exotic options. The network here is "
            "trained PINN-style: the no-arbitrage conditions are penalties computed with autograd, as in "
            "physics-informed networks, but as inequalities instead of a PDE."
        )

        st.subheader("Arbitrage", anchor=False)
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

        def arb_table(vs):
            t = pd.DataFrame({VARIANTS[v][1]: {label: ms(summ[v].get(key)) for label, key in rows} for v in vs})
            t.index.name = "% of grid nodes"
            if "pinn_hard" in vs:
                for row in ("Lower price bound", "Lower price bound" + ext):
                    t.loc[row, VARIANTS["pinn_hard"][1]] = "0 (by construction)"
            return t

        st.table(arb_table(main_variants))
        sa = RESULTS["smile_arbitrage"]
        prose(caption=True, text=
            f"Percent of a {GRID_N}×{GRID_N} (T, m) grid where the condition fails (residual below −{TOL:g}), mean ± std "
            f"over {n_seeds} training seeds on the same split. The last two rows extend the strike range beyond the "
            f"quotes. The per-expiry smiles have {sa['Quadratic']['butterfly_viol_pct']:.0f}% (quadratic) and "
            f"{sa['SVI']['butterfly_viol_pct']:.0f}% (SVI) butterfly violations inside each expiry's quoted strikes, but "
            f"each is {sa['SVI']['n_expiries']} separate curves, not a surface."
        )
        if ablations:
            with st.expander("Ablations: wide collocation and vega-weighted loss"):
                st.table(arb_table(ablations))

        st.subheader("Fit", anchor=False)
        prose(
            f"Building the price floor into the network brings it within "
            f"{h['test_iv_rmse']['mean'] - smiles['SVI']['iv_rmse']:.2f} vol points of per-expiry SVI on the common "
            f"quotes ({h['test_iv_rmse']['mean']:.2f} vs {smiles['SVI']['iv_rmse']:.2f}), and it prices every quote with "
            f"the lowest dollar error of any model (${h['test_price_rmse_usd']['mean']:.2f} vs "
            f"${smiles['SVI']['price_rmse_usd']:.2f})."
            + (f" On six expiries it never saw it scores {hs['pinn_hard']['iv_rmse']['mean']:.2f}, against "
               f"{hs['SVI']['iv_rmse']:.2f} for SVI." if "pinn_hard" in hs else "")
            + f" The trade-off: over every test quote, including the short-dated ones the other networks cannot price, "
            f"SVI's error is less than half of it ({smiles['SVI']['iv_rmse_own']:.2f} vs {h['test_iv_rmse_own']['mean']:.2f}). "
            f"Soft penalties alone do not improve the fit ({p['test_iv_rmse']['mean']:.2f} vs "
            f"{b['test_iv_rmse']['mean']:.2f} without them)."
        )

        def fit_table(vs, with_smiles):
            fit_rows = {}
            if with_smiles:
                for name, lbl in (("SVI", "Per-expiry SVI"), ("Quadratic", "Per-expiry quadratic")):
                    fit_rows[lbl] = {"IV RMSE, common quotes": ms(smiles[name]["iv_rmse"]),
                                     "Coverage": f"{smiles[name]['coverage']:.0f}%",
                                     "IV RMSE, all quotes it prices": ms(smiles[name]["iv_rmse_own"]),
                                     "Price RMSE, all quotes": ms(smiles[name]["price_rmse_usd"], "${:.2f}"),
                                     "IV RMSE, held-out expiries": ms(hs.get(name, {}).get("iv_rmse"))}
            for v in vs:
                hv = hs.get(v)
                fit_rows[VARIANTS[v][0]] = {
                    "IV RMSE, common quotes": ms(summ[v]["test_iv_rmse"]),
                    "Coverage": ms(summ[v]["test_coverage"], "{:.0f}") + "%",
                    "IV RMSE, all quotes it prices": ms(summ[v]["test_iv_rmse_own"]),
                    "Price RMSE, all quotes": ms(summ[v]["test_price_rmse_usd"], "${:.2f}"),
                    "IV RMSE, held-out expiries": ms(hv["iv_rmse"]) if hv else "–",
                }
            return pd.DataFrame(fit_rows).T

        st.table(fit_table(["pinn_hard", "pinn", "baseline"], with_smiles=True))
        held_note = (f" Held-out expiries: {HOLDOUT['config']['n_test_common']} of {HOLDOUT['config']['n_test_total']} "
                     "quotes, smiles interpolated in total variance between neighbouring expiries.") if HOLDOUT else ""
        prose(caption=True, text=
            f"Implied-vol RMSE in vol points (1 = 1% vol), mean ± std over seeds. Common quotes: the same "
            f"{cfg['n_test_common']} of {cfg['n_test_total']} test quotes for every model, those where the market and "
            "every model have an implied vol (a price at or below intrinsic has none). Coverage is the share of test "
            "quotes a model can price in implied vol; the next column is its error over all of those, comparable only "
            "between rows with the same coverage. Price RMSE is in dollars per share over all test quotes."
            + held_note
        )
        if ablations:
            with st.expander("Ablations: wide collocation and vega-weighted loss"):
                st.table(fit_table(ablations, with_smiles=False))

        st.subheader("What this means", anchor=False)
        seed42 = RESULTS["models"]
        max_T = lower_bound_violation_max_T()
        bullets = [
            "Soft penalties give a single smooth (T, m) surface with almost no density violations where the data is, "
            "which makes the Dupire formula usable. They do not improve the fit.",
            f"The soft networks underfit rather than overfit: train and test errors are close "
            f"({seed42['Penalized network']['train_iv_rmse']:.2f} vs {seed42['Penalized network']['test_iv_rmse']:.2f} "
            f"penalized, {seed42['Baseline MLP']['train_iv_rmse']:.2f} vs {seed42['Baseline MLP']['test_iv_rmse']:.2f} "
            "baseline, seed-42 models).",
            f"They still break the lower price bound on {p['viol_price_bound']['mean']:.0f}% of the quoted grid"
            + (f"; for the seed-42 penalized model, only at maturities up to {max_T:.2f} years." if max_T else "."),
            "The hard floor uses the same network, data and training; only the output changes, to a smoothed "
            "intrinsic value plus a positive network term. The lower bound then holds by construction, every quote "
            f"gets an implied vol, and the common-quote error falls from {p['test_iv_rmse']['mean']:.2f} to "
            f"{h['test_iv_rmse']['mean']:.2f}. That suggests the soft networks' underfit came from having to learn the "
            "intrinsic-value kink, not from network size.",
            "Its cost is a distorted density at the forward (Slice explorer, Local volatility tabs).",
        ]
        prose("\n".join(f"- {x}" for x in bullets))

# ----------------------------------------------------------------------------- slice explorer
with tab_slice:
    st.subheader("One maturity at a time", anchor=False)
    if RESULTS:
        sh = RESULTS["models"]
        prose(
            f"The three seed-42 models. Drag the slider or press Play. On the {RESULTS['common_mask']['n_test']} common "
            f"test quotes their implied-vol error is {sh['Hard floor']['test_iv_rmse']:.2f} (hard floor), "
            f"{sh['Penalized network']['test_iv_rmse']:.2f} (penalized) and {sh['Baseline MLP']['test_iv_rmse']:.2f} "
            f"(baseline) vol points, against {sh['SVI']['test_iv_rmse']:.2f} for SVI."
        )
    wide = st.toggle(f"Wide strikes, m {WIDE_M_RANGE[0]}–{WIDE_M_RANGE[1]}",
                     help="Extend the strike range beyond the quotes. Out there the surface is pure extrapolation.")
    st.plotly_chart(slice_figure(*(WIDE_M_RANGE if wide else (M_LO, M_HI)), narrow=PHONE), width="stretch", config=PLOT_2D)
    prose(caption=True, text=
        "Market quotes appear on the 19 expiry dates, against curves at exactly that maturity. "
        "**The hard floor's density dips at the forward** (m ≈ e^((r−q)T), just above 1): its smoothed price floor "
        "puts a sharp bend there and the network has to cancel most of it, which it does imperfectly. The density "
        "stays positive, so there is no butterfly arbitrage, but the shape is wrong, and the Local volatility tab "
        "shows the matching ridge. Gaps in the implied-vol curves are prices with no implied vol."
    )
    with st.expander("Grid audit of the seed-42 models (one seed; the Results tab has five)"):
        for title, rng in (("Quoted strikes", (M_LO, M_HI)),
                           (f"Extended strikes, m {WIDE_M_RANGE[0]}–{WIDE_M_RANGE[1]}", WIDE_M_RANGE)):
            tbl = pd.DataFrame({NETS[k][0]: audit(k, *rng) for k in reversed(NETS)}).rename(index=CONSTRAINT_LABELS)
            st.markdown(f"**{title}**, % of a {GRID_N}×{GRID_N} grid")
            st.table(tbl.style.format("{:.2f}"))

# ----------------------------------------------------------------------------- local vol
with tab_dupire:
    st.subheader("Dupire local volatility", anchor=False)
    st.latex(r"\sigma_{\mathrm{loc}}^2(T, m) = \frac{2\left(\partial_T c + q\,c + (r - q)\, m\, \partial_m c\right)}"
             r"{m^2\, \partial_{mm} c}")
    if PHONE:  # one panel per row, a single colour bar on the right
        fig_d = make_subplots(rows=3, cols=1, vertical_spacing=0.08, subplot_titles=[v[0] for v in NETS.values()])
    else:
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
        ), *((col, 1) if PHONE else (1, col)))
    fig_d.update_xaxes(fixedrange=True, showgrid=False)
    fig_d.update_xaxes(title_text="m = K/S₀", row=3 if PHONE else None, col=None)
    fig_d.update_yaxes(fixedrange=True, showgrid=False)
    fig_d.update_yaxes(title_text="T (years)", row=2 if PHONE else 1, col=1)
    fig_d.update_annotations(font=dict(size=13, family=FONT))
    st.plotly_chart(style(fig_d, 860 if PHONE else 480), width="stretch", config=PLOT_2D)
    prose(caption=True, text=
        f"Blank cells are where local vol is undefined: the numerator is not positive (calendar arbitrage) or the "
        f"density is at or below 1e-6. They are masked, not clipped or smoothed. Defined on "
        + ", ".join(f"{stats[k][0]:.0%} ({NETS[k][0].lower()})" for k in NETS)
        + f" of the grid for T ≥ {DUPIRE_T_MIN}. The colour scale saturates at {SIGMA_COLOR_MAX:.0%}, which "
        + ", ".join(f"{stats[k][1]:.1%}" for k in NETS)
        + " of defined cells exceed. **The bright ridge in the hard-floor panel runs along the forward** "
        "(m ≈ e^((r−q)T)): its density dips there (Slice explorer), and Dupire divides by the density, so local vol "
        "spikes. The soft-penalty network gives the cleanest surface. Second derivatives are noisy where quotes are "
        "sparse."
    )

# ----------------------------------------------------------------------------- held-out errors
with tab_errors:
    st.subheader("Where each model misses", anchor=False)
    quotes, errs = heldout_errors()
    if PHONE:
        fig_e = make_subplots(rows=len(errs), cols=1, vertical_spacing=0.05, subplot_titles=list(errs))
    else:
        fig_e = make_subplots(rows=1, cols=len(errs), shared_yaxes=True, horizontal_spacing=0.025,
                              subplot_titles=list(errs))
    for col, (name, e) in enumerate(errs.items(), start=1):
        ok = np.isfinite(e)
        fig_e.add_trace(go.Scatter(
            x=quotes["moneyness"][ok], y=quotes["T"][ok], mode="markers", showlegend=False,
            marker=dict(size=6, color=e[ok], cmin=-5, cmax=5, line=dict(width=0),
                        colorscale=[[0, BASE_C], [0.5, "#EFEDE7"], [1, PINN_C]],
                        showscale=col == 1, colorbar=dict(title="model −<br>market<br>(vol pts)" if PHONE else "model − market<br>(vol pts)",
                                      thickness=12, len=0.9)),
            hovertemplate="m %{x:.3f}<br>T %{y:.2f} y<br>error %{marker.color:.2f} vol pts<extra></extra>",
        ), *((col, 1) if PHONE else (1, col)))
        if (~ok).any():
            fig_e.add_trace(go.Scatter(
                x=quotes["moneyness"][~ok], y=quotes["T"][~ok], mode="markers", showlegend=col == 2,
                name="No implied vol (price at or below intrinsic)",
                marker=dict(symbol="x-thin", size=6, line=dict(width=1, color=MUTED)), hoverinfo="skip",
            ), *((col, 1) if PHONE else (1, col)))
    fig_e.update_xaxes(fixedrange=True)
    fig_e.update_xaxes(title_text="m = K/S₀", row=len(errs) if PHONE else None, col=None)
    fig_e.update_yaxes(fixedrange=True, type="log", tickvals=[0.02, 0.05, 0.1, 0.25, 0.5, 1])
    fig_e.update_yaxes(title_text="T (years, log scale)", row=2 if PHONE else 1, col=1)
    fig_e.update_annotations(font=dict(size=13, family=FONT))
    style(fig_e, 1250 if PHONE else 500)
    fig_e.update_layout(margin=dict(b=90))  # room for the axis title plus the one-line legend pinned to the bottom
    st.plotly_chart(fig_e, width="stretch", config=PLOT_2D)
    prose(caption=True, text=
        f"The {len(quotes)} held-out quotes of the random split (seed {SPLIT_SEED}), coloured by implied-vol error of "
        "the seed-42 networks and of per-expiry SVI fitted on the training quotes. Blue: model too high, red: too "
        "low; the scale is clipped at ±5 vol points. Crosses are quotes where the model price is at or below "
        "intrinsic, so it has no implied vol; the price RMSE in the Results tab still counts them."
    )

# ----------------------------------------------------------------------------- method
with tab_method:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Model and training", anchor=False)
        st.markdown(
            "The approach follows physics-informed neural networks (Raissi et al., 2019): the network is trained on "
            "data plus a penalty for breaking known equations, evaluated with autograd at random collocation points "
            "where no data is needed. Here the known equations are the static no-arbitrage conditions on call "
            "prices, which are inequalities rather than a PDE.\n\n"
            f"An MLP with {NUM_LAYERS} hidden layers of {HIDDEN_DIM} units and Softplus activations, so second "
            "derivatives exist everywhere. Input (T, m), output the normalized call price c = C/S₀ with m = K/S₀. "
            "Loss: relative squared price error on the training quotes, plus squared hinge penalties on each "
            f"condition at {N_COLLOCATION:,} collocation points redrawn every epoch over the quoted (T, m) box. "
            f"Full-batch Adam, learning rate {LR:g} with cosine decay to {LR_MIN:g}, {EPOCHS:,} epochs. The baseline is "
            "the same network and seed without the penalties."
        )
        st.latex(r"\mathcal{L} = \mathcal{L}_{\mathrm{data}} + \sum_{k} \lambda_k \, \frac{1}{N}\sum_{i=1}^{N} "
                 r"\mathrm{ReLU}\big(-g_k(T_i, m_i)\big)^2")
        st.markdown(
            "Each $g_k$ is one condition written as $g_k \\ge 0$ (butterfly, calendar, the two bull-spread bounds, "
            f"the price bound) and $(T_i, m_i)$ are the $N = {N_COLLOCATION}$ collocation points. The hard-floor variant "
            "writes the price as a smoothed intrinsic value plus a non-negative network term, so the lower bound "
            "holds by construction; the other conditions stay penalties."
        )
        st.subheader("Data", anchor=False)
        st.markdown(
            f"SPY option chain from Yahoo Finance via yfinance, captured {SNAPSHOT:%d %B %Y} at {SNAPSHOT:%H:%M} UTC, "
            f"after the US close. Expiries from {DAYS[0]:.0f} to {DAYS[1]:.0f} days, strikes from {M_RANGE[0]:.0%} to "
            f"{M_RANGE[1]:.0%} of spot. Quotes need a bid, an ask above it, open interest of at least "
            f"{MIN_OPEN_INTEREST} and a spread of at most {MAX_REL_SPREAD:.0%} of mid. Calls are used above spot; puts "
            "below spot are converted to calls with put-call parity. Prices are bid-ask mids divided by spot."
        )
    with right:
        st.subheader("Limitations", anchor=False)
        st.markdown(
            "- **American exercise.** SPY options are American; put-call parity and Dupire assume European "
            "exercise. The early-exercise premium biases the converted puts. Not corrected.\n"
            "- **Soft constraints.** Penalties reduce violations where collocation points land. They guarantee "
            "nothing, and outside the quoted strikes violations return.\n"
            "- **Hard-floor density.** The hard floor's density dips at the forward, so its local vol has a ridge "
            "there. A wider floor makes the dip deeper, not shallower: any floor that stays below the quotes is more "
            "sharply curved than the market, and the network has to cancel the difference.\n"
            "- **Hyperparameters.** Penalty weights, epochs, learning rate and network size were set by hand during "
            "development, with no separate validation split, so they may be tuned to this snapshot.\n"
            "- **Accuracy.** Over every test quote, per-expiry SVI is still more than twice as accurate as the hard "
            "floor; the gap is in the short maturities.\n"
            "- **One snapshot.** One day, flat r and q, after-hours quotes, no bid-ask-aware loss.\n"
            f"- **Local vol is fragile.** It divides by a second derivative. Nodes are masked where it is undefined, "
            f"and maturities below {DUPIRE_T_MIN:.2f} years are left out."
        )
        st.subheader("What I'd do next", anchor=False)
        st.markdown(
            "- Replace the hard floor's fixed shape with a floor taken from a no-arbitrage parametric surface "
            "(for example an SVI fit), so the network corrects a realistic density instead of cancelling an "
            "artificial bend.\n"
            "- Fit inside the bid-ask spread instead of to the mid, which also gives an honest error scale.\n"
            "- Remove the early-exercise premium from the puts (de-Americanize) before the parity conversion."
        )
        st.subheader("Checks", anchor=False)
        sanity = (f"recovers {SANITY['input_vol']:.0%} with a maximum error of {sci(SANITY['max_abs_error'])}"
                  if SANITY else "checks the recovered vol (run it to write results/sanity_test.json)")
        st.markdown(
            "`python -m scripts.sanity_test` feeds an exact Black-Scholes surface (σ = 20%) through the same autograd "
            f"and local-vol code used here and {sanity}. It tests the formula, not a trained network. "
            "`python -m pytest` runs the unit tests."
        )
