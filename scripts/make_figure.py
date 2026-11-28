"""README figure: Dupire local vol of the three shipped seed-42 networks, side by side.

Usage (from the repo root):
    python -m scripts.make_figure      # writes docs/local_vol.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CSV_PATH, MODEL_DIR, ROOT  # noqa: E402
from src.surface import derivatives, grid, load_model, local_vol  # noqa: E402

T_MIN, N, VMAX = 0.10, 120, 0.6
PAPER, INK, MUTED, BLANK = "#FBFAF7", "#1B1F24", "#6B7078", "#E9E6DF"
OUT = ROOT / "docs" / "local_vol.png"


def main():
    df = pd.read_csv(CSV_PATH)
    T_mesh, m_mesh = grid(T_MIN, df["T"].max(), df["moneyness"].min(), df["moneyness"].max(), N)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["IBM Plex Sans", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#C9C5BC",
        "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": PAPER, "axes.facecolor": BLANK,
    })
    cmap = plt.get_cmap("cividis").copy()
    cmap.set_bad(BLANK)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, constrained_layout=True)
    panels = (("pinn_hard", "Hard price floor"), ("pinn", "Soft penalties"), ("baseline", "No penalties"))
    for ax, (name, title) in zip(axes, panels):
        model = load_model(MODEL_DIR / f"{name}_spy_surface.pth")
        sig = local_vol(m_mesh.ravel(), *derivatives(model, T_mesh, m_mesh)).reshape(N, N)
        im = ax.pcolormesh(m_mesh, T_mesh, np.ma.masked_invalid(sig), cmap=cmap, vmin=0, vmax=VMAX, shading="auto")
        ax.set_title(f"{title}: defined on {np.isfinite(sig).mean():.0%}", loc="left", fontsize=10.5)
        ax.set_xlabel("Moneyness m = K / S₀")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Maturity T (years)")
    axes[2].text(0.85, 0.75, "undefined:\nnegative density", color=MUTED, fontsize=9, ha="center")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02, format=lambda v, _: f"{v:.0%}")
    cb.set_label("Dupire local vol (saturates at 60%)")
    cb.outline.set_visible(False)

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=160)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
