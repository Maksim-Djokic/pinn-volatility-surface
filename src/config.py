"""Every setting shared by training, evaluation and the app, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "options_cache" / "spy_cleaned.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Flat rates for the whole snapshot, entered by hand (not fetched with the data).
R_RATE = 0.043  # risk-free rate, 3-month US Treasury yield
Q_DIV = 0.012   # S&P 500 continuous dividend yield

# Training. Set by hand during development; there is no separate validation split (see README).
LAMBDAS = {"fly": 10.0, "cal": 2.0, "bull": 1.0, "bounds": 10.0}  # penalty weights
EPOCHS = 4000          # full-batch Adam steps
LR = 3e-3              # initial learning rate, cosine decay to LR_MIN
LR_MIN = 1e-5
N_COLLOCATION = 2000   # random (T, m) points per epoch where the penalties are evaluated
HIDDEN_DIM, NUM_LAYERS = 64, 4

# Random 80/20 split of quotes. Fixed, so every model is scored on the same test quotes.
SPLIT_FRAC = 0.80
SPLIT_SEED = 42

# Arbitrage audit: N x N grid, a node violates a constraint if its residual is below -TOL.
GRID_N = 100
TOL = 1e-6
WIDE_M_RANGE = (0.6, 1.5)  # extended moneyness range, used for wide collocation and extrapolation audits
ATM_BAND = 0.05            # |m - 1| <= 5% counts as at the money
