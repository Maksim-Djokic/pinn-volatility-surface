"""Download the SPY option chain from Yahoo Finance and keep liquid out-of-the-money quotes.

Usage (from the repo root):
    python -m src.data_loader

This OVERWRITES data/options_cache/spy_cleaned.csv with a new live snapshot. Every result in
the README was produced on the committed snapshot, so a new one changes all of them.
"""
import datetime

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import CSV_PATH, Q_DIV, R_RATE

T_RANGE = (0.02, 1.5)   # years to expiry
M_RANGE = (0.8, 1.2)    # strike / spot
MIN_OPEN_INTEREST = 10
MAX_REL_SPREAD = 0.25   # (ask - bid) / mid
MIN_QUOTES = 300


def spot_price() -> float:
    """Last SPY close. Tries the bulk download first, then the ticker history."""
    try:
        close = yf.download("SPY", period="5d", progress=False)["Close"]
        close = close["SPY"] if isinstance(close, pd.DataFrame) else close
        return float(close.dropna().iloc[-1])
    except (KeyError, IndexError):
        pass
    hist = yf.Ticker("SPY").history(period="5d")
    if hist.empty:
        raise RuntimeError("Yahoo Finance returned no SPY price. Try again later or upgrade yfinance.")
    return float(hist["Close"].dropna().iloc[-1])


def fetch_and_clean_options(r: float = R_RATE, q: float = Q_DIV) -> pd.DataFrame:
    s0 = spot_price()
    print(f"SPY spot: ${s0:.2f}")
    ticker = yf.Ticker("SPY")
    now = datetime.datetime.now(datetime.timezone.utc)
    records = []

    for exp_str in ticker.options:
        expiry = datetime.datetime.strptime(exp_str, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
        T = (expiry - now).total_seconds() / (365.25 * 86400.0)
        if not T_RANGE[0] <= T <= T_RANGE[1]:
            continue
        chain = ticker.option_chain(exp_str)

        for opt_type, opts in (("call", chain.calls), ("put", chain.puts)):
            for _, row in opts.iterrows():
                K = float(row["strike"])
                m = K / s0
                bid, ask = float(row.get("bid") or 0.0), float(row.get("ask") or 0.0)
                oi = float(row.get("openInterest") or 0.0)
                if not (M_RANGE[0] <= m <= M_RANGE[1] and bid > 0 and ask > bid and oi >= MIN_OPEN_INTEREST):
                    continue
                mid = 0.5 * (bid + ask)
                if (ask - bid) / mid > MAX_REL_SPREAD:
                    continue

                record = {"snapshot_time": now.isoformat(), "spot": s0, "T": T, "K": K, "moneyness": m}
                if opt_type == "call" and m >= 1.0:  # out-of-the-money call, used as is
                    records.append({**record, "normalized_price": mid / s0, "type": "call_otm"})
                elif opt_type == "put" and m < 1.0:  # out-of-the-money put, converted with put-call parity
                    c = mid / s0 + np.exp(-q * T) - m * np.exp(-r * T)
                    records.append({**record, "normalized_price": c, "type": "put_parity"})

    df = pd.DataFrame(records)
    if len(df) < MIN_QUOTES:
        raise ValueError(f"Only {len(df)} quotes passed the filters; at least {MIN_QUOTES} are needed.")
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    print(f"Saved {len(df)} quotes to {CSV_PATH}")
    return df


if __name__ == "__main__":
    fetch_and_clean_options()
