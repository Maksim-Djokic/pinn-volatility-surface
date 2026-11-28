"""Run from the repo root: python -m src.data_loader (pulls a NEW live SPY snapshot and overwrites the CSV)."""
import datetime
import os
import numpy as np
import pandas as pd
import yfinance as yf


def _fetch_spot_price() -> float:
    try:
        df_dl = yf.download("SPY", period="5d", progress=False)
        if df_dl is not None and not df_dl.empty:
            if isinstance(df_dl.columns, pd.MultiIndex):
                return float(df_dl["Close"]["SPY"].dropna().iloc[-1])
            return float(df_dl["Close"].dropna().iloc[-1])
    except Exception:
        pass

    try:
        ticker = yf.Ticker("SPY")
        hist = ticker.history(period="1d")
        if hist is not None and not hist.empty:
            return float(hist["Close"].dropna().iloc[-1])
    except Exception:
        pass

    try:
        ticker = yf.Ticker("SPY")
        info = ticker.info or {}
        val = info.get("currentPrice", info.get("regularMarketPrice"))
        if val is not None:
            return float(val)
    except Exception:
        pass

    raise RuntimeError("Failed to retrieve SPY spot price from yfinance.")


def fetch_and_clean_options(r: float = 0.043, q: float = 0.012) -> pd.DataFrame:
    s0 = _fetch_spot_price()
    if np.isnan(s0) or s0 <= 0:
        raise RuntimeError(f"Invalid SPY spot price retrieved: {s0}")

    print(f"Successfully retrieved SPY Spot Price: ${s0:.2f}")

    ticker = yf.Ticker("SPY")
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    records = []

    for exp_str in ticker.options:
        exp_date = datetime.datetime.strptime(exp_str, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
        t_years = (exp_date - now_utc).total_seconds() / (365.25 * 86400.0)

        if not (0.02 <= t_years <= 1.5):
            continue

        chain = ticker.option_chain(exp_str)

        for opt_type, opt_df in [("call", chain.calls), ("put", chain.puts)]:
            if opt_df is None or opt_df.empty:
                continue

            for _, row in opt_df.iterrows():
                strike = float(row["strike"])
                moneyness = strike / s0

                if not (0.8 <= moneyness <= 1.2):
                    continue

                bid = float(row.get("bid", 0.0) or 0.0)
                ask = float(row.get("ask", 0.0) or 0.0)
                oi = float(row.get("openInterest", 0.0) or 0.0)

                if bid > 0.0 and ask > bid and oi >= 10.0:
                    mid = 0.5 * (bid + ask)
                    rel_spread = (ask - bid) / mid

                    if rel_spread <= 0.25:
                        base = {
                            "snapshot_time": now_utc.isoformat(),
                            "spot": s0,
                            "T": t_years,
                            "K": strike,
                            "moneyness": moneyness,
                            "bid_norm": bid / s0,
                            "ask_norm": ask / s0,
                        }
                        if opt_type == "call" and moneyness >= 1.0:
                            base.update({"normalized_price": mid / s0, "type": "call_otm"})
                            records.append(base)
                        elif opt_type == "put" and moneyness < 1.0:
                            c_synth = (mid / s0) + np.exp(-q * t_years) - moneyness * np.exp(-r * t_years)
                            base.update({"normalized_price": c_synth, "type": "put_parity"})
                            records.append(base)

    df = pd.DataFrame(records)
    if len(df) < 300:
        raise ValueError(f"Only {len(df)} quotes remaining. Minimum 300 required.")

    os.makedirs("data/options_cache", exist_ok=True)
    out_path = "data/options_cache/spy_cleaned.csv"
    df.to_csv(out_path, index=False)
    print(f"Data saved to {out_path}. Total valid OTM/parity quotes: {len(df)}")
    return df


if __name__ == "__main__":
    fetch_and_clean_options()
