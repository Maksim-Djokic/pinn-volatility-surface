import os
import datetime
import numpy as np
import pandas as pd
import yfinance as yf

def fetch_and_clean_options(r=0.043, q=0.012):
    # 1. Resilient Spot Price Fetcher
    S0 = None
    try:
        # Method A: Direct bulk download (safest against rate limits)
        df_dl = yf.download("SPY", period="5d", progress=False)
        if isinstance(df_dl.columns, pd.MultiIndex):
            S0 = float(df_dl["Close"]["SPY"].iloc[-1])
        else:
            S0 = float(df_dl["Close"].iloc[-1])
    except Exception:
        try:
            # Method B: Standard history
            ticker = yf.Ticker("SPY")
            S0 = float(ticker.history(period="1d")["Close"].iloc[-1])
        except Exception:
            try:
                # Method C: Info dictionary fallback
                ticker = yf.Ticker("SPY")
                S0 = float(ticker.info.get('currentPrice', ticker.info.get('regularMarketPrice')))
            except Exception:
                pass

    if S0 is None or np.isnan(S0):
        raise RuntimeError("CRITICAL: Yahoo Finance API is completely blocking the request. Ensure you upgraded yfinance: pip install --upgrade yfinance")
        
    print(f"Successfully retrieved SPY Spot Price: ${S0:.2f}")
    
    # 2. Options Chain Fetcher
    ticker = yf.Ticker("SPY")
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    records = []
    
    for exp_str in ticker.options:
        exp_date = datetime.datetime.strptime(exp_str, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
        T = (exp_date - now_utc).total_seconds() / (365.25 * 86400.0)
        
        if not (0.02 <= T <= 1.5):
            continue
            
        chain = ticker.option_chain(exp_str)
        
        for opt_type, df in [("call", chain.calls), ("put", chain.puts)]:
            if df is None or df.empty:
                continue
            for _, row in df.iterrows():
                K = float(row["strike"])
                m = K / S0
                
                if not (0.8 <= m <= 1.2):
                    continue
                    
                bid, ask = float(row.get("bid", 0.0)), float(row.get("ask", 0.0))
                oi = float(row.get("openInterest", 0.0))
                
                if bid > 0 and ask > bid and oi >= 10:
                    mid = 0.5 * (bid + ask)
                    spread_rel = (ask - bid) / mid
                    
                    if spread_rel <= 0.25:
                        record_base = {
                            "snapshot_time": now_utc.isoformat(),
                            "spot": S0, "T": T, "K": K, "moneyness": m,
                        }
                        if opt_type == "call" and m >= 1.0:
                            record_base.update({"normalized_price": mid / S0, "type": "call_otm"})
                            records.append(record_base)
                        elif opt_type == "put" and m < 1.0:
                            # Put-Call Parity conversion
                            c_syn = (mid / S0) + np.exp(-q * T) - m * np.exp(-r * T)
                            record_base.update({"normalized_price": c_syn, "type": "put_parity"})
                            records.append(record_base)

    df = pd.DataFrame(records)
    if len(df) < 300:
        raise ValueError(f"Only {len(df)} quotes remaining. Minimum 300 required.")
        
    os.makedirs("data/options_cache", exist_ok=True)
    df.to_csv("data/options_cache/spy_cleaned.csv", index=False)
    print(f"Data saved. Total valid OTM quotes: {len(df)}")
    return df

if __name__ == "__main__":
    fetch_and_clean_options()