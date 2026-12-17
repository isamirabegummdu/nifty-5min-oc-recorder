import os
import time
import pyotp
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime, timezone, timedelta

IST = timezone(timedelta(hours=5, minutes=30))
BASE_URL = "https://" + "apiconnect.angelone.in"
SCRIP_URL = "https://" + "margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"

def now_ist():
    return datetime.now(IST)

def is_market_open(dt):
    if dt.weekday() >= 5:
        return False
    mins = dt.hour * 60 + dt.minute
    return (9 * 60 + 10) <= mins <= (15 * 60 + 32)

def angel_login():
    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_id = os.environ["ANGEL_CLIENT_ID"].strip()
    mpin = os.environ["ANGEL_MPIN"].strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip()

    totp = pyotp.TOTP(totp_secret).now()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-UserType": "USER",
        "X-SourceID": "WEB",
        "X-ClientLocalIP": "127.0.0.1",
        "X-ClientPublicIP": "127.0.0.1",
        "X-MACAddress": "00:00:00:00:00:00",
        "X-PrivateKey": api_key
    }
    payload = {
        "clientcode": client_id,
        "password": mpin,
        "totp": totp
    }
    res = requests.post(f"{BASE_URL}/rest/auth/angelbroking/user/v1/loginByPassword", json=payload, headers=headers, timeout=20).json()
    if not res.get("status"):
        raise RuntimeError(f"Angel One Login Failed: {res}")
    jwt_token = res["data"]["jwtToken"]
    headers["Authorization"] = f"Bearer {jwt_token}"
    return headers

def get_nifty_expiry_and_tokens():
    res = requests.get(SCRIP_URL, timeout=30).json()
    df_m = pd.DataFrame(res)
    df_n = df_m[(df_m["name"] == "NIFTY") & (df_m["instrumenttype"] == "OPTIDX")].copy()
    df_n["exp_dt"] = pd.to_datetime(df_n["expiry"], format="%d%b%Y", errors="coerce")
    today_date = pd.Timestamp(now_ist().date())
    future_exps = sorted(df_n[df_n["exp_dt"] >= today_date]["exp_dt"].unique())
    nearest_exp = future_exps[0]
    exp_str = nearest_exp.strftime("%d%b%Y").upper()
    df_curr = df_n[df_n["exp_dt"] == nearest_exp].copy()
    df_curr["strike_num"] = df_curr["strike"].astype(float) / 100.0
    return exp_str, df_curr

def get_nifty_spot(headers):
    # 1. Try Angel One Market Quote API first
    try:
        spot_payload = {"mode": "LTP", "exchangeTokens": {"NSE": ["99926000"]}}
        spot_res = requests.post(f"{BASE_URL}/rest/secure/angelbroking/market/v1/quote/", json=spot_payload, headers=headers, timeout=10).json()
        if isinstance(spot_res.get("data"), dict) and spot_res["data"].get("fetched"):
            return float(spot_res["data"]["fetched"][0]["ltp"])
    except Exception:
        pass
    # 2. Reliable Fallback via Yahoo Finance (^NSEI)
    hist = yf.Ticker("^NSEI").history(period="1d", interval="1m")
    return round(float(hist["Close"].iloc[-1]), 2)

def record_snapshot(headers, exp_str, df_tokens):
    ts = now_ist()
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")

    spot = get_nifty_spot(headers)
    atm = round(spot / 50) * 50

    # 2. Option Greek & IV API
    gk_payload = {"name": "NIFTY", "expirydate": exp_str}
    greek_res = requests.post(f"{BASE_URL}/rest/secure/angelbroking/marketData/v1/optionGreek", json=gk_payload, headers=headers, timeout=15).json()
    greek_map = {}
    if isinstance(greek_res.get("data"), list):
        for g in greek_res["data"]:
            key = (float(g["strikePrice"]), g["optionType"].upper())
            greek_map[key] = g
    else:
        print("Greek API response:", greek_res)

    # 3. Live Market Data (LTP, OI, Net Chg OI, Volume) for ATM +/- 500 Strikes
    sub = df_tokens[(df_tokens["strike_num"] >= atm - 500) & (df_tokens["strike_num"] <= atm + 500)].copy()
    sub["opt_type"] = sub["symbol"].str[-2:]
    nfo_tokens = sub["token"].tolist()

    market_map = {}
    for i in range(0, len(nfo_tokens), 50):
        batch = nfo_tokens[i:i+50]
        md_payload = {"mode": "FULL", "exchangeTokens": {"NFO": batch}}
        md_res = requests.post(f"{BASE_URL}/rest/secure/angelbroking/market/v1/quote/", json=md_payload, headers=headers, timeout=15).json()
        if isinstance(md_res.get("data"), dict) and md_res["data"].get("fetched"):
            for item in md_res["data"]["fetched"]:
                market_map[str(item["symbolToken"])] = item
        else:
            print("Quote API response:", md_res)
        time.sleep(0.35)

    rows = []
    for _, r in sub.iterrows():
        tok = str(r["token"])
        st = float(r["strike_num"])
        otype = r["opt_type"]
        md = market_map.get(tok, {})
        gk = greek_map.get((st, otype), {})

        rows.append({
            "timestamp": ts_str,
            "expiry": exp_str,
            "spot": spot,
            "strike": st,
            "option_type": otype,
            "symbol": r["symbol"],
            "ltp": md.get("ltp", 0),
            "volume": md.get("tradeVolume", 0),
            "oi": md.get("opnInterest", 0),
            "net_chg_oi": md.get("netChangeOpnInterest", 0),
            "iv": gk.get("impliedVolatility", 0),
            "delta": gk.get("delta", 0),
            "gamma": gk.get("gamma", 0),
            "theta": gk.get("theta", 0),
            "vega": gk.get("vega", 0),
        })

    if rows:
        df_out = pd.DataFrame(rows).sort_values(["strike", "option_type"])
        os.makedirs("option_chain_data", exist_ok=True)
        fpath = f"option_chain_data/nifty_oc_{ts.strftime('%Y-%m-%d')}.csv"
        df_out.to_csv(fpath, mode="a", header=(not os.path.exists(fpath)), index=False)
        print(f"[{ts_str}] Angel One Saved {len(df_out)} rows | Spot: {spot} | Expiry: {exp_str}")

def main():
    headers = angel_login()
    exp_str, df_tokens = get_nifty_expiry_and_tokens()
    print(f"Angel One Connected (apiconnect) | Active Expiry: {exp_str}")

    if not is_market_open(now_ist()):
        print("Outside market hours — running single test snapshot...")
        record_snapshot(headers, exp_str, df_tokens)
        return

    last_slot = None
    while is_market_open(now_ist()):
        dt = now_ist()
        if dt.minute % 5 == 0:
            slot = dt.strftime("%Y-%m-%d %H:%M")
            if slot != last_slot:
                try:
                    record_snapshot(headers, exp_str, df_tokens)
                    last_slot = slot
                except Exception as e:
                    print("Snapshot error:", e)
                    time.sleep(3)
                    headers = angel_login()
        time.sleep(10)

if __name__ == "__main__":
    main()
