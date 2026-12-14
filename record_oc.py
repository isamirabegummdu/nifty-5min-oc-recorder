import os, time, math, requests
import numpy as np
import pandas as pd
from scipy.stats import norm
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
BASE_NSE = "https://www.nseindia." + "com"
OC_URL = BASE_NSE + "/api/option-chain-indices?symbol=NIFTY"
VIX_URL = BASE_NSE + "/api/allIndices"
STRIKE_RANGE = 15  # ATM ± 15 Strikes
RISK_FREE_RATE = 0.068  # ~6.8% India 10Y G-Sec

def get_session():
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": BASE_NSE + "/option-chain"
    })
    try:
        s.get(BASE_NSE, timeout=15)
        time.sleep(2)
        s.get(BASE_NSE + "/option-chain", timeout=15)
        time.sleep(1)
    except Exception as e:
        print("Session warning:", e)
    return s

# 100% துல்லியமான BSM Greeks கணக்கீடு (European Options - Nifty)
def calc_bsm_greeks(S, K, T, r, iv_pct, opt_type="CE"):
    try:
        sigma = float(iv_pct) / 100.0
        if sigma <= 0.001 or T <= 0.00001 or S <= 0 or K <= 0:
            return 0.0, 0.0, 0.0, 0.0
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        pdf_d1 = norm.pdf(d1)

        gamma = pdf_d1 / (S * sigma * math.sqrt(T))
        vega = (S * pdf_d1 * math.sqrt(T)) / 100.0  # 1% IV மாற்றத்திற்கான விலை மாற்றம்

        if opt_type == "CE":
            delta = norm.cdf(d1)
            theta = (-(S * pdf_d1 * sigma) / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * norm.cdf(d2)) / 365.0
        else:
            delta = norm.cdf(d1) - 1.0
            theta = (-(S * pdf_d1 * sigma) / (2 * math.sqrt(T)) + r * K * math.exp(-r * T) * norm.cdf(-d2)) / 365.0

        return round(delta, 4), round(gamma, 6), round(theta, 2), round(vega, 2)
    except Exception:
        return 0.0, 0.0, 0.0, 0.0

# மாதத்தின் கடைசி வியாழன்/செவ்வாய் (Monthly Expiry) கண்டறிதல்
def get_target_expiries(expiry_list):
    if not expiry_list:
        return []
    weekly_exp = expiry_list[0]
    monthly_exp = weekly_exp
    first_month = expiry_list[0].split("-")[1]
    for exp in expiry_list:
        if exp.split("-")[1] == first_month:
            monthly_exp = exp
        else:
            break
    return [weekly_exp] if weekly_exp == monthly_exp else [weekly_exp, monthly_exp]

def get_live_vix(s):
    try:
        r = s.get(VIX_URL, timeout=10)
        if r.status_code == 200:
            for idx in r.json().get("data", []):
                if idx.get("index") == "INDIA VIX":
                    return float(idx.get("last", 0))
    except Exception:
        pass
    return 0.0

prev_iv_map = {}

def fetch_and_save(s, curr_dt, file_path):
    global prev_iv_map
    timestamp_str = curr_dt.strftime("%Y-%m-%d %H:%M:00")
    for attempt in range(3):
        try:
            r = s.get(OC_URL, timeout=15)
            if r.status_code != 200:
                s = get_session()
                continue
            data = r.json()
            records = data.get("records", {})
            spot = float(records.get("underlyingValue", 0))
            expiry_dates = records.get("expiryDates", [])
            if not expiry_dates or spot == 0:
                continue

            vix_val = get_live_vix(s)
            target_exps = get_target_expiries(expiry_dates)
            atm = round(spot / 50) * 50
            min_strike = atm - (STRIKE_RANGE * 50)
            max_strike = atm + (STRIKE_RANGE * 50)

            rows = []
            for exp_idx, exp_str in enumerate(target_exps):
                exp_type = "Weekly" if exp_idx == 0 else "Monthly"
                exp_dt = datetime.strptime(exp_str, "%d-%b-%Y").replace(hour=15, minute=30, tzinfo=IST)
                rem_minutes = max((exp_dt - curr_dt).total_seconds() / 60.0, 1.0)
                T_years = rem_minutes / 525600.0

                exp_data = [item for item in records.get("data", []) if item.get("expiryDate") == exp_str]
                for item in exp_data:
                    strike = item.get("strikePrice", 0)
                    if min_strike <= strike <= max_strike:
                        ce = item.get("CE", {})
                        pe = item.get("PE", {})
                        ce_iv = float(ce.get("impliedVolatility", 0))
                        pe_iv = float(pe.get("impliedVolatility", 0))

                        # IV Crush / Change கணக்கீடு (முந்தைய 5-நிமிட IV-உடன் ஒப்பீடு)
                        key = f"{exp_str}_{strike}"
                        prev_ce_iv, prev_pe_iv = prev_iv_map.get(key, (ce_iv, pe_iv))
                        ce_iv_chg = round(ce_iv - prev_ce_iv, 2) if prev_ce_iv > 0 else 0.0
                        pe_iv_chg = round(pe_iv - prev_pe_iv, 2) if prev_pe_iv > 0 else 0.0
                        prev_iv_map[key] = (ce_iv, pe_iv)

                        ce_d, ce_g, ce_t, ce_v = calc_bsm_greeks(spot, strike, T_years, RISK_FREE_RATE, ce_iv, "CE")
                        pe_d, pe_g, pe_t, pe_v = calc_bsm_greeks(spot, strike, T_years, RISK_FREE_RATE, pe_iv, "PE")

                        rows.append({
                            "Timestamp": timestamp_str,
                            "Exp_Type": exp_type,
                            "Expiry": exp_str,
                            "Spot": spot,
                            "VIX": vix_val,
                            "ATM": atm,
                            "Strike": strike,
                            "CE_OI": ce.get("openInterest", 0),
                            "CE_Chg_OI": ce.get("changeinOpenInterest", 0),
                            "CE_Vol": ce.get("totalTradedVolume", 0),
                            "CE_IV": ce_iv,
                            "CE_IV_Chg": ce_iv_chg,
                            "CE_LTP": ce.get("lastPrice", 0),
                            "CE_Delta": ce_d,
                            "CE_Gamma": ce_g,
                            "CE_Theta": ce_t,
                            "CE_Vega": ce_v,
                            "PE_LTP": pe.get("lastPrice", 0),
                            "PE_IV": pe_iv,
                            "PE_IV_Chg": pe_iv_chg,
                            "PE_Delta": pe_d,
                            "PE_Gamma": pe_g,
                            "PE_Theta": pe_t,
                            "PE_Vega": pe_v,
                            "PE_Vol": pe.get("totalTradedVolume", 0),
                            "PE_Chg_OI": pe.get("changeinOpenInterest", 0),
                            "PE_OI": pe.get("openInterest", 0)
                        })

            if rows:
                df = pd.DataFrame(rows).sort_values(["Exp_Type", "Strike"], ascending=[False, True])
                write_header = not os.path.exists(file_path)
                df.to_csv(file_path, mode="a", header=write_header, index=False)
                print(f"[{timestamp_str}] Saved {len(df)} rows | Spot: {spot} | VIX: {vix_val}")
                return s
        except Exception as e:
            print(f"Attempt {attempt+1} error:", e)
            time.sleep(3)
            s = get_session()
    return s

def main():
    os.makedirs("option_chain_data", exist_ok=True)
    now = datetime.now(IST)
    file_path = f"option_chain_data/nifty_oc_{now.strftime('%Y-%m-%d')}.csv"

    market_start = now.replace(hour=9, minute=15, second=0, microsecond=0)
    market_end = now.replace(hour=15, minute=32, second=0, microsecond=0)

    if now < market_start:
        wait_sec = (market_start - now).total_seconds()
        print(f"Waiting {int(wait_sec)}s for market open (09:15 IST)...")
        time.sleep(wait_sec)

    sess = get_session()

    while True:
        curr = datetime.now(IST)
        if curr > market_end:
            print("Market closed (15:30 IST). Stopping recorder.")
            break

        if curr.minute % 5 == 0:
            sess = fetch_and_save(sess, curr, file_path)
            time.sleep(65)
        else:
            time.sleep(10)

if __name__ == "__main__":
    main()
