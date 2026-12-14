import os, time, requests
import pandas as pd
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
BASE_NSE = "https://www.nseindia." + "com"
OC_URL = BASE_NSE + "/api/option-chain-indices?symbol=NIFTY"
STRIKE_RANGE = 15  # ATM-க்கு மேலே 15 மற்றும் கீழே 15 Strikes (மொத்தம் 31 Strikes)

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

def fetch_and_save(s, timestamp_str, file_path):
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

            nearest_exp = expiry_dates[0]
            all_data = [item for item in records.get("data", []) if item.get("expiryDate") == nearest_exp]
            
            # ATM Strike கண்டறிதல் (50-ன் மடங்குகளில்)
            atm = round(spot / 50) * 50
            min_strike = atm - (STRIKE_RANGE * 50)
            max_strike = atm + (STRIKE_RANGE * 50)

            rows = []
            for item in all_data:
                strike = item.get("strikePrice", 0)
                if min_strike <= strike <= max_strike:
                    ce = item.get("CE", {})
                    pe = item.get("PE", {})
                    rows.append({
                        "Timestamp": timestamp_str,
                        "Expiry": nearest_exp,
                        "Spot": spot,
                        "ATM": atm,
                        "Strike": strike,
                        "CE_OI": ce.get("openInterest", 0),
                        "CE_Chg_OI": ce.get("changeinOpenInterest", 0),
                        "CE_Vol": ce.get("totalTradedVolume", 0),
                        "CE_IV": ce.get("impliedVolatility", 0),
                        "CE_LTP": ce.get("lastPrice", 0),
                        "PE_LTP": pe.get("lastPrice", 0),
                        "PE_IV": pe.get("impliedVolatility", 0),
                        "PE_Vol": pe.get("totalTradedVolume", 0),
                        "PE_Chg_OI": pe.get("changeinOpenInterest", 0),
                        "PE_OI": pe.get("openInterest", 0)
                    })

            if rows:
                df = pd.DataFrame(rows).sort_values("Strike")
                write_header = not os.path.exists(file_path)
                df.to_csv(file_path, mode="a", header=write_header, index=False)
                print(f"[{timestamp_str}] Saved {len(df)} strikes | Spot: {spot} | Exp: {nearest_exp}")
                return s
        except Exception as e:
            print(f"Attempt {attempt+1} error:", e)
            time.sleep(3)
            s = get_session()
    return s

def main():
    os.makedirs("option_chain_data", exist_ok=True)
    now = datetime.now(IST)
    today_str = now.strftime("%Y-%m-%d")
    file_path = f"option_chain_data/nifty_oc_{today_str}.csv"

    market_start = now.replace(hour=9, minute=15, second=0, microsecond=0)
    market_end = now.replace(hour=15, minute=32, second=0, microsecond=0)

    # 9:15 AM-க்கு முன் தொடங்கினால் 9:15 வரை காத்திருக்கும்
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

        # 5-நிமிட இடைவெளியில் துல்லியமாக இயங்க (எ.கா: 09:15, 09:20, 09:25)
        if curr.minute % 5 == 0:
            ts_str = curr.strftime("%Y-%m-%d %H:%M:00")
            sess = fetch_and_save(sess, ts_str, file_path)
            time.sleep(65)  # அடுத்த நிமிடம் வரை காத்திருக்கவும்
        else:
            time.sleep(10)

if __name__ == "__main__":
    main()
