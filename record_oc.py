import os, time, math, requests
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
BASE_NSE = "https://www.nseindia." + "com"
OC_URL = BASE_NSE + "/api/option-chain-indices?symbol=NIFTY"
VIX_URL = BASE_NSE + "/api/allIndices"
STRIKE_RANGE = 15
RISK_FREE_RATE = 0.068

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

def send_tg(msg):
    tok = TG_TOKEN.strip()
    if not tok:
        return
    base = "https://api.telegram." + f"org/bot{tok}"
    chat_ids = [c.strip() for c in TG_CHAT_ID.split(",") if c.strip()]
    for cid in chat_ids:
        try:
            r = requests.post(f"{base}/sendMessage", json={"chat_id": cid, "text": msg, "parse_mode": "HTML"}, timeout=10).json()
            print(f"TG send ({cid}):", r.get("ok"), r.get("description", ""))
        except Exception as e:
            print(f"TG error ({cid}):", e)

def get_sess():
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "*/*", "Referer": BASE_NSE + "/option-chain"})
    try:
        s.get(BASE_NSE, timeout=15)
        time.sleep(2)
        s.get(BASE_NSE + "/option-chain", timeout=15)
    except Exception:
        pass
    return s

def bsm_greeks(S, K, T, r, iv, otype="CE"):
    try:
        sig = float(iv) / 100.0
        if sig <= 0.001 or T <= 0.00001 or S <= 0 or K <= 0: return 0.0, 0.0, 0.0, 0.0
        d1 = (math.log(S / K) + (r + 0.5 * sig ** 2) * T) / (sig * math.sqrt(T))
        d2 = d1 - sig * math.sqrt(T)
        pdf = norm.pdf(d1)
        g = pdf / (S * sig * math.sqrt(T))
        v = (S * pdf * math.sqrt(T)) / 100.0
        if otype == "CE":
            d = norm.cdf(d1)
            t = (-(S * pdf * sig) / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * norm.cdf(d2)) / 365.0
        else:
            d = norm.cdf(d1) - 1.0
            t = (-(S * pdf * sig) / (2 * math.sqrt(T)) + r * K * math.exp(-r * T) * norm.cdf(-d2)) / 365.0
        return round(d, 4), round(g, 6), round(t, 2), round(v, 2)
    except Exception:
        return 0.0, 0.0, 0.0, 0.0

def get_expiries(exps):
    if not exps: return []
    wk = exps[0]
    nwk = exps[1] if len(exps) > 1 else wk
    mth = wk
    fm = exps[0].split("-")[1]
    for e in exps:
        if e.split("-")[1] == fm: mth = e
        else: break
    return list(dict.fromkeys([wk, nwk, mth]))

def get_vix(s):
    try:
        r = s.get(VIX_URL, timeout=10)
        if r.status_code == 200:
            for x in r.json().get("data", []):
                if x.get("index") == "INDIA VIX": return float(x.get("last", 14.45))
    except Exception:
        pass
    return 14.45
warn_sent = set()

def eval_spot(vix, oc_df, live_nse_spot=0):
    global warn_sent
    try:
        df = yf.download("^NSEI", period="25d", interval="5m", progress=False)
        if df.empty: return
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df.index = df.index.tz_convert(IST)
        df = df.dropna().copy()
        if live_nse_spot > 0:
            df.iloc[-1, df.columns.get_loc("Close")] = live_nse_spot
            df.iloc[-1, df.columns.get_loc("High")] = max(float(df.iloc[-1]["High"]), live_nse_spot)
            df.iloc[-1, df.columns.get_loc("Low")] = min(float(df.iloc[-1]["Low"]), live_nse_spot)

        df["rng"] = df["High"] - df["Low"]
        df["avg75"] = df["rng"].rolling(75).mean().shift(1)
        df["avg20"] = df["rng"].rolling(20).mean().shift(1)
        df["clv"] = np.where(df["rng"] > 0, (df["Close"] - df["Low"]) / df["rng"], 0.5)
        df["surge"] = np.where(df["avg20"] > 0, df["rng"] / df["avg20"], 1.0)
        df["ret"] = np.log(df["Close"] / df["Close"].shift(1))
        df["rvol"] = df["ret"].rolling(1500, min_periods=75).std() * math.sqrt(75 * 252) * 100.0
        df["dt"] = df.index.date
        dmap = {d: i + 1 for i, d in enumerate(sorted(df["dt"].unique()))}

        supH = supL = swpL = supBar = supDay = None
        boPend = -1
        inTrd = False
        eBar = eSpot = sl = tp = None
        setup_seq = 0
        ref_id = "T00"
        sig, info = None, {}

        for i in range(76, len(df)):
            r, p = df.iloc[i], df.iloc[i - 1]
            dc = dmap[r["dt"]]
            c, o, h, l, cp = float(r["Close"]), float(r["Open"]), float(r["High"]), float(r["Low"]), float(p["Close"])
            last = (i == len(df) - 1)

            if (c < o) and (r["clv"] < 0.30) and (r["rng"] > 2.5 * r["avg75"]) and not inTrd:
                setup_seq += 1
                ref_id = f"T{setup_seq:02d}"
                supH, supL, swpL, supBar, supDay, boPend = h, l, l, i, dc, -1

            elap = (dc - supDay) if supDay is not None else 99
            dval = (supDay is not None) and (0 <= elap < 2)
            if dval and supH and not inTrd and boPend == -1: swpL = min(swpL, l)

            rv = float(r["rvol"]) if pd.notna(r["rvol"]) else 12.0
            dm = min(1.25, max(0.50, vix / max(8.0, rv)))
            dv = (vix / 100.0) / math.sqrt(252.0)
            sdist = (supL - swpL) if (supL and swpL) else 0.0
            vswp = dval and supH and (5.0 <= sdist <= 30.0)
            sok = r["surge"] >= 1.20
            reg = (cp <= supH) and (o <= supH) and (c > supH) if supH else False
            gap = (elap == 1) and (cp <= supH) and (o > supH) and (c > o) if supH else False
            raw = vswp and sok and (supBar and i > supBar) and (reg or gap)

            buy = False
            if not inTrd:
                if boPend == -1 and raw:
                    boPend = i
                    if last: sig, info = "WATCH", {"ref": ref_id, "h": supH, "c": c}
                elif boPend != -1 and i == boPend + 1:
                    if supH and (c > supH) and (l >= supH - 5.0): buy = True
                    boPend = -1
                elif last and vswp and (supBar and i > supBar) and (boPend == -1):
                    dist_to_bo = supH - c
                    if 0 < dist_to_bo <= 15.0 and f"PRE_BO_{ref_id}" not in warn_sent:
                        warn_sent.add(f"PRE_BO_{ref_id}")
                        sig, info = "PRE_BO", {"ref": ref_id, "c": c, "h": supH, "rem": round(dist_to_bo, 1)}

            if buy:
                inTrd, eBar, eSpot = True, i, c
                sl = swpL * (1.0 - 0.25 * dv)
                tp = c * (1.0 + dm * dv)
                dopen = float(df[df["dt"] == r["dt"]].iloc[0]["Open"])
                grd = "A+ SUPER (2.85 PF)" if (sdist >= 15.0 and c > dopen) else "A STANDARD"
                if last: sig, info = "BUY", {"ref": ref_id, "e": c, "sl": sl, "tp": tp, "g": grd}
                supH, boPend = None, -1
            elif inTrd:
                ex_r, ex_p = None, c
                if o <= sl: ex_r, ex_p = "GAP SL", o
                elif l <= sl: ex_r, ex_p = "SL", sl
                elif o >= tp: ex_r, ex_p = "GAP TP", o
                elif h >= tp: ex_r, ex_p = "TP", tp
                elif (i - eBar) >= 75: ex_r, ex_p = "75-BAR EXIT", c

                if ex_r:
                    inTrd = False
                    if last: sig, info = "EXIT", {"ref": ref_id, "r": ex_r, "p": ex_p, "pnl": round(ex_p - eSpot, 1)}
                elif last:
                    tp_dist = tp - eSpot
                    sl_dist = eSpot - sl
                    if tp_dist > 0 and (c - eSpot) >= 0.80 * tp_dist and f"TP_{ref_id}" not in warn_sent:
                        warn_sent.add(f"TP_{ref_id}")
                        sig, info = "NEAR_TP", {"ref": ref_id, "c": c, "tp": tp, "rem": round(tp - c, 1), "pnl": round(c - eSpot, 1)}
                    elif sl_dist > 0 and (eSpot - c) >= 0.80 * sl_dist and f"SL_{ref_id}" not in warn_sent:
                        warn_sent.add(f"SL_{ref_id}")
                        sig, info = "NEAR_SL", {"ref": ref_id, "c": c, "sl": sl, "rem": round(c - sl, 1), "pnl": round(c - eSpot, 1)}

        if sig == "PRE_BO":
            send_tg(f"🔵 <b>[Ref #{info['ref']}] 0A. APPROACHING BREAKOUT LINE</b>\nSpot: <b>{info['c']:.1f}</b> (Only <b>{info['rem']} pts</b> below BO Line <b>{info['h']:.1f}</b>)\nAction: Keep ATM CE ready!")
        elif sig == "WATCH":
            send_tg(f"🟡 <b>[Ref #{info['ref']}] 0B. SPOT BREAKOUT WATCH</b>\nSpot: <b>{info['c']:.1f}</b> > Supply High (<b>{info['h']:.1f}</b>)\nWait 1 bar for hold confirmation.")
        elif sig == "BUY":
            k = round(info["e"] / 50.0) * 50
            otxt = f"NW {k} CE"
            if oc_df is not None and not oc_df.empty:
                sub = oc_df[(oc_df["Exp_Type"] == "Next_Weekly") & (oc_df["Strike"] == k)]
                if sub.empty: sub = oc_df[oc_df["Strike"] == k]
                if not sub.empty:
                    r0 = sub.iloc[0]
                    otxt = f"{r0['Expiry']} {k} CE @ ₹{r0['CE_LTP']} (Δ:{r0['CE_Delta']}, IV:{r0['CE_IV']}%)"
            send_tg(f"🟢 <b>[Ref #{info['ref']}] 1. CONFIRMED SPOT BUY</b>\nGrade: <b>{info['g']}</b>\nOption: <b>{otxt}</b>\nSpot Entry: <b>{info['e']:.1f}</b>\nTP: <b>{info['tp']:.1f}</b> | SL: <b>{info['sl']:.1f}</b>")
        elif sig == "NEAR_TP":
            send_tg(f"🎯 <b>[Ref #{info['ref']}] 2A. PRE-EXIT: NEAR TARGET (80%+)</b>\nSpot: <b>{info['c']:.1f}</b> (Only <b>{info['rem']} pts</b> away from TP <b>{info['tp']:.1f}</b>)\nGain: <b>+{info['pnl']} pts</b> | Ready to book/trail!")
        elif sig == "NEAR_SL":
            send_tg(f"⚠️ <b>[Ref #{info['ref']}] 2A. PRE-EXIT: NEAR STOP LOSS</b>\nSpot: <b>{info['c']:.1f}</b> (Only <b>{info['rem']} pts</b> above SL <b>{info['sl']:.1f}</b>)\nPnL: <b>{info['pnl']} pts</b> | Stay alert!")
        elif sig == "EXIT":
            send_tg(f"🔴 <b>[Ref #{info['ref']}] 2B. EXIT POSITION ({info['r']})</b>\nExit Spot: <b>{info['p']:.1f}</b> | PnL: <b>{info['pnl']:+.1f} pts</b>")
    except Exception as e:
        print("Eval err:", e)
prev_iv = {}

def run_cycle(s, cdt, fpath):
    global prev_iv
    ts = cdt.strftime("%Y-%m-%d %H:%M:00")
    vix = get_vix(s)
       df_out = None
    nse_spot = 0.0
    for _ in range(3):
        try:
            r = s.get(OC_URL, timeout=15)
            if r.status_code != 200:
                s = get_sess()
                continue
            rec = r.json().get("records", {})
            spot = float(rec.get("underlyingValue", 0))
            exps = rec.get("expiryDates", [])
            if not exps or spot == 0: continue
            texps = get_expiries(exps)
            atm = round(spot / 50) * 50
            mins, maxs = atm - (STRIKE_RANGE * 50), atm + (STRIKE_RANGE * 50)
            rows = []
            for idx, estr in enumerate(texps):
                etype = "Weekly" if idx == 0 else ("Next_Weekly" if idx == 1 else "Monthly")
                edt = datetime.strptime(estr, "%d-%b-%Y").replace(hour=15, minute=30, tzinfo=IST)
                ty = max((edt - cdt).total_seconds() / 60.0, 1.0) / 525600.0
                for it in rec.get("data", []):
                    if it.get("expiryDate") == estr and mins <= it.get("strikePrice", 0) <= maxs:
                        k = it["strikePrice"]
                        ce, pe = it.get("CE", {}), it.get("PE", {})
                        civ, piv = float(ce.get("impliedVolatility", 0)), float(pe.get("impliedVolatility", 0))
                        pc, pp = prev_iv.get(f"{estr}_{k}", (civ, piv))
                        prev_iv[f"{estr}_{k}"] = (civ, piv)
                        cd, cg, ct, cv = bsm_greeks(spot, k, ty, RISK_FREE_RATE, civ, "CE")
                        pd_, pg, pt, pv = bsm_greeks(spot, k, ty, RISK_FREE_RATE, piv, "PE")
                        rows.append({
                            "Timestamp": ts, "Exp_Type": etype, "Expiry": estr, "Spot": spot, "VIX": vix, "ATM": atm, "Strike": k,
                            "CE_OI": ce.get("openInterest", 0), "CE_Chg_OI": ce.get("changeinOpenInterest", 0), "CE_Vol": ce.get("totalTradedVolume", 0),
                            "CE_IV": civ, "CE_IV_Chg": round(civ - pc, 2) if pc > 0 else 0.0, "CE_LTP": ce.get("lastPrice", 0),
                            "CE_Delta": cd, "CE_Gamma": cg, "CE_Theta": ct, "CE_Vega": cv,
                            "PE_LTP": pe.get("lastPrice", 0), "PE_IV": piv, "PE_IV_Chg": round(piv - pp, 2) if pp > 0 else 0.0,
                            "PE_Delta": pd_, "PE_Gamma": pg, "PE_Theta": pt, "PE_Vega": pv,
                            "PE_Vol": pe.get("totalTradedVolume", 0), "PE_Chg_OI": pe.get("changeinOpenInterest", 0), "PE_OI": pe.get("openInterest", 0)
                        })
            if rows:
                df_out = pd.DataFrame(rows).sort_values(["Exp_Type", "Strike"], ascending=[False, True])
                df_out.to_csv(fpath, mode="a", header=(not os.path.exists(fpath)), index=False)
                nse_spot = spot
                print(f"[{ts}] Saved {len(df_out)} rows | Spot: {spot}")
                break
        except Exception:
            time.sleep(3)
            s = get_sess()
    eval_spot(vix, df_out, nse_spot)
    return s

def main():
    os.makedirs("option_chain_data", exist_ok=True)
    now = datetime.now(IST)
    fpath = f"option_chain_data/nifty_oc_{now.strftime('%Y-%m-%d')}.csv"
    send_tg("🚀 <b>Nifty 5-Min Spot Strategy & OC Engine Started!</b>")
    ms = now.replace(hour=9, minute=15, second=0, microsecond=0)
    me = now.replace(hour=12, minute=28, second=0, microsecond=0) if now.hour < 12 else now.replace(hour=15, minute=32, second=0, microsecond=0)
    if now < ms:
        print("Waiting until 09:15 IST...")
        time.sleep((ms - now).total_seconds())
    sess = get_sess()
    while True:
        c = datetime.now(IST)
        if c > me:
            send_tg("🏁 <b>Market Closed (15:30 IST). Daily OC Data Saved!</b>")
            break
        if c.minute % 5 == 0:
            time.sleep(5)
            sess = run_cycle(sess, c, fpath)
            time.sleep(60)
        else:
            time.sleep(10)

if __name__ == "__main__":
    main()

