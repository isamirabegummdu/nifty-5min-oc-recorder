import os
import json
import time
import pyotp
import requests
import numpy as np
import yfinance as yf
import pandas as pd
from datetime import datetime, timezone, timedelta

IST = timezone(timedelta(hours=5, minutes=30))
BASE_URL = "https://" + "apiconnect.angelone.in"

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TG_INTRA_ID = os.environ.get("TG_INTRADAY_CHAT_ID", "").strip()
TG_SWING_ID = os.environ.get("TG_SWING_CHAT_ID", "").strip()

STATE_FILE = "engine_state.json"

def send_tg(chat_id, msg):
    if not TG_TOKEN or not chat_id:
        print(f"[TG Skip] {msg}")
        return
    base = "https://api.telegram." + f"org/bot{TG_TOKEN}"
    for cid in [c.strip() for c in chat_id.split(",") if c.strip()]:
        try:
            r = requests.post(f"{base}/sendMessage", json={"chat_id": cid, "text": msg, "parse_mode": "HTML"}, timeout=10).json()
            print(f"TG send ({cid}):", r.get("ok"), r.get("description", ""))
        except Exception as e:
            print(f"TG Error ({cid}):", e)

def now_ist():
    return datetime.now(IST)

def is_market_open(dt):
    if dt.weekday() >= 5:
        return False
    mins = dt.hour * 60 + dt.minute
    return (9 * 60 + 14) <= mins <= (15 * 60 + 31)

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "intra_history": [],
        "swing_history": [],
        "swing_pos": None,
        "today_intra_trades": [],
        "today_swing_trades": [],
        "active_date": ""
    }

def save_state(st):
    with open(STATE_FILE, "w") as f:
        json.dump(st, f, indent=2)

def angel_login():
    try:
        api_key = os.environ["ANGEL_API_KEY"].strip()
        client_id = os.environ["ANGEL_CLIENT_ID"].strip()
        mpin = os.environ["ANGEL_MPIN"].strip()
        totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip()

        totp = pyotp.TOTP(totp_secret).now()
        headers = {
            "Content-Type": "application/json", "Accept": "application/json",
            "X-UserType": "USER", "X-SourceID": "WEB",
            "X-ClientLocalIP": "127.0.0.1", "X-ClientPublicIP": "127.0.0.1",
            "X-MACAddress": "00:00:00:00:00:00", "X-PrivateKey": api_key
        }
        res = requests.post(f"{BASE_URL}/rest/auth/angelbroking/user/v1/loginByPassword",
                            json={"clientcode": client_id, "password": mpin, "totp": totp}, headers=headers, timeout=15).json()
        if res.get("status"):
            headers["Authorization"] = f"Bearer {res['data']['jwtToken']}"
            return headers
    except Exception as e:
        print("Angel login fallback:", e)
    return None

def get_live_spot_price(headers):
    if headers:
        try:
            res = requests.post(f"{BASE_URL}/rest/secure/angelbroking/market/v1/quote/",
                                json={"mode": "LTP", "exchangeTokens": {"NSE": ["99926000"]}}, headers=headers, timeout=8).json()
            if isinstance(res.get("data"), dict) and res["data"].get("fetched"):
                return float(res["data"]["fetched"][0]["ltp"])
        except Exception:
            pass
    return 0.0

def fetch_5m_nifty_df(live_spot=0.0):
    df = yf.download("^NSEI", period="10d", interval="5m", progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_convert(IST)
    df = df.dropna().copy()
    if live_spot > 0:
        df.iloc[-1, df.columns.get_loc("Close")] = live_spot
        df.iloc[-1, df.columns.get_loc("High")] = max(float(df.iloc[-1]["High"]), live_spot)
        df.iloc[-1, df.columns.get_loc("Low")] = min(float(df.iloc[-1]["Low"]), live_spot)
    return df

def format_eod_report(engine_name, today_trades, all_history):
    today_pts = sum(t["pts"] for t in today_trades)
    today_pct = sum(t["pct"] for t in today_trades)
    
    tot_trades = len(all_history)
    tot_pts = sum(t["pts"] for t in all_history)
    tot_pct = sum(t["pct"] for t in all_history)
    wins = sum(1 for t in all_history if t["pts"] > 0)
    win_rate = round((wins / tot_trades) * 100, 1) if tot_trades > 0 else 0.0

    return (
        f"📊 <b>{engine_name} — END OF DAY SUMMARY</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📅 <b>Today's Trades:</b> {len(today_trades)}\n"
        f"💰 <b>Today's Net PnL:</b> {today_pts:+.1f} pts ({today_pct:+.2f}%)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📈 <b>CUMULATIVE PERFORMANCE</b>\n"
        f"• Total Trades: <b>{tot_trades}</b> | Win Rate: <b>{win_rate}%</b>\n"
        f"• Total Net Points: <b>{tot_pts:+.1f} pts</b>\n"
        f"• Cumulative Return (1X): <b>{tot_pct:+.2f}%</b>"
    )

class IntradaySpotEngine:
    def __init__(self, state):
        self.state = state
        self.sent_keys = set()

    def process(self, df, dt):
        t_str = dt.strftime("%H:%M")
        today_date = dt.date()
        today_df = df[df.index.date == today_date].copy()
        if len(today_df) < 3:
            return

        open_bars = today_df[today_df.index.strftime("%H:%M") < "09:30"]
        if len(open_bars) < 3 or t_str < "09:30":
            return

        open_high = float(open_bars["High"].max())
        open_low = float(open_bars["Low"].min())
        o_range = open_high - open_low
        if o_range <= 0:
            return

        df["rng"] = df["High"] - df["Low"]
        df["avg_spd"] = df["rng"].rolling(10).mean().shift(1)

        allow_long = False
        allow_short = False
        first_post_idx = df.index.get_loc(open_bars.index[-1]) + 1
        if first_post_idx >= len(df):
            return

        init_avg = float(df.iloc[first_post_idx]["avg_spd"])
        if pd.notna(init_avg) and o_range >= (1.80 * init_avg):
            allow_long = True
            allow_short = True

        swept_long = False
        swept_short = False
        sweep_low = np.nan
        sweep_high = np.nan
        pending_dir = 0
        pending_sl = np.nan

        in_pos = 0
        entry_px = np.nan
        active_sl = np.nan
        init_risk = np.nan
        partial_tp = np.nan
        partial_booked = False
        traded_today = False

        for i in range(first_post_idx, len(df)):
            r = df.iloc[i]
            bt = r.name.strftime("%H:%M")
            is_last = (i == len(df) - 1)
            o, h, l, c = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
            avg_s = float(r["avg_spd"]) if pd.notna(r["avg_spd"]) else 15.0
            fast_bar = (h - l) >= (1.25 * avg_s)
            in_window = ("10:30" <= bt <= "14:00")

            if pending_dir != 0 and not traded_today and in_pos == 0:
                if in_window:
                    if pending_dir == 1 and c > open_high:
                        in_pos = 1
                        entry_px = c
                        active_sl = pending_sl
                        init_risk = entry_px - active_sl
                        partial_tp = entry_px + (2.0 * init_risk)
                        traded_today = True
                        allow_long = allow_short = False
                        if is_last and "ENTRY" not in self.sent_keys:
                            self.sent_keys.add("ENTRY")
                            send_tg(TG_INTRA_ID,
                                f"🟢 <b>CONFIRMED BUY SIGNAL (INTRADAY)</b>\n"
                                f"• Current / Entry Price: <b>{entry_px:.2f}</b>\n"
                                f"• Target (Partial 50%): <b>{partial_tp:.2f}</b>\n"
                                f"• Stop Loss (SL): <b>{active_sl:.2f}</b>"
                            )
                    elif pending_dir == -1 and c < open_low:
                        in_pos = -1
                        entry_px = c
                        active_sl = pending_sl
                        init_risk = active_sl - entry_px
                        partial_tp = entry_px - (2.0 * init_risk)
                        traded_today = True
                        allow_long = allow_short = False
                        if is_last and "ENTRY" not in self.sent_keys:
                            self.sent_keys.add("ENTRY")
                            send_tg(TG_INTRA_ID,
                                f"🔴 <b>CONFIRMED SELL SIGNAL (INTRADAY)</b>\n"
                                f"• Current / Entry Price: <b>{entry_px:.2f}</b>\n"
                                f"• Target (Partial 50%): <b>{partial_tp:.2f}</b>\n"
                                f"• Stop Loss (SL): <b>{active_sl:.2f}</b>"
                            )
                pending_dir = 0

            if not traded_today and in_pos == 0:
                if allow_long:
                    ret_l = (open_high - l) / o_range
                    if 0.30 <= ret_l <= 0.50:
                        swept_long = True
                        sweep_low = l if np.isnan(sweep_low) else min(sweep_low, l)
                    elif ret_l > 0.50:
                        allow_long = False
                if allow_short:
                    ret_s = (h - open_low) / o_range
                    if 0.30 <= ret_s <= 0.50:
                        swept_short = True
                        sweep_high = h if np.isnan(sweep_high) else max(sweep_high, h)
                    elif ret_s > 0.50:
                        allow_short = False

            if in_window and not traded_today and in_pos == 0 and pending_dir == 0:
                if allow_long and swept_long and fast_bar and (c > o) and (c > open_high):
                    pending_dir = 1
                    pending_sl = sweep_low if (c - sweep_low) > 0 else (c - avg_s)
                    if is_last and "BO_WATCH" not in self.sent_keys:
                        self.sent_keys.add("BO_WATCH")
                        send_tg(TG_INTRA_ID, f"⚡ <b>UPSIDE BREAKOUT DETECTED</b> | Current Price: <b>{c:.2f}</b>\nWaiting 1 candle for confirmation...")
                elif allow_short and swept_short and fast_bar and (c < o) and (c < open_low):
                    pending_dir = -1
                    pending_sl = sweep_high if (sweep_high - c) > 0 else (c + avg_s)
                    if is_last and "BO_WATCH" not in self.sent_keys:
                        self.sent_keys.add("BO_WATCH")
                        send_tg(TG_INTRA_ID, f"⚡ <b>DOWNSIDE BREAKOUT DETECTED</b> | Current Price: <b>{c:.2f}</b>\nWaiting 1 candle for confirmation...")

            if in_pos == 1:
                if not partial_booked and h >= partial_tp:
                    partial_booked = True
                    active_sl = max(active_sl, round(entry_px * 1.00025, 2))
                    if is_last and "PARTIAL" not in self.sent_keys:
                        self.sent_keys.add("PARTIAL")
                        send_tg(TG_INTRA_ID,
                            f"🎯 <b>BOOK 50% PARTIAL PROFIT (LONG)</b>\n"
                            f"• Current Price: <b>{c:.2f}</b> | Booked at: <b>{partial_tp:.2f}</b>\n"
                            f"• Action: Shift SL for remaining 50% to Cost-to-Cost (<b>{active_sl:.2f}</b>)"
                        )
                ex_px, ex_reason = np.nan, None
                if l <= active_sl:
                    ex_px, ex_reason = active_sl, ("Breakeven Exit" if partial_booked else "Stop Loss Hit")
                elif bt >= "15:15":
                    ex_px, ex_reason = c, "End of Day Close (3:15 PM)"

                if not np.isnan(ex_px):
                    realized_pts = (0.5 * (partial_tp - entry_px) + 0.5 * (ex_px - entry_px)) if partial_booked else (ex_px - entry_px)
                    realized_pct = ((realized_pts / entry_px) * 100.0) - 0.05
                    in_pos = 0
                    if is_last and "CLOSE" not in self.sent_keys:
                        self.sent_keys.add("CLOSE")
                        rec = {"date": str(today_date), "pts": round(realized_pts, 2), "pct": round(realized_pct, 3)}
                        self.state["today_intra_trades"].append(rec)
                        self.state["intra_history"].append(rec)
                        save_state(self.state)
                        send_tg(TG_INTRA_ID,
                            f"🏁 <b>CLOSE INTRADAY POSITION ({ex_reason})</b>\n"
                            f"• Exit Price: <b>{ex_px:.2f}</b>\n"
                            f"• Net Trade PnL: <b>{realized_pts:+.1f} pts ({realized_pct:+.2f}%)</b>"
                        )

            elif in_pos == -1:
                if not partial_booked and l <= partial_tp:
                    partial_booked = True
                    active_sl = min(active_sl, round(entry_px * 0.99975, 2))
                    if is_last and "PARTIAL" not in self.sent_keys:
                        self.sent_keys.add("PARTIAL")
                        send_tg(TG_INTRA_ID,
                            f"🎯 <b>BOOK 50% PARTIAL PROFIT (SHORT)</b>\n"
                            f"• Current Price: <b>{c:.2f}</b> | Booked at: <b>{partial_tp:.2f}</b>\n"
                            f"• Action: Shift SL for remaining 50% to Cost-to-Cost (<b>{active_sl:.2f}</b>)"
                        )
                ex_px, ex_reason = np.nan, None
                if h >= active_sl:
                    ex_px, ex_reason = active_sl, ("Breakeven Exit" if partial_booked else "Stop Loss Hit")
                elif bt >= "15:15":
                    ex_px, ex_reason = c, "End of Day Close (3:15 PM)"

                if not np.isnan(ex_px):
                    realized_pts = (0.5 * (entry_px - partial_tp) + 0.5 * (entry_px - ex_px)) if partial_booked else (entry_px - ex_px)
                    realized_pct = ((realized_pts / entry_px) * 100.0) - 0.05
                    in_pos = 0
                    if is_last and "CLOSE" not in self.sent_keys:
                        self.sent_keys.add("CLOSE")
                        rec = {"date": str(today_date), "pts": round(realized_pts, 2), "pct": round(realized_pct, 3)}
                        self.state["today_intra_trades"].append(rec)
                        self.state["intra_history"].append(rec)
                        save_state(self.state)
                        send_tg(TG_INTRA_ID,
                            f"🏁 <b>CLOSE INTRADAY POSITION ({ex_reason})</b>\n"
                            f"• Exit Price: <b>{ex_px:.2f}</b>\n"
                            f"• Net Trade PnL: <b>{realized_pts:+.1f} pts ({realized_pct:+.2f}%)</b>"
                        )

class PositionalSwingEngine:
    def __init__(self, state):
        self.state = state
        self.sent_keys = set()

    def process(self, df, dt):
        if len(df) < 80:
            return
        df = df.copy()
        df["rng"] = df["High"] - df["Low"]
        df["avg75"] = df["rng"].rolling(75).mean().shift(1)
        df["avg20"] = df["rng"].rolling(20).mean().shift(1)
        df["clv"] = np.where(df["rng"] > 0, (df["Close"] - df["Low"]) / df["rng"], 0.5)
        df["surge"] = np.where(df["avg20"] > 0, df["rng"] / df["avg20"], 1.0)
        df["d_str"] = df.index.strftime("%Y-%m-%d")
        dmap = {d: idx for idx, d in enumerate(sorted(df["d_str"].unique()))}

        sup_h = sup_l = swp_l = np.nan
        sup_bar = sup_day = None
        bo_pend = -1
        pos = self.state.get("swing_pos")

        start_i = max(76, len(df) - 160)
        for i in range(start_i, len(df)):
            r, p = df.iloc[i], df.iloc[i - 1]
            is_last = (i == len(df) - 1)
            dc = dmap[r["d_str"]]
            o, h, l, c, cp = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"]), float(p["Close"])

            if pos is not None and is_last:
                pos["bars_held"] += 1
                save_state(self.state)
                ex_px, ex_reason = np.nan, None
                if l <= pos["sl"]:
                    ex_px, ex_reason = pos["sl"], "Swing Stop Loss Hit"
                elif pos["bars_held"] >= 75:
                    ex_px, ex_reason = c, "Swing Target Duration Reached"

                if not np.isnan(ex_px):
                    net_pts = ex_px - pos["entry"]
                    net_pct = ((net_pts / pos["entry"]) * 100.0) - 0.05
                    rec = {"date": str(dt.date()), "pts": round(net_pts, 2), "pct": round(net_pct, 3)}
                    self.state["today_swing_trades"].append(rec)
                    self.state["swing_history"].append(rec)
                    self.state["swing_pos"] = None
                    save_state(self.state)
                    send_tg(TG_SWING_ID,
                        f"🏁 <b>CLOSE SWING POSITION ({ex_reason})</b>\n"
                        f"• Entry: <b>{pos['entry']:.2f}</b> | Exit: <b>{ex_px:.2f}</b>\n"
                        f"• Net Swing PnL: <b>{net_pts:+.1f} pts ({net_pct:+.2f}%)</b>"
                    )
                return

            if pos is not None:
                continue

            if (c < o) and (r["clv"] < 0.30) and (r["rng"] > 2.5 * r["avg75"]):
                sup_h, sup_l, swp_l, sup_bar, sup_day, bo_pend = h, l, l, i, dc, -1

            elap = (dc - sup_day) if sup_day is not None else 99
            day_ok = (sup_day is not None) and (0 <= elap < 2)
            if day_ok and not np.isnan(sup_h) and bo_pend == -1:
                swp_l = min(swp_l, l)

            s_dist = (sup_l - swp_l) if (not np.isnan(sup_l) and not np.isnan(swp_l)) else 0.0
            valid_swp = day_ok and not np.isnan(sup_h) and (5.0 <= s_dist <= 30.0)
            surge_ok = (r["surge"] >= 1.20)
            reg_bo = (cp <= sup_h) and (o <= sup_h) and (c > sup_h) if not np.isnan(sup_h) else False
            gap_bo = (elap == 1) and (cp <= sup_h) and (o > sup_h) and (c > o) if not np.isnan(sup_h) else False
            raw_bo = valid_swp and surge_ok and (sup_bar is not None and i > sup_bar) and (reg_bo or gap_bo)

            if bo_pend == -1 and raw_bo:
                bo_pend = i
                if is_last and f"SW_BO_{i}" not in self.sent_keys:
                    self.sent_keys.add(f"SW_BO_{i}")
                    send_tg(TG_SWING_ID, f"⚡ <b>SWING BREAKOUT ALERT</b> | Current Price: <b>{c:.2f}</b>\nMonitoring next candle for confirmation...")
            elif bo_pend != -1 and i == bo_pend + 1:
                if not np.isnan(sup_h) and (c > sup_h) and (l >= sup_h - 5.0):
                    if is_last and f"SW_BUY_{i}" not in self.sent_keys:
                        self.sent_keys.add(f"SW_BUY_{i}")
                        sl_px = round(swp_l, 2)
                        tp_est = round(c + (2.5 * (c - sl_px)), 2)
                        self.state["swing_pos"] = {"entry": round(c, 2), "sl": sl_px, "bars_held": 0, "entry_date": str(dt.date())}
                        save_state(self.state)
                        send_tg(TG_SWING_ID,
                            f"🚀 <b>CONFIRMED SWING BUY SIGNAL</b>\n"
                            f"• Current / Entry Price: <b>{c:.2f}</b>\n"
                            f"• Target Zone (TP): <b>{tp_est:.2f}</b>\n"
                            f"• Stop Loss (SL): <b>{sl_px:.2f}</b>\n"
                            f"• Mode: Positional Swing Hold"
                        )
                bo_pend = -1

def main():
    state = load_state()
    now = now_ist()
    d_str = str(now.date())

    if state.get("active_date") != d_str:
        state["active_date"] = d_str
        state["today_intra_trades"] = []
        state["today_swing_trades"] = []
        save_state(state)

    headers = angel_login()
    intra_engine = IntradaySpotEngine(state)
    swing_engine = PositionalSwingEngine(state)

    if not is_market_open(now):
        print("Outside market hours — running single verification cycle...")
        send_tg(TG_INTRA_ID, "✅ <b>TEST CONNECTION OK:</b> Intraday Signal Engine Ready for Live Market!")
        send_tg(TG_SWING_ID, "✅ <b>TEST CONNECTION OK:</b> Positional Swing Engine Ready for Live Market!")
        spot = get_live_spot_price(headers)
        df = fetch_5m_nifty_df(spot)
        if not df.empty:
            intra_engine.process(df, now)
            swing_engine.process(df, now)
        return

    if now.hour < 12:
        send_tg(TG_INTRA_ID, "🚀 <b>INTRADAY SIGNAL ENGINE STARTED</b> | Market Live Monitoring Active.")
        send_tg(TG_SWING_ID, "🚀 <b>POSITIONAL SWING ENGINE STARTED</b> | Market Live Monitoring Active.")

    session_end = now.replace(hour=12, minute=28, second=0, microsecond=0) if now.hour < 12 else now.replace(hour=15, minute=31, second=0, microsecond=0)

    last_slot = None
    while now_ist() <= session_end:
        dt = now_ist()
        if dt.minute % 5 == 0:
            slot = dt.strftime("%Y-%m-%d %H:%M")
            if slot != last_slot:
                try:
                    spot = get_live_spot_price(headers)
                    df = fetch_5m_nifty_df(spot)
                    if not df.empty:
                        intra_engine.process(df, dt)
                        swing_engine.process(df, dt)
                    last_slot = slot
                except Exception as e:
                    print("Cycle error:", e)
                    time.sleep(3)
                    headers = angel_login()
        time.sleep(10)

    if now_ist().hour >= 15:
        send_tg(TG_INTRA_ID, format_eod_report("INTRADAY ENGINE", state["today_intra_trades"], state["intra_history"]))
        send_tg(TG_INTRA_ID, "🏁 <b>INTRADAY SIGNAL ENGINE CLOSED</b> | See you next trading session.")

        send_tg(TG_SWING_ID, format_eod_report("SWING ENGINE", state["today_swing_trades"], state["swing_history"]))
        send_tg(TG_SWING_ID, "🏁 <b>POSITIONAL SWING ENGINE CLOSED</b> | Active swing positions remain protected.")

if __name__ == "__main__":
    main()
