import os
import json
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import pyotp
from datetime import datetime
import pytz

try:
    from SmartApi import SmartConnect
except ImportError:
    SmartConnect = None

IST = pytz.timezone("Asia/Kolkata")
STATE_FILE = "pure_pa_3000_state.json"

BOT_TOKEN   = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHANNEL_ID  = os.environ.get("TG_PURE_PA_CHANNEL_ID", "")
API_KEY     = os.environ.get("ANGEL_API_KEY", "")
CLIENT_ID   = os.environ.get("ANGEL_CLIENT_ID", "")
MPIN        = os.environ.get("ANGEL_MPIN", "")
TOTP_SECRET = os.environ.get("ANGEL_TOTP_SECRET", "")

def send_telegram(msg: str):
    if not BOT_TOKEN or not CHANNEL_ID:
        print(f"[PURE-PA-DRYRUN] {msg}")
        return False
    url = "https://api." + "telegram.org/bot" + BOT_TOKEN + "/sendMessage"
    for _ in range(3):
        try:
            r = requests.post(url, json={"chat_id": CHANNEL_ID, "text": msg}, timeout=10)
            print(f"[PURE-PA TG SEND]: {r.status_code == 200} (Status: {r.status_code})")
            if r.status_code == 200:
                return True
        except Exception as e:
            print("Telegram error:", e)
            time.sleep(2)
    return False

def load_state():
    default_state = {
        "current_day": "",
        "trades_today": 0,
        "losses_today": 0,
        "or_high": -1.0,
        "or_low": 1e9,
        "bull_state": 0,
        "bull_swing_high": -1.0,
        "minor_swing_low": 1e9,
        "bull_sweep_low": 1e9,
        "bull_bars_in_sweep": 0,
        "bull_trigger_expiry": 0,
        "bear_state": 0,
        "bear_swing_low": 1e9,
        "minor_swing_high": -1.0,
        "bear_sweep_high": -1.0,
        "bear_bars_in_sweep": 0,
        "bear_trigger_expiry": 0,
        "active_dir": 0,
        "active_entry": 0.0,
        "active_sl": 0.0,
        "full_risk": 0.0,
        "peak_fav": 0.0,
        "be_moved": False,
        "last_processed_bar": "",
        "today_net_pts": 0.0,
        "today_net_pct": 0.0,
        "today_wins": 0,
        "today_losses": 0,
        "cum_equity": 100.0,
        "total_trades_all": 0,
        "eod_report_sent": False
    }
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                default_state.update(data)
        except Exception:
            pass
    return default_state

def save_state(st):
    with open(STATE_FILE, "w") as f:
        json.dump(st, f, indent=2)

def get_angel_session():
    if not (SmartConnect and API_KEY and CLIENT_ID and MPIN and TOTP_SECRET):
        return None
    try:
        smartApi = SmartConnect(api_key=API_KEY)
        totp = pyotp.TOTP(TOTP_SECRET).now()
        data = smartApi.generateSession(CLIENT_ID, MPIN, totp)
        if data.get("status"):
            return smartApi
    except Exception as e:
        print("Angel One Login Error:", e)
    return None

def fetch_nifty_5m_bars(smartApi):
    now_ist = datetime.now(IST)
    if smartApi:
        try:
            from_dt = (now_ist - pd.Timedelta(days=4)).strftime("%Y-%m-%d 09:15")
            to_dt   = now_ist.strftime("%Y-%m-%d %H:%M")
            params = {
                "exchange": "NSE",
                "symboltoken": "99926000",
                "interval": "FIVE_MINUTE",
                "fromdate": from_dt,
                "todate": to_dt
            }
            res = smartApi.getCandleData(params)
            if res.get("status") and res.get("data"):
                cols = ["dt", "open", "high", "low", "close", "volume"]
                df = pd.DataFrame(res["data"], columns=cols)
                df["dt"] = pd.to_datetime(df["dt"]).dt.tz_localize(None)
                return df
        except Exception as e:
            print("SmartAPI Candle Fallback to yfinance:", e)

    yf_df = yf.download("^NSEI", period="5d", interval="5m", progress=False)
    if isinstance(yf_df.columns, pd.MultiIndex):
        yf_df.columns = [c[0].lower() for c in yf_df.columns]
    else:
        yf_df.columns = [c.lower() for c in yf_df.columns]
    yf_df = yf_df.reset_index()
    dt_col = [c for c in yf_df.columns if "date" in c or "time" in c][0]
    yf_df["dt"] = pd.to_datetime(yf_df[dt_col]).dt.tz_convert(IST).dt.tz_localize(None)
    return yf_df[["dt", "open", "high", "low", "close"]].dropna().reset_index(drop=True)

def process_latest_bar():
    st = load_state()
    smartApi = get_angel_session()
    df = fetch_nifty_5m_bars(smartApi)
    if df is None or len(df) < 30:
        return

    now_ist = datetime.now(IST)
    cur_slot = now_ist.replace(minute=(now_ist.minute // 5) * 5, second=0, microsecond=0).replace(tzinfo=None)
    df = df[df["dt"] < cur_slot].reset_index(drop=True)
    if len(df) < 25:
        return

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean().bfill()
    df["rng"]   = (df["high"] - df["low"]).replace(0, 1e-5)
    df["cr"]    = (df["close"] - df["low"]) / df["rng"]
    df["rp"]    = df["rng"] / df["rng"].rolling(20).mean().bfill()

    row      = df.iloc[-1]
    prev_row = df.iloc[-2]
    bar_str  = str(row["dt"])
    day_str  = row["dt"].strftime("%Y-%m-%d")

    if bar_str == st["last_processed_bar"]:
        return

    # New Day Reset
    if day_str != st["current_day"]:
        st.update({
            "current_day": day_str, "trades_today": 0, "losses_today": 0, "or_high": -1.0, "or_low": 1e9,
            "bull_state": 0, "bull_swing_high": -1.0, "minor_swing_low": 1e9, "bull_sweep_low": 1e9, "bull_bars_in_sweep": 0,
            "bear_state": 0, "bear_swing_low": 1e9, "minor_swing_high": -1.0, "bear_sweep_high": -1.0, "bear_bars_in_sweep": 0,
            "active_dir": 0, "be_moved": False,
            "today_net_pts": 0.0, "today_net_pct": 0.0, "today_wins": 0, "today_losses": 0, "eod_report_sent": False
        })

    t_mins = row["dt"].hour * 60 + row["dt"].minute
    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    atr14, cr, rp = float(row["atr14"]), float(row["cr"]), float(row["rp"])
    c_rng = max(h - l, 0.05)
    body_ratio = abs(o - c) / c_rng

    # 9:15 AM Opening Range Bar
    if t_mins == 555:
        st["or_high"] = h
        st["or_low"]  = l
        st["last_processed_bar"] = bar_str
        save_state(st)
        return

    # ---------------------------------------------------------
    # 1. MANAGE OPEN POSITION (1.0R -> BREAKEVEN & HOLD TILL 3:15 PM EOD)
    # ---------------------------------------------------------
    if st["active_dir"] == 1:
        st["peak_fav"] = max(st["peak_fav"], h)
        est_cost = 2.0 + (st["active_entry"] * 0.00036)
        max_r = (st["peak_fav"] - st["active_entry"]) / st["full_risk"]

        if l <= st["active_sl"]:
            exit_px = min(o, st["active_sl"])
            net_pts = (exit_px - st["active_entry"]) - est_cost
            trade_pct = ((net_pts / st["active_entry"]) * 100.0) * 8.5
            st["cum_equity"] *= (1.0 + trade_pct / 100.0)
            st["today_net_pts"] += net_pts
            st["today_net_pct"] += trade_pct
            st["total_trades_all"] += 1
            if net_pts > 0:
                st["today_wins"] += 1
            else:
                st["today_losses"] += 1
                st["losses_today"] += 1
            reason = "BREAKEVEN SL HIT (COST PROTECTED)" if st["be_moved"] else "INITIAL SL HIT (1-LOSS DAILY STOP ACTIVE)"
            icon = "🛡️" if st["be_moved"] else "❌"
            send_telegram(
                f"{icon} ORDER CLOSED — {reason}\n"
                f"Direction: BUY NIFTY | Time: {row['dt'].strftime('%H:%M')}\n"
                f"Entry: {st['active_entry']:.2f} | Exit: {exit_px:.2f}\n"
                f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
            )
            st["active_dir"] = 0; st["be_moved"] = False

        elif c > st["active_entry"] + (0.5 * st["full_risk"]) and (rp > 1.4 and cr < 0.25 and c < o):
            net_pts = (c - st["active_entry"]) - est_cost
            trade_pct = ((net_pts / st["active_entry"]) * 100.0) * 8.5
            st["cum_equity"] *= (1.0 + trade_pct / 100.0)
            st["today_net_pts"] += net_pts
            st["today_net_pct"] += trade_pct
            st["total_trades_all"] += 1
            if net_pts > 0: st["today_wins"] += 1
            else:
                st["today_losses"] += 1
                st["losses_today"] += 1
            send_telegram(
                f"⚡ ORDER CLOSED — EARLY REVERSAL EXIT\n"
                f"Direction: BUY NIFTY | Time: {row['dt'].strftime('%H:%M')}\n"
                f"Entry: {st['active_entry']:.2f} | Exit: {c:.2f}\n"
                f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
            )
            st["active_dir"] = 0; st["be_moved"] = False

        elif t_mins >= 915:
            net_pts = (c - st["active_entry"]) - est_cost
            trade_pct = ((net_pts / st["active_entry"]) * 100.0) * 8.5
            st["cum_equity"] *= (1.0 + trade_pct / 100.0)
            st["today_net_pts"] += net_pts
            st["today_net_pct"] += trade_pct
            st["total_trades_all"] += 1
            if net_pts > 0: st["today_wins"] += 1
            else:
                st["today_losses"] += 1
                st["losses_today"] += 1
            icon = "🏁✅" if net_pts > 0 else "🏁❌"
            send_telegram(
                f"{icon} ORDER CLOSED — 3:15 PM EOD EXIT\n"
                f"Direction: BUY NIFTY\n"
                f"Entry: {st['active_entry']:.2f} | Exit: {c:.2f}\n"
                f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
            )
            st["active_dir"] = 0; st["be_moved"] = False

        elif max_r >= 1.00 and not st["be_moved"]:
            st["active_sl"] = max(st["active_sl"], st["active_entry"] + est_cost)
            st["be_moved"] = True
            send_telegram(
                f"🔒 SL MOVED TO BREAKEVEN (BUY — 1.0R REACHED)\n"
                f"Spot Peak: {st['peak_fav']:.2f} | Time: {row['dt'].strftime('%H:%M')}\n"
                f"New Safe SL (Cost): {st['active_sl']:.2f}\n"
                f"Holding 100% Risk-Free Till 3:15 PM EOD!"
            )

    elif st["active_dir"] == -1:
        st["peak_fav"] = min(st["peak_fav"], l)
        est_cost = 2.0 + (st["active_entry"] * 0.00036)
        max_r = (st["active_entry"] - st["peak_fav"]) / st["full_risk"]

        if h >= st["active_sl"]:
            exit_px = max(o, st["active_sl"])
            net_pts = (st["active_entry"] - exit_px) - est_cost
            trade_pct = ((net_pts / st["active_entry"]) * 100.0) * 8.5
            st["cum_equity"] *= (1.0 + trade_pct / 100.0)
            st["today_net_pts"] += net_pts
            st["today_net_pct"] += trade_pct
            st["total_trades_all"] += 1
            if net_pts > 0:
                st["today_wins"] += 1
            else:
                st["today_losses"] += 1
                st["losses_today"] += 1
            reason = "BREAKEVEN SL HIT (COST PROTECTED)" if st["be_moved"] else "INITIAL SL HIT (1-LOSS DAILY STOP ACTIVE)"
            icon = "🛡️" if st["be_moved"] else "❌"
            send_telegram(
                f"{icon} ORDER CLOSED — {reason}\n"
                f"Direction: SELL NIFTY | Time: {row['dt'].strftime('%H:%M')}\n"
                f"Entry: {st['active_entry']:.2f} | Exit: {exit_px:.2f}\n"
                f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
            )
            st["active_dir"] = 0; st["be_moved"] = False

        elif c < st["active_entry"] - (0.5 * st["full_risk"]) and (rp > 1.4 and cr > 0.75 and c > o):
            net_pts = (st["active_entry"] - c) - est_cost
            trade_pct = ((net_pts / st["active_entry"]) * 100.0) * 8.5
            st["cum_equity"] *= (1.0 + trade_pct / 100.0)
            st["today_net_pts"] += net_pts
            st["today_net_pct"] += trade_pct
            st["total_trades_all"] += 1
            if net_pts > 0: st["today_wins"] += 1
            else:
                st["today_losses"] += 1
                st["losses_today"] += 1
            send_telegram(
                f"⚡ ORDER CLOSED — EARLY REVERSAL EXIT\n"
                f"Direction: SELL NIFTY | Time: {row['dt'].strftime('%H:%M')}\n"
                f"Entry: {st['active_entry']:.2f} | Exit: {c:.2f}\n"
                f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
            )
            st["active_dir"] = 0; st["be_moved"] = False

        elif t_mins >= 915:
            net_pts = (st["active_entry"] - c) - est_cost
            trade_pct = ((net_pts / st["active_entry"]) * 100.0) * 8.5
            st["cum_equity"] *= (1.0 + trade_pct / 100.0)
            st["today_net_pts"] += net_pts
            st["today_net_pct"] += trade_pct
            st["total_trades_all"] += 1
            if net_pts > 0: st["today_wins"] += 1
            else:
                st["today_losses"] += 1
                st["losses_today"] += 1
            icon = "🏁✅" if net_pts > 0 else "🏁❌"
            send_telegram(
                f"{icon} ORDER CLOSED — 3:15 PM EOD EXIT\n"
                f"Direction: SELL NIFTY\n"
                f"Entry: {st['active_entry']:.2f} | Exit: {c:.2f}\n"
                f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
            )
            st["active_dir"] = 0; st["be_moved"] = False

        elif max_r >= 1.00 and not st["be_moved"]:
            st["active_sl"] = min(st["active_sl"], st["active_entry"] - est_cost)
            st["be_moved"] = True
            send_telegram(
                f"🔒 SL MOVED TO BREAKEVEN (SELL — 1.0R REACHED)\n"
                f"Spot Low: {st['peak_fav']:.2f} | Time: {row['dt'].strftime('%H:%M')}\n"
                f"New Safe SL (Cost): {st['active_sl']:.2f}\n"
                f"Holding 100% Risk-Free Till 3:15 PM EOD!"
            )

    # ---------------------------------------------------------
    # 2. PRE-ALERTS & ORDER ENTRIES (V104 FINAL LOCK: 9:20-2:55, LUNCH 12:30-1:00, >=1.0x ATR, 1-LOSS STOP)
    # ---------------------------------------------------------
    is_lunch = (750 <= t_mins < 780)
    bar_idx  = len(df) - 1

    if st["active_dir"] == 0 and 560 <= t_mins <= 895 and (not is_lunch) and st["trades_today"] < 2 and st["losses_today"] < 1 and st["or_high"] > 0:
        # BUY ENGINE
        bull_rec_ok = (body_ratio >= 0.50 and c_rng >= 0.85 * atr14 and cr > 0.60 and c > o)
        if st["bull_state"] == 0:
            if h > st["or_high"]:
                if h > st["bull_swing_high"]:
                    st["bull_swing_high"] = h; st["minor_swing_low"] = l
                else:
                    if l < st["minor_swing_low"] and st["bull_swing_high"] > st["or_high"]:
                        st["bull_state"] = 1; st["bull_sweep_low"] = l; st["bull_bars_in_sweep"] = 1
                        if c > st["minor_swing_low"] and bull_rec_ok:
                            st["bull_state"] = 2; st["bull_trigger_expiry"] = bar_idx + 10
                            send_telegram(f"⚠️ PRE-ALERT: NIFTY BUY SETUP READY!\nSweep Low: {st['bull_sweep_low']:.2f}\nWatching Clean Breakout Above: {st['bull_swing_high']:.2f}")
                    elif st["bull_swing_high"] > st["or_high"]:
                        if prev_row["high"] > prev_row["low"] and prev_row["close"] < prev_row["open"] and bull_rec_ok:
                            st["bull_state"] = 2; st["bull_sweep_low"] = min(float(prev_row["low"]), l); st["bull_trigger_expiry"] = bar_idx + 10
                            send_telegram(f"⚠️ PRE-ALERT: NIFTY BUY SETUP READY!\nSweep Low: {st['bull_sweep_low']:.2f}\nWatching Clean Breakout Above: {st['bull_swing_high']:.2f}")
        elif st["bull_state"] == 1:
            st["bull_sweep_low"] = min(st["bull_sweep_low"], l)
            st["bull_bars_in_sweep"] += 1
            if st["bull_bars_in_sweep"] > 4:
                st["bull_state"] = 0; st["bull_swing_high"] = -1.0
            elif c > st["minor_swing_low"]:
                if bull_rec_ok:
                    st["bull_state"] = 2; st["bull_trigger_expiry"] = bar_idx + 10
                    send_telegram(f"⚠️ PRE-ALERT: NIFTY BUY SETUP READY!\nSweep Low: {st['bull_sweep_low']:.2f}\nWatching Clean Breakout Above: {st['bull_swing_high']:.2f}")
                else:
                    st["bull_state"] = 0; st["bull_swing_high"] = -1.0
        elif st["bull_state"] == 2:
            st["bull_sweep_low"] = min(st["bull_sweep_low"], l)
            if bar_idx > st["bull_trigger_expiry"]:
                st["bull_state"] = 0; st["bull_swing_high"] = -1.0
            elif h > st["bull_swing_high"]:
                bo_ok = (c_rng >= 1.40 * atr14 and body_ratio >= 0.60 and c > st["bull_swing_high"] and c > o and cr >= 0.75)
                if bo_ok:
                    cand_entry = c
                    orig_r = cand_entry - (st["bull_sweep_low"] - 0.15 * atr14)
                    if orig_r >= 1.00 * atr14:
                        st["active_dir"] = 1; st["active_entry"] = cand_entry; st["full_risk"] = orig_r
                        st["active_sl"] = cand_entry - (0.90 * orig_r); st["peak_fav"] = h
                        st["be_moved"] = False; st["trades_today"] += 1; st["bull_state"] = 0
                        be_trig = cand_entry + (1.00 * orig_r)
                        send_telegram(
                            f"🟢 NEW ORDER SIGNAL — BUY NIFTY (V104 Final Lock)\n"
                            f"Time: {row['dt'].strftime('%H:%M')} IST\n"
                            f"Entry Price: {cand_entry:.2f}\n"
                            f"Stop Loss (90%): {st['active_sl']:.2f} (Risk: {cand_entry - st['active_sl']:.1f} pts)\n"
                            f"Breakeven Lock At: {be_trig:.2f} (1.0R) -> Hold Till 3:15 PM EOD"
                        )

        # SELL ENGINE
        if st["active_dir"] == 0:
            bear_rec_ok = (body_ratio >= 0.65 and c_rng >= 1.15 * atr14 and cr < 0.40 and c < o)
            if st["bear_state"] == 0:
                if l < st["or_low"]:
                    if l < st["bear_swing_low"]:
                        st["bear_swing_low"] = l; st["minor_swing_high"] = h
                    else:
                        if h > st["minor_swing_high"] and st["bear_swing_low"] < st["or_low"]:
                            st["bear_state"] = 1; st["bear_sweep_high"] = h; st["bear_bars_in_sweep"] = 1
                            if c < st["minor_swing_high"] and bear_rec_ok:
                                st["bear_state"] = 2; st["bear_trigger_expiry"] = bar_idx + 10
                                send_telegram(f"⚠️ PRE-ALERT: NIFTY SELL SETUP READY!\nSweep High: {st['bear_sweep_high']:.2f}\nWatching Clean Breakdown Below: {st['bear_swing_low']:.2f}")
                        elif st["bear_swing_low"] < st["or_low"]:
                            if prev_row["high"] > prev_row["low"] and prev_row["close"] > prev_row["open"] and bear_rec_ok:
                                st["bear_state"] = 2; st["bear_sweep_high"] = max(float(prev_row["high"]), h); st["bear_trigger_expiry"] = bar_idx + 10
                                send_telegram(f"⚠️ PRE-ALERT: NIFTY SELL SETUP READY!\nSweep High: {st['bear_sweep_high']:.2f}\nWatching Clean Breakdown Below: {st['bear_swing_low']:.2f}")
            elif st["bear_state"] == 1:
                st["bear_sweep_high"] = max(st["bear_sweep_high"], h)
                st["bear_bars_in_sweep"] += 1
                if st["bear_bars_in_sweep"] > 4:
                    st["bear_state"] = 0; st["bear_swing_low"] = 1e9
                elif c < st["minor_swing_high"]:
                    if bear_rec_ok:
                        st["bear_state"] = 2; st["bear_trigger_expiry"] = bar_idx + 10
                        send_telegram(f"⚠️ PRE-ALERT: NIFTY SELL SETUP READY!\nSweep High: {st['bear_sweep_high']:.2f}\nWatching Clean Breakdown Below: {st['bear_swing_low']:.2f}")
                    else:
                        st["bear_state"] = 0; st["bear_swing_low"] = 1e9
            elif st["bear_state"] == 2:
                st["bear_sweep_high"] = max(st["bear_sweep_high"], h)
                if bar_idx > st["bear_trigger_expiry"]:
                    st["bear_state"] = 0; st["bear_swing_low"] = 1e9
                elif l < st["bear_swing_low"]:
                    cand_entry = min(o, st["bear_swing_low"] - 0.5)
                    orig_r = (st["bear_sweep_high"] + 0.15 * atr14) - cand_entry
                    if orig_r >= 1.00 * atr14 and cr <= 0.30:
                        st["active_dir"] = -1; st["active_entry"] = cand_entry; st["full_risk"] = orig_r
                        st["active_sl"] = cand_entry + (0.90 * orig_r); st["peak_fav"] = l
                        st["be_moved"] = False; st["trades_today"] += 1; st["bear_state"] = 0
                        be_trig = cand_entry - (1.00 * orig_r)
                        send_telegram(
                            f"🔴 NEW ORDER SIGNAL — SELL NIFTY (V104 Final Lock)\n"
                            f"Time: {row['dt'].strftime('%H:%M')} IST\n"
                            f"Entry Price: {cand_entry:.2f}\n"
                            f"Stop Loss (90%): {st['active_sl']:.2f} (Risk: {st['active_sl'] - cand_entry:.1f} pts)\n"
                            f"Breakeven Lock At: {be_trig:.2f} (1.0R) -> Hold Till 3:15 PM EOD"
                        )

    # ---------------------------------------------------------
    # 3. 3:20 PM END-OF-DAY & CUMULATIVE RETURN REPORT
    # ---------------------------------------------------------
    if t_mins >= 920 and not st["eod_report_sent"]:
        st["eod_report_sent"] = True
        d_icon = "📈" if st["today_net_pts"] > 0 else ("📉" if st["today_net_pts"] < 0 else "➖")
        send_telegram(
            f"📊 END OF DAY REPORT ({day_str} — 3:20 PM)\n"
            f"{d_icon} Today's Trades: {st['trades_today']} ({st['today_wins']} W / {st['today_losses']} L)\n"
            f"Today's Net Pts: {st['today_net_pts']:+.2f} pts\n"
            f"Today's Net Return (8.5x): {st['today_net_pct']:+.2f}%\n"
            f"--------------------------\n"
            f"🏆 Cumulative Net Return: {st['cum_equity'] - 100.0:+.2f}%\n"
            f"Total Closed Trades: {st['total_trades_all']}"
        )

    st["last_processed_bar"] = bar_str
    save_state(st)

if __name__ == "__main__":
    print("🚀 Starting V104 Final Lock (+23,155% Zero-SMA) Telegram Bot Engine...")
    now = datetime.now(IST)
    cur_mins = now.hour * 60 + now.minute
    is_weekday = now.weekday() < 5
    is_market_hours = is_weekday and (550 <= cur_mins <= 930)

    if not is_market_hours:
        print("Outside market hours — sending V104 Final Lock verification check...")
        st = load_state()
        save_state(st)
        send_telegram(
            f"✅ V104 FINAL LOCK (+23,155% ZERO-SMA) VERIFIED & ONLINE!\n"
            f"Rules: 9:20-2:55 | Lunch 12:30-1:00 | >=1.0x ATR | 1.0R BE Hold EOD | 1-Loss Stop\n"
            f"Time: {now.strftime('%Y-%m-%d %H:%M IST')} | Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
        )
    else:
        while True:
            now = datetime.now(IST)
            if now.hour == 15 and now.minute >= 30:
                print("Market closed (3:30 PM IST). Exiting cleanly.")
                break
            try:
                process_latest_bar()
            except Exception as e:
                print("Loop error:", e)
            time.sleep(20)
