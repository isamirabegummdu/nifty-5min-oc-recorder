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

# GitHub Secrets Environment Variables
BOT_TOKEN   = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHANNEL_ID  = os.environ.get("TG_PURE_PA_CHANNEL_ID", "")
API_KEY     = os.environ.get("ANGEL_API_KEY", "")
CLIENT_ID   = os.environ.get("ANGEL_CLIENT_ID", "")
MPIN        = os.environ.get("ANGEL_MPIN", "")
TOTP_SECRET = os.environ.get("ANGEL_TOTP_SECRET", "")


def send_telegram(msg: str) -> bool:
    if not BOT_TOKEN or not CHANNEL_ID:
        print(f"[PURE-PA-DRYRUN]\n{msg}\n")
        return False
    url = "https://api." + "telegram.org/bot" + BOT_TOKEN + "/sendMessage"
    for _ in range(3):
        try:
            r = requests.post(url, json={"chat_id": CHANNEL_ID, "text": msg}, timeout=10)
            if r.status_code == 200:
                return True
        except Exception as e:
            print("Telegram error:", e)
            time.sleep(2)
    return False


def load_state() -> dict:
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
        "tr_swing_ext": 0.0,
        "tr_pb_ext": 0.0,
        "in_pb": False,
        "last_processed_bar": "",
        "today_net_pts": 0.0,
        "today_net_pct": 0.0,
        "today_wins": 0,
        "today_losses": 0,
        "cum_equity": 100.0,
        "total_trades_all": 0,
        "eod_report_sent": False,
    }
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                default_state.update(data)
        except Exception as e:
            print("State load warning:", e)
    return default_state


def save_state(st: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)


def get_angel_session():
    if not (SmartConnect and API_KEY and CLIENT_ID and MPIN and TOTP_SECRET):
        return None
    try:
        smart_api = SmartConnect(api_key=API_KEY)
        totp = pyotp.TOTP(TOTP_SECRET).now()
        data = smart_api.generateSession(CLIENT_ID, MPIN, totp)
        if data.get("status"):
            return smart_api
    except Exception as e:
        print("Angel One Login Error:", e)
    return None


def fetch_nifty_5m_bars(smart_api):
    now_ist = datetime.now(IST)
    if smart_api:
        try:
            from_dt = (now_ist - pd.Timedelta(days=4)).strftime("%Y-%m-%d 09:15")
            to_dt   = now_ist.strftime("%Y-%m-%d %H:%M")
            params = {
                "exchange": "NSE",
                "symboltoken": "99926000",  # NIFTY 50 Spot Index Token
                "interval": "FIVE_MINUTE",
                "fromdate": from_dt,
                "todate": to_dt,
            }
            res = smart_api.getCandleData(params)
            if res.get("status") and res.get("data"):
                cols = ["dt", "open", "high", "low", "close", "volume"]
                df = pd.DataFrame(res["data"], columns=cols)
                df["dt"] = pd.to_datetime(df["dt"]).dt.tz_localize(None)
                return df[["dt", "open", "high", "low", "close"]].dropna().reset_index(drop=True)
        except Exception as e:
            print("SmartAPI Candle Fallback to yfinance:", e)

    yf_df = yf.download("^NSEI", period="5d", interval="5m", progress=False)
    if yf_df is None or yf_df.empty:
        return None
    if isinstance(yf_df.columns, pd.MultiIndex):
        yf_df.columns = [c[0].lower() for c in yf_df.columns]
    else:
        yf_df.columns = [c.lower() for c in yf_df.columns]
    yf_df = yf_df.reset_index()
    dt_col = [c for c in yf_df.columns if "date" in c or "time" in c][0]
    dt_series = pd.to_datetime(yf_df[dt_col])
    if dt_series.dt.tz is not None:
        dt_series = dt_series.dt.tz_convert(IST).dt.tz_localize(None)
    yf_df["dt"] = dt_series
    return yf_df[["dt", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def process_latest_bar():
    st = load_state()
    smart_api = get_angel_session()
    df = fetch_nifty_5m_bars(smart_api)
    if df is None or len(df) < 30:
        return

    # Strictly process only COMPLETED 5-minute bars (Zero Look-Ahead)
    now_ist = datetime.now(IST)
    cur_slot = now_ist.replace(minute=(now_ist.minute // 5) * 5, second=0, microsecond=0).replace(tzinfo=None)
    df = df[df["dt"] < cur_slot].reset_index(drop=True)
    if len(df) < 25:
        return

    # Pure Price Action Candle Metrics
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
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

    # New Trading Day Reset
    if day_str != st["current_day"]:
        st.update({
            "current_day": day_str,
            "trades_today": 0,
            "losses_today": 0,
            "or_high": -1.0,
            "or_low": 1e9,
            "bull_state": 0,
            "bull_swing_high": -1.0,
            "minor_swing_low": 1e9,
            "bull_sweep_low": 1e9,
            "bull_bars_in_sweep": 0,
            "bear_state": 0,
            "bear_swing_low": 1e9,
            "minor_swing_high": -1.0,
            "bear_sweep_high": -1.0,
            "bear_bars_in_sweep": 0,
            "active_dir": 0,
            "be_moved": False,
            "in_pb": False,
            "today_net_pts": 0.0,
            "today_net_pct": 0.0,
            "today_wins": 0,
            "today_losses": 0,
            "eod_report_sent": False,
        })

    t_mins = row["dt"].hour * 60 + row["dt"].minute
    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    atr14, cr, rp = float(row["atr14"]), float(row["cr"]), float(row["rp"])
    c_rng = max(h - l, 0.05)
    body_ratio = abs(o - c) / c_rng

    # 9:15 AM Opening Range Bar (555 mins)
    if t_mins == 555:
        st["or_high"] = h
        st["or_low"]  = l
        st["last_processed_bar"] = bar_str
        save_state(st)
        return

    # ---------------------------------------------------------
    # 1. MANAGE OPEN POSITION
    # ---------------------------------------------------------
    if st["active_dir"] != 0:
        est_cost = 2.0 + (st["active_entry"] * 0.00036)  # 2.0 pts slippage + full Indian taxes

        if st["active_dir"] == 1:
            st["peak_fav"] = max(st["peak_fav"], h)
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
                reason = "TRAILING / BREAKEVEN SL HIT" if st["be_moved"] else "INITIAL SL HIT (1-LOSS DAILY STOP ACTIVE)"
                icon = "🛡️" if st["be_moved"] else "❌"
                send_telegram(
                    f"{icon} ORDER CLOSED — {reason}\n"
                    f"Direction: BUY NIFTY | Time: {row['dt'].strftime('%H:%M')} IST\n"
                    f"Entry: {st['active_entry']:.2f} | Exit: {exit_px:.2f}\n"
                    f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                    f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
                )
                st["active_dir"] = 0
                st["be_moved"] = False

            elif c > st["active_entry"] + (0.5 * st["full_risk"]) and (rp > 1.4 and cr < 0.25 and c < o):
                net_pts = (c - st["active_entry"]) - est_cost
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
                send_telegram(
                    f"⚡ ORDER CLOSED — EARLY REVERSAL EXIT\n"
                    f"Direction: BUY NIFTY | Time: {row['dt'].strftime('%H:%M')} IST\n"
                    f"Entry: {st['active_entry']:.2f} | Exit: {c:.2f}\n"
                    f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                    f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
                )
                st["active_dir"] = 0
                st["be_moved"] = False

            elif t_mins >= 915:
                net_pts = (c - st["active_entry"]) - est_cost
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
                icon = "🏁✅" if net_pts > 0 else "🏁❌"
                send_telegram(
                    f"{icon} ORDER CLOSED — 3:15 PM EOD EXIT\n"
                    f"Direction: BUY NIFTY\n"
                    f"Entry: {st['active_entry']:.2f} | Exit: {c:.2f}\n"
                    f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                    f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
                )
                st["active_dir"] = 0
                st["be_moved"] = False

            else:
                prev_sl = st["active_sl"]
                if not st["be_moved"] and max_r >= 1.00:
                    st["active_sl"] = max(st["active_sl"], st["active_entry"] + est_cost)
                    st["be_moved"] = True

                # Continuous 0.50x ATR Pullback/Sweep Trailing SL after 1.0R Breakeven
                if h > st["tr_swing_ext"]:
                    if st["in_pb"] and st["be_moved"]:
                        new_sl = st["tr_pb_ext"] - (0.50 * atr14)
                        if new_sl > st["active_sl"]:
                            st["active_sl"] = new_sl
                    st["tr_swing_ext"] = h
                    st["tr_pb_ext"] = l
                    st["in_pb"] = False
                else:
                    if l < st["tr_pb_ext"]:
                        st["tr_pb_ext"] = l
                    st["in_pb"] = True

                if st["active_sl"] > prev_sl + 1.0:
                    send_telegram(
                        f"🔒 SL UPDATED (BUY — BREAKEVEN / SWEEP TRAIL)\n"
                        f"Time: {row['dt'].strftime('%H:%M')} IST | Peak: {st['peak_fav']:.2f}\n"
                        f"New Safe SL: {st['active_sl']:.2f}"
                    )

        elif st["active_dir"] == -1:
            st["peak_fav"] = min(st["peak_fav"], l)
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
                reason = "BREAKEVEN SL HIT" if st["be_moved"] else "INITIAL SL HIT (1-LOSS DAILY STOP ACTIVE)"
                icon = "🛡️" if st["be_moved"] else "❌"
                send_telegram(
                    f"{icon} ORDER CLOSED — {reason}\n"
                    f"Direction: SELL NIFTY | Time: {row['dt'].strftime('%H:%M')} IST\n"
                    f"Entry: {st['active_entry']:.2f} | Exit: {exit_px:.2f}\n"
                    f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                    f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
                )
                st["active_dir"] = 0
                st["be_moved"] = False

            elif c < st["active_entry"] - (0.5 * st["full_risk"]) and (rp > 1.4 and cr > 0.75 and c > o):
                net_pts = (st["active_entry"] - c) - est_cost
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
                send_telegram(
                    f"⚡ ORDER CLOSED — EARLY REVERSAL EXIT\n"
                    f"Direction: SELL NIFTY | Time: {row['dt'].strftime('%H:%M')} IST\n"
                    f"Entry: {st['active_entry']:.2f} | Exit: {c:.2f}\n"
                    f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                    f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
                )
                st["active_dir"] = 0
                st["be_moved"] = False

            elif t_mins >= 915:
                net_pts = (st["active_entry"] - c) - est_cost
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
                icon = "🏁✅" if net_pts > 0 else "🏁❌"
                send_telegram(
                    f"{icon} ORDER CLOSED — 3:15 PM EOD EXIT\n"
                    f"Direction: SELL NIFTY\n"
                    f"Entry: {st['active_entry']:.2f} | Exit: {c:.2f}\n"
                    f"Net Pts: {net_pts:+.2f} pts ({trade_pct:+.2f}%)\n"
                    f"🏆 Cumulative Return: {st['cum_equity'] - 100.0:+.2f}%"
                )
                st["active_dir"] = 0
                st["be_moved"] = False

            else:
                if not st["be_moved"] and max_r >= 1.00:
                    st["active_sl"] = min(st["active_sl"], st["active_entry"] - est_cost)
                    st["be_moved"] = True
                    send_telegram(
                        f"🔒 SL MOVED TO BREAKEVEN (SELL — HOLD TO 3:15 PM EOD)\n"
                        f"Time: {row['dt'].strftime('%H:%M')} IST | Low: {st['peak_fav']:.2f}\n"
                        f"New Safe SL: {st['active_sl']:.2f}"
                    )

    # ---------------------------------------------------------
    # 2. ENTRY ENGINES (V136 #0: ALL-DAY BUY + AFTERNOON SELL 1:15-2:55 PM)
    # ---------------------------------------------------------
    is_lunch = (750 <= t_mins < 780)  # 12:30 PM - 1:00 PM IST Lunch Trap Block
    bar_idx  = len(df) - 1

    if (
        st["active_dir"] == 0
        and 560 <= t_mins <= 895
        and (not is_lunch)
        and st["trades_today"] < 2
        and st["losses_today"] < 1
        and st["or_high"] > 0
    ):
        # A. ALL-DAY BUY ENGINE (9:20 AM - 2:55 PM IST)
        bull_rec_ok = (body_ratio >= 0.50 and c_rng >= 0.85 * atr14 and cr > 0.60 and c > o)
        if st["bull_state"] == 0:
            if h > st["or_high"]:
                if h > st["bull_swing_high"]:
                    st["bull_swing_high"] = h
                    st["minor_swing_low"] = l
                else:
                    if l < st["minor_swing_low"] and st["bull_swing_high"] > st["or_high"]:
                        st["bull_state"] = 1
                        st["bull_sweep_low"] = l
                        st["bull_bars_in_sweep"] = 1
                        if c > st["minor_swing_low"] and bull_rec_ok:
                            st["bull_state"] = 2
                            st["bull_trigger_expiry"] = bar_idx + 10
                            send_telegram(
                                f"⚠️ PRE-ALERT: NIFTY BUY SETUP READY!\n"
                                f"Sweep Low: {st['bull_sweep_low']:.2f}\n"
                                f"Watching Clean Breakout Above: {st['bull_swing_high']:.2f}"
                            )
                    elif st["bull_swing_high"] > st["or_high"]:
                        if prev_row["high"] > prev_row["low"] and prev_row["close"] < prev_row["open"] and bull_rec_ok:
                            st["bull_state"] = 2
                            st["bull_sweep_low"] = min(float(prev_row["low"]), l)
                            st["bull_trigger_expiry"] = bar_idx + 10
                            send_telegram(
                                f"⚠️ PRE-ALERT: NIFTY BUY SETUP READY!\n"
                                f"Sweep Low: {st['bull_sweep_low']:.2f}\n"
                                f"Watching Clean Breakout Above: {st['bull_swing_high']:.2f}"
                            )
        elif st["bull_state"] == 1:
            st["bull_sweep_low"] = min(st["bull_sweep_low"], l)
            st["bull_bars_in_sweep"] += 1
            if st["bull_bars_in_sweep"] > 4:
                st["bull_state"] = 0
                st["bull_swing_high"] = -1.0
            elif c > st["minor_swing_low"]:
                if bull_rec_ok:
                    st["bull_state"] = 2
                    st["bull_trigger_expiry"] = bar_idx + 10
                    send_telegram(
                        f"⚠️ PRE-ALERT: NIFTY BUY SETUP READY!\n"
                        f"Sweep Low: {st['bull_sweep_low']:.2f}\n"
                        f"Watching Clean Breakout Above: {st['bull_swing_high']:.2f}"
                    )
                else:
                    st["bull_state"] = 0
                    st["bull_swing_high"] = -1.0
        elif st["bull_state"] == 2:
            st["bull_sweep_low"] = min(st["bull_sweep_low"], l)
            if bar_idx > st["bull_trigger_expiry"]:
                st["bull_state"] = 0
                st["bull_swing_high"] = -1.0
            elif h > st["bull_swing_high"]:
                bo_ok = (
                    c_rng >= 1.40 * atr14
                    and body_ratio >= 0.60
                    and c > st["bull_swing_high"]
                    and c > o
                    and cr >= 0.75
                )
                if bo_ok:
                    cand_entry = c
                    orig_r = cand_entry - (st["bull_sweep_low"] - 0.15 * atr14)
                    if orig_r >= 1.00 * atr14:
                        st["active_dir"] = 1
                        st["active_entry"] = cand_entry
                        st["full_risk"] = orig_r
                        st["active_sl"] = cand_entry - (0.90 * orig_r)
                        st["peak_fav"] = h
                        st["be_moved"] = False
                        st["trades_today"] += 1
                        st["bull_state"] = 0
                        st["tr_swing_ext"] = h
                        st["tr_pb_ext"] = l
                        st["in_pb"] = False
                        be_trig = cand_entry + (1.00 * orig_r)
                        send_telegram(
                            f"🟢 NEW ORDER SIGNAL — BUY NIFTY (100% Honest Bar-Close)\n"
                            f"Time: {row['dt'].strftime('%H:%M')} IST\n"
                            f"Entry Price: {cand_entry:.2f}\n"
                            f"Stop Loss (90%): {st['active_sl']:.2f} (Risk: {cand_entry - st['active_sl']:.1f} pts)\n"
                            f"Breakeven Lock At: {be_trig:.2f} (1.0R) -> 0.50x ATR Sweep Trail"
                        )

        # B. AFTERNOON INSTITUTIONAL SELL ENGINE (1:15 PM - 2:55 PM IST Only, Chase <= 0.60x ATR)
        if st["active_dir"] == 0:
            bear_rec_ok = (body_ratio >= 0.65 and c_rng >= 1.15 * atr14 and cr < 0.40 and c < o)
            if st["bear_state"] == 0:
                if l < st["or_low"]:
                    if l < st["bear_swing_low"]:
                        st["bear_swing_low"] = l
                        st["minor_swing_high"] = h
                    else:
                        if h > st["minor_swing_high"] and st["bear_swing_low"] < st["or_low"]:
                            st["bear_state"] = 1
                            st["bear_sweep_high"] = h
                            st["bear_bars_in_sweep"] = 1
                            if c < st["minor_swing_high"] and bear_rec_ok:
                                st["bear_state"] = 2
                                st["bear_trigger_expiry"] = bar_idx + 10
                        elif st["bear_swing_low"] < st["or_low"]:
                            if prev_row["high"] > prev_row["low"] and prev_row["close"] > prev_row["open"] and bear_rec_ok:
                                st["bear_state"] = 2
                                st["bear_sweep_high"] = max(float(prev_row["high"]), h)
                                st["bear_trigger_expiry"] = bar_idx + 10
            elif st["bear_state"] == 1:
                st["bear_sweep_high"] = max(st["bear_sweep_high"], h)
                st["bear_bars_in_sweep"] += 1
                if st["bear_bars_in_sweep"] > 4:
                    st["bear_state"] = 0
                    st["bear_swing_low"] = 1e9
                elif c < st["minor_swing_high"]:
                    if bear_rec_ok:
                        st["bear_state"] = 2
                        st["bear_trigger_expiry"] = bar_idx + 10
                    else:
                        st["bear_state"] = 0
                        st["bear_swing_low"] = 1e9
            elif st["bear_state"] == 2:
                st["bear_sweep_high"] = max(st["bear_sweep_high"], h)
                if bar_idx > st["bear_trigger_expiry"]:
                    st["bear_state"] = 0
                    st["bear_swing_low"] = 1e9
                elif l < st["bear_swing_low"]:
                    cand_entry = c
                    chase_dist = st["bear_swing_low"] - cand_entry
                    orig_r = (st["bear_sweep_high"] + 0.15 * atr14) - cand_entry
                    if (
                        t_mins >= 795
                        and (0.0 < chase_dist <= 0.60 * atr14)
                        and orig_r >= 1.00 * atr14
                        and cr <= 0.30
                    ):
                        st["active_dir"] = -1
                        st["active_entry"] = cand_entry
                        st["full_risk"] = orig_r
                        st["active_sl"] = cand_entry + (0.90 * orig_r)
                        st["peak_fav"] = l
                        st["be_moved"] = False
                        st["trades_today"] += 1
                        st["bear_state"] = 0
                        be_trig = cand_entry - (1.00 * orig_r)
                        send_telegram(
                            f"🔴 NEW ORDER SIGNAL — AFTERNOON SELL NIFTY (100% Honest Bar-Close)\n"
                            f"Time: {row['dt'].strftime('%H:%M')} IST\n"
                            f"Entry Price: {cand_entry:.2f}\n"
                            f"Stop Loss (90%): {st['active_sl']:.2f} (Risk: {st['active_sl'] - cand_entry:.1f} pts)\n"
                            f"Breakeven Lock At: {be_trig:.2f} (1.0R) -> Hold Till 3:15 PM EOD"
                        )

    # ---------------------------------------------------------
    # 3. 3:20 PM END-OF-DAY REPORT
    # ---------------------------------------------------------
    if t_mins >= 920 and not st["eod_report_sent"]:
        st["eod_report_sent"] = True
        if st["trades_today"] > 0:
            d_icon = "📈" if st["today_net_pts"] > 0 else "📉"
            send_telegram(
                f"📊 END OF DAY REPORT ({day_str} — 3:20 PM)\n"
                f"{d_icon} Today's Trades: {st['trades_today']} ({st['today_wins']} W / {st['today_losses']} L)\n"
                f"Today's Net Pts: {st['today_net_pts']:+.2f} pts\n"
                f"Today's Net Return (8.5x): {st['today_net_pct']:+.2f}%\n"
                f"--------------------------\n"
                f"🏆 Cumulative Net Return: {st['cum_equity'] - 100.0:+.2f}%"
            )

    st["last_processed_bar"] = bar_str
    save_state(st)


if __name__ == "__main__":
    print("🚀 Starting V136 #0 (100% Honest Bar-Close: All-Day BUY + Afternoon SELL) Telegram Bot...")
    now = datetime.now(IST)
    cur_mins = now.hour * 60 + now.minute
    is_weekday = now.weekday() < 5
    is_market_hours = is_weekday and (550 <= cur_mins <= 930)

    if not is_market_hours:
        st = load_state()
        save_state(st)
        send_telegram(
            f"✅ V136 #0 (100% HONEST BAR-CLOSE: BUY + AFTERNOON SELL) ONLINE!\n"
            f"Stats: 1.52 Net PF | -22.30% Max DD | 18.58% CAGR (~4 Trades/Month)\n"
            f"Time: {now.strftime('%Y-%m-%d %H:%M IST')} | Focus on TNPSC — Bot Watches Chart!"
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
