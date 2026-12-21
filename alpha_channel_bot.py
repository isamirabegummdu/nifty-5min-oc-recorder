import os
import glob
import json
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime
import pytz

# ==============================================================================
# 1. ISOLATED CONFIGURATION (உங்கள் பழைய சிஸ்டத்தைத் தொடாது!)
# ==============================================================================
IST = pytz.timezone("Asia/Kolkata")

TELEGRAM_BOT_TOKEN  = os.environ.get("TELEGRAM_BOT_TOKEN")
TG_ALPHA_CHANNEL_ID = os.environ.get("TG_ALPHA_CHANNEL_ID")

OC_DATA_DIR  = "option_chain_data"
STATE_FILE   = "alpha_channel_state.json"           # முற்றிலும் தனி State ஃபைல்
JOURNAL_FILE = "journal/alpha_channel_journal.csv"  # முற்றிலும் தனி Journal CSV

INITIAL_CAPITAL = 100000.0
LOT_SIZE        = 75
BROKERAGE_LOT   = 40.0

os.makedirs("journal", exist_ok=True)

def send_to_alpha_channel(message):
    if not TELEGRAM_BOT_TOKEN or not TG_ALPHA_CHANNEL_ID:
        print("Missing TELEGRAM_BOT_TOKEN or TG_ALPHA_CHANNEL_ID")
        return
    base = "https://" + "api." + "telegram.org"
    url = f"{base}/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TG_ALPHA_CHANNEL_ID,
        "text": message,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        print("Alpha Channel Telegram Status:", r.status_code)
    except Exception as e:
        print("Telegram Error:", e)

# ==============================================================================
# 2. LOAD LATEST SPOT & OPTION CHAIN DATA (READ-ONLY)
# ==============================================================================
def load_market_data():
    csv_files = sorted(glob.glob(os.path.join(OC_DATA_DIR, "*.csv")))
    if not csv_files:
        return None, None
        
    recent_files = csv_files[-3:]
    df_list = []
    for f in recent_files:
        try:
            temp = pd.read_csv(f)
            temp.columns = [c.strip().lower() for c in temp.columns]
            df_list.append(temp)
        except Exception as e:
            print(f"Skipping {f}: {e}")
            
    if not df_list:
        return None, None
        
    raw = pd.concat(df_list, ignore_index=True)
    dt_col = [c for c in raw.columns if 'date' in c or 'time' in c][0]
    raw['datetime'] = pd.to_datetime(raw[dt_col])
    raw.sort_values('datetime', inplace=True)
    
    spot_candidates = [c for c in raw.columns if c in ['spot', 'spot_price', 'underlying', 'nifty_spot', 'close']]
    if not spot_candidates:
        return None, None
    spot_col = spot_candidates[0]
    
    spot_series = raw.groupby('datetime')[spot_col].first().between_time('09:15', '15:29')
    if spot_series.empty:
        return None, None
        
    df_5m = spot_series.resample('5min', origin='start_day', offset='15min').ohlc().dropna()
    df_5m['date_str'] = df_5m.index.strftime('%Y-%m-%d')
    df_5m['time_mins'] = df_5m.index.hour * 60 + df_5m.index.minute
    df_5m['dow'] = df_5m.index.dayofweek
    
    # Causal Indicators (Zero Look-Ahead)
    df_5m['range']     = df_5m['high'] - df_5m['low']
    df_5m['avg_spd']   = df_5m['range'].rolling(10).mean().shift(1)
    df_5m['is_fast']   = df_5m['range'] >= (1.25 * df_5m['avg_spd'])
    df_5m['swing_mid'] = (df_5m['high'].shift(1).rolling(24).max() + df_5m['low'].shift(1).rolling(24).min()) / 2.0
    
    # Engine 2 Swing Indicators
    df_5m['avgRng75']  = df_5m['range'].rolling(75).mean().shift(1)
    df_5m['avgRng20']  = df_5m['range'].rolling(20).mean().shift(1)
    df_5m['clv5']      = np.where(df_5m['range'] > 0, (df_5m['close'] - df_5m['low']) / df_5m['range'], 0.5)
    df_5m['surgeR']    = np.where(df_5m['avgRng20'] > 0, df_5m['range'] / df_5m['avgRng20'], 1.0)
    df_5m['ema200']    = df_5m['close'].ewm(span=200, adjust=False).mean().shift(1)
    
    daily = df_5m.groupby('date_str').agg({'high': 'max', 'low': 'min', 'close': 'last'})
    df_5m['prev_close'] = df_5m['date_str'].map(daily['close'].shift(1))
    df_5m['prev_high']  = df_5m['date_str'].map(daily['high'].shift(1))
    df_5m['prev_low']   = df_5m['date_str'].map(daily['low'].shift(1))
    
    vix_cols = [c for c in raw.columns if 'vix' in c]
    if vix_cols:
        vix_map = raw.groupby(raw['datetime'].dt.strftime('%Y-%m-%d'))[vix_cols[0]].first()
        df_5m['open_vix'] = df_5m['date_str'].map(vix_map).ffill()
    else:
        df_5m['open_vix'] = 15.0
        
    return df_5m.dropna(subset=['avg_spd', 'swing_mid']), raw

def lookup_option_price(raw_oc, target_ts, strike, opt_type):
    if raw_oc is None or raw_oc.empty:
        return None
    sub = raw_oc.copy()
    if 'strike' in sub.columns:
        sub = sub[sub['strike'] == strike]
    type_cols = [c for c in sub.columns if c in ['option_type', 'type', 'instrument_type', 'cp']]
    if type_cols:
        sub = sub[sub[type_cols[0]].astype(str).str.upper().str.contains(opt_type)]
    if sub.empty:
        return None
        
    nearest_idx = (sub['datetime'] - target_ts).abs().argsort()[:1]
    row = sub.iloc[nearest_idx]
    
    if opt_type == "CE" and 'ce_ltp' in row.columns:
        return float(row['ce_ltp'].values[0])
    if opt_type == "PE" and 'pe_ltp' in row.columns:
        return float(row['pe_ltp'].values[0])
    for p_col in ['ltp', 'close', 'last_price', 'price']:
        if p_col in row.columns:
            return float(row[p_col].values[0])
    return None

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except:
            pass
    return {}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

# ==============================================================================
# 3. LIVE SIGNALS + EOD TRADING JOURNAL TO NEW CHANNEL
# ==============================================================================
def run_alpha_channel_bot(curr_mins):
    df_5m, raw_oc = load_market_data()
    if df_5m is None or df_5m.empty:
        return
        
    active_date = df_5m['date_str'].iloc[-1]
    today_df = df_5m[df_5m['date_str'] == active_date]
    
    state = load_state()
    if state.get("date") != active_date:
        state = {
            "date": active_date,
            "sent_alerts": [],
            "closed_trades": [],
            "eod_report_sent": False,
            "active_swing": state.get("active_swing", None)
        }

    def trigger_once(alert_key, msg_text):
        if alert_key not in state["sent_alerts"]:
            send_to_alpha_channel(msg_text)
            state["sent_alerts"].append(alert_key)

    # --- INTRADAY ENGINES: ENGINE 1A (15m ORB) & ENGINE 1C (1-Hr IB) ---
    def process_intraday(eng_id, eng_label, or_end_min, size_mult, ent_start, ent_end, max_risk=99.0):
        vix_val = today_df['open_vix'].iloc[0]
        if vix_val < 13.0:
            return
            
        or_df = today_df[(today_df['time_mins'] >= 555) & (today_df['time_mins'] < or_end_min)]
        if len(or_df) < 3:
            return
        or_h, or_l = or_df['high'].max(), or_df['low'].min()
        or_span = or_h - or_l
        
        post_df = today_df[today_df['time_mins'] >= or_end_min]
        if post_df.empty or or_span < size_mult * post_df['avg_spd'].iloc[0]:
            return
            
        day_o = or_df['open'].iloc[0]
        p_c, p_h, p_l = or_df['prev_close'].iloc[0], or_df['prev_high'].iloc[0], or_df['prev_low'].iloc[0]
        gap_pct = (day_o - p_c) / p_c * 100.0 if p_c > 0 else 0.0
        
        allow_l, allow_s, swept_l, swept_s = True, True, False, False
        swp_l, swp_h = np.inf, -np.inf
        pend_dir, pend_sl = 0, 0.0
        pos, ep, sl, ent_ts, grade, lots = 0, 0.0, 0.0, None, "", 1
        
        for idx, r in post_df.iterrows():
            t = r['time_mins']
            ts_str = idx.strftime("%H:%M")
            
            if pos == 1 and (r['low'] <= sl or t >= 915):
                reason = "SL Hit" if r['low'] <= sl else "3:15 PM EOD"
                spot_exit = sl if r['low'] <= sl else r['close']
                strike = round(ep / 50.0) * 50
                opt_ent = lookup_option_price(raw_oc, ent_ts, strike, "CE")
                opt_ext = lookup_option_price(raw_oc, idx, strike, "CE")
                pnl_rs = ((opt_ext - opt_ent) * lots * LOT_SIZE - (BROKERAGE_LOT * lots)) if (opt_ent and opt_ext) else ((spot_exit - ep) * 0.5 * lots * LOT_SIZE)
                
                trigger_once(f"{eng_id}_EXIT", (
                    f"🔔 *EXIT ALERT: {eng_label}*\n"
                    f"• Reason: `{reason}` at `{ts_str}`\n"
                    f"• Contract: `{strike} CE` ({lots} Lot)\n"
                    f"• Option Price: `₹{opt_ent}` ➔ `₹{opt_ext}`\n"
                    f"• Realized P&L: {'🟢' if pnl_rs>0 else '🔴'} *₹{pnl_rs:+,.2f}*"
                ))
                state["closed_trades"].append({
                    "Date": active_date, "Engine": eng_label, "Grade": grade, "Direction": "LONG",
                    "Contract": f"{strike} CE", "Lots": lots, "Opt_Entry": opt_ent, "Opt_Exit": opt_ext,
                    "Exit_Reason": reason, "Net_PnL_INR": round(pnl_rs, 2)
                })
                pos = 0
                break
                
            elif pos == -1 and (r['high'] >= sl or t >= 915):
                reason = "SL Hit" if r['high'] >= sl else "3:15 PM EOD"
                spot_exit = sl if r['high'] >= sl else r['close']
                strike = round(ep / 50.0) * 50
                opt_ent = lookup_option_price(raw_oc, ent_ts, strike, "PE")
                opt_ext = lookup_option_price(raw_oc, idx, strike, "PE")
                pnl_rs = ((opt_ext - opt_ent) * lots * LOT_SIZE - (BROKERAGE_LOT * lots)) if (opt_ent and opt_ext) else ((ep - spot_exit) * 0.5 * lots * LOT_SIZE)
                
                trigger_once(f"{eng_id}_EXIT", (
                    f"🔔 *EXIT ALERT: {eng_label}*\n"
                    f"• Reason: `{reason}` at `{ts_str}`\n"
                    f"• Contract: `{strike} PE` ({lots} Lot)\n"
                    f"• Option Price: `₹{opt_ent}` ➔ `₹{opt_ext}`\n"
                    f"• Realized P&L: {'🟢' if pnl_rs>0 else '🔴'} *₹{pnl_rs:+,.2f}*"
                ))
                state["closed_trades"].append({
                    "Date": active_date, "Engine": eng_label, "Grade": grade, "Direction": "SHORT",
                    "Contract": f"{strike} PE", "Lots": lots, "Opt_Entry": opt_ent, "Opt_Exit": opt_ext,
                    "Exit_Reason": reason, "Net_PnL_INR": round(pnl_rs, 2)
                })
                pos = 0
                break
                
            if pos == 0 and pend_dir != 0 and ent_start <= t <= ent_end:
                if pend_dir == 1 and r['close'] > or_h and r['close'] > r['swing_mid']:
                    sl_m = (r['close'] - pend_sl) / r['avg_spd']
                    if sl_m <= max_risk:
                        pos, ep, sl, ent_ts = 1, r['close'], pend_sl, idx
                        lots = 1
                        grade = "0.5X WEAK LONG" if ep > p_h else "1X STD LONG"
                        strike = round(ep / 50.0) * 50
                        opt_ent = lookup_option_price(raw_oc, idx, strike, "CE")
                        trigger_once(f"{eng_id}_ENTRY", (
                            f"🚀 *LIVE BUY SIGNAL: {eng_label}*\n"
                            f"• Alpha Grade: `{grade}`\n"
                            f"• Time: `{ts_str}` | Spot: `{ep:.2f}`\n"
                            f"• Action: BUY `{strike} CE` @ `₹{opt_ent}` ({lots} Lot)\n"
                            f"• Spot Stop-Loss: `{sl:.2f}` | Hold till `3:15 PM`"
                        ))
                elif pend_dir == -1 and r['close'] < or_l and r['close'] < r['swing_mid']:
                    sl_m = (pend_sl - r['close']) / r['avg_spd']
                    if sl_m <= max_risk:
                        pos, ep, sl, ent_ts = -1, r['close'], pend_sl, idx
                        is_alpha = (gap_pct < -0.25) or (sl_m <= 3.0) or (r['dow'] == 3) or (ep < p_l)
                        lots = 2 if is_alpha else 1
                        grade = "2X GOD-TIER SELL (4.4 PF)" if gap_pct < -0.25 else ("2X ALPHA SELL" if is_alpha else "1X STD SELL")
                        strike = round(ep / 50.0) * 50
                        opt_ent = lookup_option_price(raw_oc, idx, strike, "PE")
                        trigger_once(f"{eng_id}_ENTRY", (
                            f"🔻 *LIVE SELL SIGNAL: {eng_label}*\n"
                            f"• Alpha Grade: `{grade}`\n"
                            f"• Time: `{ts_str}` | Spot: `{ep:.2f}`\n"
                            f"• Action: BUY `{strike} PE` @ `₹{opt_ent}` ({lots} Lots)\n"
                            f"• Spot Stop-Loss: `{sl:.2f}` | Hold till `3:15 PM`"
                        ))
                pend_dir = 0
                
            if pos == 0:
                if allow_l:
                    retL = (or_h - r['low']) / or_span
                    if 0.30 <= retL <= 0.50: swept_l = True; swp_l = min(swp_l, r['low'])
                    elif retL > 0.50: allow_l = False
                if allow_s:
                    retS = (r['high'] - or_l) / or_span
                    if 0.30 <= retS <= 0.50: swept_s = True; swp_h = max(swp_h, r['high'])
                    elif retS > 0.50: allow_s = False
                if ent_start <= t <= ent_end and pend_dir == 0:
                    if allow_l and swept_l and r['is_fast'] and r['close'] > r['open'] and r['close'] > or_h:
                        pend_dir, pend_sl = 1, swp_l
                    elif allow_s and swept_s and r['is_fast'] and r['close'] < r['open'] and r['close'] < or_l:
                        pend_dir, pend_sl = -1, swp_h

    process_intraday("E1A", "Engine-1A (15m ORB)", 570, 1.80, 630, 840, 99.0)
    process_intraday("E1C", "Engine-1C (1Hr IB)",  615, 3.80, 630, 795, 6.0)

    # --- ENGINE 2: SUPPLY CANDLE SWING ALPHA ---
    act_sw = state.get("active_swing")
    if act_sw is not None:
        start_bars = act_sw.get("bars_before_today", 0)
        for bar_i, (idx, r) in enumerate(today_df.iterrows(), 1):
            total_held = start_bars + bar_i
            act_sw["bars_held"] = total_held
            if r['low'] <= act_sw['sl'] or total_held >= 75:
                reason = "Swing SL Hit" if r['low'] <= act_sw['sl'] else "75-Bar Swing Exit"
                spot_exit = act_sw['sl'] if r['low'] <= act_sw['sl'] else r['close']
                strike = act_sw['strike']
                opt_ent = act_sw['opt_entry']
                opt_ext = lookup_option_price(raw_oc, idx, strike, "CE")
                lots = act_sw['lots']
                pnl_rs = ((opt_ext - opt_ent) * lots * LOT_SIZE - (BROKERAGE_LOT * lots)) if (opt_ent and opt_ext) else ((spot_exit - act_sw['spot_entry']) * 0.5 * lots * LOT_SIZE)
                
                trigger_once(f"E2_EXIT_{act_sw['entry_ts']}", (
                    f"🔔 *SWING EXIT ALERT: Engine-2*\n"
                    f"• Reason: `{reason}` at `{idx.strftime('%H:%M')}`\n"
                    f"• Contract: `{strike} CE` ({lots} Lots)\n"
                    f"• Option Price: `₹{opt_ent}` ➔ `₹{opt_ext}`\n"
                    f"• Realized P&L: {'🟢' if pnl_rs>0 else '🔴'} *₹{pnl_rs:+,.2f}*"
                ))
                state["closed_trades"].append({
                    "Date": active_date, "Engine": "Engine-2 (Swing)", "Grade": act_sw['grade'], "Direction": "LONG",
                    "Contract": f"{strike} CE", "Lots": lots, "Opt_Entry": opt_ent, "Opt_Exit": opt_ext,
                    "Exit_Reason": reason, "Net_PnL_INR": round(pnl_rs, 2)
                })
                act_sw = None
                break
        if act_sw is not None and curr_mins >= 925:
            act_sw["bars_before_today"] = act_sw["bars_held"]
        state["active_swing"] = act_sw

    if state.get("active_swing") is None:
        sup5H, sup5L, sweepLow, sup5Bar, supDate, boPendIdx = np.nan, np.nan, np.nan, -1, "", -1
        for i in range(1, len(df_5m)):
            r = df_5m.iloc[i]
            r_prev = df_5m.iloc[i-1]
            idx = df_5m.index[i]
            is5mSupply = (r['close'] < r['open']) and (r['clv5'] < 0.30) and (r['range'] > 2.5 * r['avgRng75'])
            if is5mSupply:
                sup5H, sup5L, sweepLow, sup5Bar, supDate, boPendIdx = r['high'], r['low'], r['low'], i, r['date_str'], -1
            if not np.isnan(sup5H) and boPendIdx == -1:
                sweepLow = min(sweepLow, r['low'])
            sweepDist = sup5L - sweepLow
            validSweep = not np.isnan(sup5H) and (5.0 <= sweepDist <= 30.0)
            daysElapsed = 0 if r['date_str'] == supDate else 1
            regBO = (r_prev['close'] <= sup5H) and (r['open'] <= sup5H) and (r['close'] > sup5H)
            gapUpBO = (daysElapsed == 1) and (r_prev['close'] <= sup5H) and (r['open'] > sup5H) and (r['close'] > r['open'])
            rawBO = validSweep and (r['surgeR'] >= 1.20) and (i > sup5Bar) and (regBO or gapUpBO)
            
            if boPendIdx == -1 and rawBO:
                boPendIdx = i
            elif boPendIdx != -1 and i == boPendIdx + 1:
                if not np.isnan(sup5H) and (r['close'] > sup5H) and (r['low'] >= sup5H - 5.0) and r['date_str'] == active_date:
                    isGod = r['surgeR'] >= 1.80
                    isDeep = (sweepDist >= 15.0) and (r['time_mins'] <= 720 or r['close'] < r['ema200'])
                    lots = 2 if (isGod or isDeep) else 1
                    grade = "2X GOD-TIER SWING (4.46 PF)" if isGod else ("2X DEEP SWING ALPHA" if isDeep else "1X STD SWING")
                    strike = round(r['close'] / 50.0) * 50
                    opt_ent = lookup_option_price(raw_oc, idx, strike, "CE")
                    
                    trigger_once(f"E2_ENTRY_{idx}", (
                        f"🌟 *LIVE SWING BUY: Engine-2*\n"
                        f"• Alpha Grade: `{grade}`\n"
                        f"• Time: `{idx.strftime('%H:%M')}` | Spot: `{r['close']:.2f}`\n"
                        f"• Action: BUY `{strike} CE` @ `₹{opt_ent}` ({lots} Lots)\n"
                        f"• Spot SL: `{sweepLow:.2f}` | Max Hold: `75 Bars`"
                    ))
                    state["active_swing"] = {
                        "entry_ts": str(idx), "spot_entry": round(r['close'], 2), "sl": round(sweepLow, 2),
                        "strike": strike, "opt_entry": opt_ent, "lots": lots, "grade": grade,
                        "bars_before_today": 0, "bars_held": 0
                    }
                    break
                boPendIdx = -1

    # --- END OF DAY (3:30 PM+) PORTFOLIO REPORT TO NEW CHANNEL ---
    if curr_mins >= 930 and not state.get("eod_report_sent", False):
        if os.path.exists(JOURNAL_FILE):
            hist_df = pd.read_csv(JOURNAL_FILE)
            hist_df = hist_df[hist_df["Date"] != active_date]
        else:
            hist_df = pd.DataFrame()
            
        today_list = state["closed_trades"]
        full_df = pd.concat([hist_df, pd.DataFrame(today_list)], ignore_index=True) if today_list else hist_df
        full_df.to_csv(JOURNAL_FILE, index=False)
        
        today_pnl = sum(x["Net_PnL_INR"] for x in today_list)
        total_tr  = len(full_df)
        cum_pnl   = full_df["Net_PnL_INR"].sum() if total_tr > 0 else 0.0
        curr_cap  = INITIAL_CAPITAL + cum_pnl
        ret_pct   = (cum_pnl / INITIAL_CAPITAL) * 100.0
        
        if total_tr > 0:
            wins = full_df[full_df["Net_PnL_INR"] > 0]["Net_PnL_INR"]
            losses = full_df[full_df["Net_PnL_INR"] <= 0]["Net_PnL_INR"]
            wr = (len(wins) / total_tr) * 100.0
            pf = wins.sum() / abs(losses.sum()) if len(losses) > 0 and losses.sum() != 0 else 99.9
            eq = INITIAL_CAPITAL + full_df["Net_PnL_INR"].cumsum()
            max_dd_pct = ((eq - eq.cummax()).min() / eq.cummax().max()) * 100.0
        else:
            wr, pf, max_dd_pct = 0.0, 0.0, 0.0
            
        report = f"📊 *NIFTY 3-ENGINE ALPHA — DAILY JOURNAL*\n"
        report += f"📅 Date: `{active_date}`\n"
        report += "━━━━━━━━━━━━━━━━━━━━━━\n"
        if today_list:
            report += f"⚡ *TODAY'S CLOSED TRADES ({len(today_list)}):*\n"
            for i_t, tr in enumerate(today_list, 1):
                em = "🟢" if tr["Net_PnL_INR"] > 0 else "🔴"
                report += (
                    f"{i_t}. *{tr['Engine']}* (`{tr['Grade']}`)\n"
                    f"   • `{tr['Contract']}` ({tr['Lots']} Lot) | `₹{tr['Opt_Entry']}` ➔ `₹{tr['Opt_Exit']}`\n"
                    f"   • Exit: `{tr['Exit_Reason']}` | {em} *₹{tr['Net_PnL_INR']:+,.2f}*\n"
                )
        else:
            report += "😴 *TODAY'S TRADES:* No Trades Closed Today.\n"
            
        if state.get("active_swing"):
            sw = state["active_swing"]
            report += f"\n🌙 *OPEN OVERNIGHT SWING:* `{sw['strike']} CE` ({sw['lots']} Lots) | Entry: `₹{sw['opt_entry']}` | Spot SL: `{sw['sl']}`\n"
            
        report += "\n━━━━━━━━━━━━━━━━━━━━━━\n"
        report += f"💰 *TODAY'S NET P&L:* `₹{today_pnl:+,.2f}`\n"
        report += "━━━━━━━━━━━━━━━━━━━━━━\n"
        report += "📈 *CUMULATIVE PORTFOLIO PERFORMANCE:*\n"
        report += f"• Initial Capital  : `₹{INITIAL_CAPITAL:,.0f}`\n"
        report += f"• Current Capital  : *₹{curr_cap:,.2f}* (`{ret_pct:+.2f}%`)\n"
        report += f"• Total Trades     : `{total_tr}` | Win Rate: `{wr:.2f}%`\n"
        report += f"• Profit Factor    : `{pf:.2f}` | Max DD: `{max_dd_pct:.2f}%`\n"
        
        send_to_alpha_channel(report)
        state["eod_report_sent"] = True

    save_state(state)

if __name__ == "__main__":
    print("Starting 3-Engine ALPHA Live Channel Bot & Journal Loop...")
    start_ts = time.time()
    
    while True:
        now_ist = datetime.now(IST)
        curr_mins = now_ist.hour * 60 + now_ist.minute
        
        try:
            run_alpha_channel_bot(curr_mins)
        except Exception as e:
            print("Loop Error:", e)
            
        st = load_state()
        # மார்க்கெட் நேரம் முடிந்த பிறகோ (3:35 PM+) அல்லது இரவு நேர டெஸ்டிங்கின் போதோ உடனே வெளியேறுதல்
        if curr_mins >= 935 or curr_mins < 550:
            if not st.get("test_ping_sent", False):
                send_to_alpha_channel(
                    "✅ *3-ENGINE ALPHA CHANNEL CONNECTED!*\n"
                    f"• Date: `{now_ist.strftime('%Y-%m-%d %H:%M IST')}`\n"
                    "• Status: `Live Signals + 3:30 PM Daily Journal Active`\n"
                    "• Engines: `Mod-A (15m ORB) + Mod-C (1Hr IB) + Engine-2 (Swing)`"
                )
                st["test_ping_sent"] = True
                save_state(st)
            print("Outside market hours / EOD completed. Exiting cleanly.")
            break
            
        if (time.time() - start_ts) > (205 * 60):
            print("Session timeout reached. Handing over to next scheduled session.")
            break
            
        time.sleep(30)
