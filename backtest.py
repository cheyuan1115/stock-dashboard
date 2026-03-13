from __future__ import annotations
import pandas as pd
import numpy as np


def _simulate(df: pd.DataFrame, buy_signals: pd.Series, sell_signals: pd.Series) -> dict:
    initial = 10_000.0
    cash = initial
    shares = 0.0
    portfolio_values = []
    trades = []
    buy_price = None

    for i, (date, row) in enumerate(df.iterrows()):
        price = row["Close"]

        if buy_signals.iloc[i] and cash > 0 and shares == 0:
            shares = cash / price
            cash = 0.0
            buy_price = price
            trades.append({
                "日期": date.strftime("%Y-%m-%d"),
                "動作": "買入 🟢",
                "價格": f"${price:.2f}",
                "損益": "-",
            })
        elif sell_signals.iloc[i] and shares > 0:
            profit_pct = (price / buy_price - 1) * 100 if buy_price else 0
            cash = shares * price
            shares = 0.0
            trades.append({
                "日期": date.strftime("%Y-%m-%d"),
                "動作": "賣出 🔴",
                "價格": f"${price:.2f}",
                "損益": f"{profit_pct:+.1f}%",
            })
            buy_price = None

        portfolio_values.append(cash + shares * price)

    portfolio = pd.Series(portfolio_values, index=df.index)
    buy_hold = (df["Close"] / df["Close"].iloc[0]) * initial
    final_value = portfolio.iloc[-1]
    total_return = (final_value / initial - 1) * 100
    buy_hold_return = (buy_hold.iloc[-1] / initial - 1) * 100

    sell_trades = [t for t in trades if "賣出" in t["動作"]]
    winning = [t for t in sell_trades if float(t["損益"].replace("%", "")) > 0]
    win_rate = len(winning) / len(sell_trades) * 100 if sell_trades else 0

    rolling_max = portfolio.cummax()
    drawdown = (portfolio - rolling_max) / rolling_max * 100
    max_drawdown = drawdown.min()

    return {
        "total_return": total_return,
        "buy_hold_return": buy_hold_return,
        "win_rate": win_rate,
        "num_trades": len(sell_trades),
        "max_drawdown": max_drawdown,
        "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
        "trades": trades,
    }


# ── 1. 均值回歸 (RSI + MA 交叉) ───────────────────────────────────────────────
def strategy_mean_reversion(df: pd.DataFrame, params: dict) -> dict:
    """RSI 超賣買、超買賣，搭配短期 MA 交叉確認。適合震盪盤。"""
    buy_rsi  = params.get("buy_rsi_threshold", 35)
    sell_rsi = params.get("sell_rsi_threshold", 65)
    use_ma   = params.get("use_ma_cross", True)
    maf = f"MA{params.get('ma_fast', 5)}"
    mas = f"MA{params.get('ma_slow', 20)}"

    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        rsi = row["RSI"]
        if pd.isna(rsi):
            continue

        b = rsi < buy_rsi
        s = rsi > sell_rsi

        if use_ma and maf in df.columns and mas in df.columns:
            mf, ms = row.get(maf), row.get(mas)
            pmf, pms = prev.get(maf), prev.get(mas)
            if not any(v is None or (isinstance(v, float) and np.isnan(v)) for v in [mf, ms, pmf, pms]):
                b = b or ((pmf < pms) and (mf > ms))
                s = s or ((pmf > pms) and (mf < ms))

        buy_signals.iloc[i]  = b
        sell_signals.iloc[i] = s

    return _simulate(df, buy_signals, sell_signals)


# ── 2. 趨勢跟蹤 (MA20/MA60 黃金死亡交叉) ─────────────────────────────────────
def strategy_trend_following(df: pd.DataFrame) -> dict:
    """MA20 上穿 MA60 買，下穿賣。持倉時間長，適合長期上漲的成長股。"""
    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    if "MA20" not in df.columns or "MA60" not in df.columns:
        return _empty_result()

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        mf, ms, pmf, pms = row["MA20"], row["MA60"], prev["MA20"], prev["MA60"]
        if any(pd.isna(v) for v in [mf, ms, pmf, pms]):
            continue
        buy_signals.iloc[i]  = (pmf < pms) and (mf > ms)
        sell_signals.iloc[i] = (pmf > pms) and (mf < ms)

    return _simulate(df, buy_signals, sell_signals)


# ── 3. 動量突破 (價格突破近期高點 + 放量) ─────────────────────────────────────
def strategy_momentum_breakout(df: pd.DataFrame, lookback: int = 20) -> dict:
    """突破近 N 日最高點且放量才買，跌破近 N 日最低點賣。適合動量行情。"""
    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    for i in range(lookback + 1, len(df)):
        row = df.iloc[i]
        window = df.iloc[i - lookback - 1: i - 1]
        avg_vol = window["Volume"].mean()
        buy_signals.iloc[i]  = (row["Close"] > window["High"].max()) and (row["Volume"] > avg_vol * 1.2)
        sell_signals.iloc[i] = row["Close"] < window["Low"].min()

    return _simulate(df, buy_signals, sell_signals)


# ── 4. MACD 交叉 ───────────────────────────────────────────────────────────────
def strategy_macd(df: pd.DataFrame) -> dict:
    """MACD 線上穿 Signal 線買，下穿賣。動量指標，適合趨勢轉折點。"""
    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    if "MACD" not in df.columns or "MACD_Signal" not in df.columns:
        return _empty_result()

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        m, s, pm, ps = row["MACD"], row["MACD_Signal"], prev["MACD"], prev["MACD_Signal"]
        if any(pd.isna(v) for v in [m, s, pm, ps]):
            continue
        buy_signals.iloc[i]  = (pm < ps) and (m > s)
        sell_signals.iloc[i] = (pm > ps) and (m < s)

    return _simulate(df, buy_signals, sell_signals)


# ── 5. 布林通道反彈 ────────────────────────────────────────────────────────────
def strategy_bollinger(df: pd.DataFrame) -> dict:
    """觸碰布林下軌買，觸碰上軌賣。適合區間震盪股。"""
    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    if "BB_Upper" not in df.columns or "BB_Lower" not in df.columns:
        return _empty_result()

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        if any(pd.isna(v) for v in [row["BB_Upper"], row["BB_Lower"], row["Close"]]):
            continue
        # 收盤價從下軌下方回升 → 買
        buy_signals.iloc[i]  = (prev["Close"] <= prev["BB_Lower"]) and (row["Close"] > row["BB_Lower"])
        # 收盤價從上軌上方跌回 → 賣
        sell_signals.iloc[i] = (prev["Close"] >= prev["BB_Upper"]) and (row["Close"] < row["BB_Upper"])

    return _simulate(df, buy_signals, sell_signals)


# ── 6. RSI + 趨勢過濾 ─────────────────────────────────────────────────────────
def strategy_rsi_trend(df: pd.DataFrame) -> dict:
    """只在長期趨勢向上（收盤 > MA60）時，才進行 RSI 超賣買入。避免抄底跌跌不休的股票。"""
    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    if "RSI" not in df.columns or "MA60" not in df.columns:
        return _empty_result()

    for i in range(1, len(df)):
        row = df.iloc[i]
        rsi, ma60, close = row["RSI"], row["MA60"], row["Close"]
        if any(pd.isna(v) for v in [rsi, ma60]):
            continue
        trend_up = close > ma60          # 大趨勢向上
        buy_signals.iloc[i]  = trend_up and (rsi < 45)
        sell_signals.iloc[i] = (rsi > 70) or (close < ma60 * 0.97)

    return _simulate(df, buy_signals, sell_signals)


# ── 7. 追蹤止損 (Trailing Stop) ───────────────────────────────────────────────
def strategy_trailing_stop(df: pd.DataFrame, stop_pct: float = 0.12) -> dict:
    """買入後持續持有，只在從高點回撤 stop_pct 時才停損出場。
    讓獲利奔跑、避免頻繁賣出錯過牛市。適合單邊上漲的成長股。"""
    initial   = 10_000.0
    cash      = initial
    shares    = 0.0
    peak      = 0.0
    portfolio_values = []
    trades    = []
    buy_price = None
    in_market = False

    if "RSI" not in df.columns or "MA20" not in df.columns:
        return _empty_result()

    for i, (date, row) in enumerate(df.iterrows()):
        price = row["Close"]
        rsi   = row.get("RSI", 50)
        ma20  = row.get("MA20", price)
        ma60  = row.get("MA60", price)

        # 買入條件：RSI 超賣 或 MA 黃金交叉（任一訊號即可）
        buy_trigger = False
        if i > 0:
            prev = df.iloc[i - 1]
            pmf, pms = prev.get("MA20", price), prev.get("MA60", price)
            golden = (not pd.isna(pmf)) and (not pd.isna(pms)) and (pmf < pms) and (ma20 > ma60)
            buy_trigger = (not pd.isna(rsi) and rsi < 45) or golden

        if buy_trigger and cash > 0 and not in_market:
            shares    = cash / price
            cash      = 0.0
            peak      = price
            buy_price = price
            in_market = True
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "買入 🟢",
                           "價格": f"${price:.2f}", "損益": "-"})

        if in_market:
            peak = max(peak, price)
            drawdown_from_peak = (price - peak) / peak

            if drawdown_from_peak <= -stop_pct:          # 觸發追蹤止損
                profit_pct = (price / buy_price - 1) * 100
                cash      = shares * price
                shares    = 0.0
                in_market = False
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "停損 🔴",
                               "價格": f"${price:.2f}",
                               "損益": f"{profit_pct:+.1f}% (從高點跌 {drawdown_from_peak*100:.1f}%)"})
                buy_price = None
                peak      = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio = pd.Series(portfolio_values, index=df.index)
    buy_hold  = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return    = (portfolio.iloc[-1] / initial - 1) * 100
    buy_hold_return = (buy_hold.iloc[-1]  / initial - 1) * 100

    sell_trades = [t for t in trades if t["動作"] != "買入 🟢"]
    winning     = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate    = len(winning) / len(sell_trades) * 100 if sell_trades else 0

    rolling_max  = portfolio.cummax()
    max_drawdown = ((portfolio - rolling_max) / rolling_max * 100).min()

    return {
        "total_return": total_return, "buy_hold_return": buy_hold_return,
        "win_rate": win_rate, "num_trades": len(sell_trades),
        "max_drawdown": max_drawdown,
        "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
        "trades": trades,
    }


# ── 8. 自適應策略 (ADX 偵測趨勢/震盪，自動切換) ───────────────────────────────
def _calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    prev_high  = high.shift(1)
    prev_low   = low.shift(1)

    tr  = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    pdm = (high - prev_high).clip(lower=0).where(high - prev_high > prev_low - low, 0)
    ndm = (prev_low - low).clip(lower=0).where(prev_low - low > high - prev_high, 0)

    atr  = tr.ewm(alpha=1/period, adjust=False).mean()
    pdi  = 100 * pdm.ewm(alpha=1/period, adjust=False).mean() / atr
    ndi  = 100 * ndm.ewm(alpha=1/period, adjust=False).mean() / atr
    dx   = (100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)).fillna(0)
    adx  = dx.ewm(alpha=1/period, adjust=False).mean()
    return adx


def strategy_adaptive(df: pd.DataFrame, params: dict) -> dict:
    """ADX > 25 時用趨勢跟蹤（MA），ADX ≤ 25 時用均值回歸（RSI）。
    自動偵測市場狀態，強勢股不亂賣、震盪股勤進出。"""
    adx = _calc_adx(df)
    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    rsi_buy  = params.get("buy_rsi_threshold", 35)
    rsi_sell = params.get("sell_rsi_threshold", 65)

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        adx_val = adx.iloc[i]
        trending = (not pd.isna(adx_val)) and adx_val > 25

        if trending:
            # 趨勢模式：MA20/MA60 交叉
            mf, ms   = row.get("MA20"), row.get("MA60")
            pmf, pms = prev.get("MA20"), prev.get("MA60")
            if not any(v is None or (isinstance(v, float) and np.isnan(v)) for v in [mf, ms, pmf, pms]):
                buy_signals.iloc[i]  = (pmf < pms) and (mf > ms)
                sell_signals.iloc[i] = (pmf > pms) and (mf < ms)
        else:
            # 震盪模式：RSI
            rsi = row.get("RSI", 50)
            if not pd.isna(rsi):
                buy_signals.iloc[i]  = rsi < rsi_buy
                sell_signals.iloc[i] = rsi > rsi_sell

    return _simulate(df, buy_signals, sell_signals)


# ── 9. ATR 追蹤止損 ───────────────────────────────────────────────────────────
def strategy_atr_trailing(df: pd.DataFrame, atr_mult: float = 2.5) -> dict:
    """ATR 波動度追蹤止損：止損距離 = atr_mult × ATR，自動配合市場波動調整。
    波動大時止損寬（不被震出），波動小時止損緊（保護獲利）。"""
    if "ATR" not in df.columns or "RSI" not in df.columns:
        return _empty_result()

    initial   = 10_000.0
    cash      = initial
    shares    = 0.0
    stop_price = 0.0
    portfolio_values = []
    trades    = []
    buy_price = None

    for i, (date, row) in enumerate(df.iterrows()):
        price = row["Close"]
        atr   = row.get("ATR", price * 0.02)
        rsi   = row.get("RSI", 50)
        ma20  = row.get("MA20", price)
        ma60  = row.get("MA60", price)

        buy_trigger = False
        if i > 0 and pd.isna(atr) is False:
            prev = df.iloc[i - 1]
            pmf, pms = prev.get("MA20", price), prev.get("MA60", price)
            golden = not any(pd.isna(v) for v in [ma20, ma60, pmf, pms]) and (pmf < pms) and (ma20 > ma60)
            buy_trigger = (not pd.isna(rsi) and rsi < 45) or golden

        if buy_trigger and cash > 0 and shares == 0:
            shares     = cash / price
            cash       = 0.0
            buy_price  = price
            stop_price = price - atr_mult * atr
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "買入 🟢",
                           "價格": f"${price:.2f}", "損益": "-",
                           "止損位": f"${stop_price:.2f}"})

        if shares > 0:
            # 每日更新追蹤止損（只能往上調，不能往下）
            new_stop = price - atr_mult * atr
            stop_price = max(stop_price, new_stop)

            if price <= stop_price:
                profit_pct = (price / buy_price - 1) * 100
                cash   = shares * price
                shares = 0.0
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "ATR 停損 🔴",
                               "價格": f"${price:.2f}",
                               "損益": f"{profit_pct:+.1f}%",
                               "止損位": f"${stop_price:.2f}"})
                buy_price = stop_price = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio       = pd.Series(portfolio_values, index=df.index)
    buy_hold        = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return    = (portfolio.iloc[-1] / initial - 1) * 100
    buy_hold_return = (buy_hold.iloc[-1] / initial - 1) * 100

    sell_trades = [t for t in trades if t["動作"] != "買入 🟢"]
    winning     = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate    = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()

    return {
        "total_return": total_return, "buy_hold_return": buy_hold_return,
        "win_rate": win_rate, "num_trades": len(sell_trades),
        "max_drawdown": max_drawdown,
        "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
        "trades": trades,
    }


# ── 10. 多因子大盤過濾 ─────────────────────────────────────────────────────────
def strategy_market_filter(df: pd.DataFrame, params: dict) -> dict:
    """整合多個變因的策略：
    買入條件：① 大盤上升趨勢(SPY>MA50) ② VIX 不高於 25 ③ OBV 上升 ④ RSI 未超買 ⑤ 個股在 MA60 之上
    賣出條件：① 大盤轉為下降趨勢 ② ATR 追蹤止損觸發 ③ RSI 超買且 OBV 下降
    """
    needed = ["SPY_Uptrend", "VIX_High", "OBV", "OBV_MA20", "RSI", "MA60", "ATR"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    initial    = 10_000.0
    cash       = initial
    shares     = 0.0
    stop_price = 0.0
    portfolio_values = []
    trades     = []
    buy_price  = None
    atr_mult   = params.get("atr_mult", 2.5)
    rsi_sell   = params.get("sell_rsi_threshold", 70)

    for i, (date, row) in enumerate(df.iterrows()):
        price       = row["Close"]
        atr         = row.get("ATR", price * 0.02) or price * 0.02
        spy_up      = bool(row.get("SPY_Uptrend", True))
        vix_high    = bool(row.get("VIX_High", False))
        obv_rising  = row["OBV"] > row["OBV_MA20"]
        rsi         = row.get("RSI", 50) or 50
        ma60        = row.get("MA60", price) or price
        above_ma60  = price > ma60

        # 買入：五個條件都滿足
        buy_ok = spy_up and (not vix_high) and obv_rising and (rsi < 65) and above_ma60
        if i > 0:
            prev = df.iloc[i - 1]
            pmf  = prev.get("MA20", price)
            pms  = prev.get("MA60", price)
            mf   = row.get("MA20", price)
            ms   = row.get("MA60", price)
            golden = not any(pd.isna(v) for v in [mf, ms, pmf, pms]) and (pmf < pms) and (mf > ms)
            rsi_dip = rsi < 38
            buy_trigger = buy_ok and (golden or rsi_dip)
        else:
            buy_trigger = False

        if buy_trigger and cash > 0 and shares == 0:
            shares     = cash / price
            cash       = 0.0
            buy_price  = price
            stop_price = price - atr_mult * atr
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "買入 🟢",
                           "價格": f"${price:.2f}", "損益": "-"})

        if shares > 0:
            new_stop   = price - atr_mult * atr
            stop_price = max(stop_price, new_stop)

            # 賣出：大盤轉跌 OR ATR 止損 OR RSI 超買+OBV 下降
            sell_ok = (not spy_up) or (price <= stop_price) or (rsi > rsi_sell and not obv_rising)
            if sell_ok:
                profit_pct = (price / buy_price - 1) * 100
                cash   = shares * price
                shares = 0.0
                reason = "大盤轉跌" if not spy_up else ("ATR止損" if price <= stop_price else "RSI超買+量縮")
                trades.append({"日期": date.strftime("%Y-%m-%d"),
                               "動作": f"賣出({reason}) 🔴",
                               "價格": f"${price:.2f}",
                               "損益": f"{profit_pct:+.1f}%"})
                buy_price = stop_price = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio       = pd.Series(portfolio_values, index=df.index)
    buy_hold        = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return    = (portfolio.iloc[-1] / initial - 1) * 100
    buy_hold_return = (buy_hold.iloc[-1] / initial - 1) * 100

    sell_trades  = [t for t in trades if "賣出" in t["動作"]]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()

    return {
        "total_return": total_return, "buy_hold_return": buy_hold_return,
        "win_rate": win_rate, "num_trades": len(sell_trades),
        "max_drawdown": max_drawdown,
        "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
        "trades": trades,
    }


# ── 11. KD + MFI 複合策略 ──────────────────────────────────────────────────────
def strategy_kd_mfi(df: pd.DataFrame) -> dict:
    """KD 黃金交叉（動能轉多）+ MFI 量能確認（資金未過熱）。
    買入：%K 上穿 %D 且 MFI < 60（量能健康流入）
    賣出：%K 下穿 %D 或 MFI > 80（資金過熱出場）"""
    needed = ["KD_K", "KD_D", "MFI"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        k, d   = row["KD_K"],  row["KD_D"]
        pk, pd_ = prev["KD_K"], prev["KD_D"]
        mfi    = row["MFI"]

        if any(pd.isna(v) for v in [k, d, pk, pd_, mfi]):
            continue

        kd_golden = (pk < pd_) and (k > d)
        kd_death  = (pk > pd_) and (k < d)

        buy_signals.iloc[i]  = kd_golden and (mfi < 60)
        sell_signals.iloc[i] = kd_death or (mfi > 80)

    return _simulate(df, buy_signals, sell_signals)


# ── 12. KD + MFI + 利率過濾 ────────────────────────────────────────────────────
def strategy_rate_aware(df: pd.DataFrame) -> dict:
    """加入利率環境過濾：利率高且上升時降低進場意願。
    買入：KD 黃金交叉 + MFI < 55 + 非利率逆風環境
    賣出：KD 死亡交叉 或 MFI > 75 或 利率逆風觸發止損"""
    needed = ["KD_K", "KD_D", "MFI", "MA20"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        k, d    = row["KD_K"],  row["KD_D"]
        pk, pd_ = prev["KD_K"], prev["KD_D"]
        mfi     = row["MFI"]
        # 利率逆風：殖利率上升中 且 偏高（>4.5%）
        tnx_headwind = bool(row.get("TNX_Rising", False)) and bool(row.get("TNX_High", False))

        if any(pd.isna(v) for v in [k, d, pk, pd_, mfi]):
            continue

        kd_golden = (pk < pd_) and (k > d)
        kd_death  = (pk > pd_) and (k < d)

        # 利率逆風時，只在 MFI < 45 才進場（更保守）
        mfi_buy_thresh = 45 if tnx_headwind else 55
        buy_signals.iloc[i]  = kd_golden and (mfi < mfi_buy_thresh) and not tnx_headwind
        sell_signals.iloc[i] = kd_death or (mfi > 75)

    return _simulate(df, buy_signals, sell_signals)


# ── 13. 均線多頭排列持倉 ───────────────────────────────────────────────────────
def strategy_ma_alignment(df: pd.DataFrame) -> dict:
    """【新思路①】MA5>MA20>MA60 三線齊升才持倉，任何一線翻空立刻出場。
    不預測轉折點，只在結構確認時持倉。適合強勢成長股的大波段。"""
    needed = ["MA5", "MA20", "MA60"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)
    in_market    = False

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        m5, m20, m60 = row["MA5"], row["MA20"], row["MA60"]
        pm5, pm20, pm60 = prev["MA5"], prev["MA20"], prev["MA60"]

        if any(pd.isna(v) for v in [m5, m20, m60, pm5, pm20, pm60]):
            continue

        aligned_now  = (m5  > m20)  and (m20  > m60)
        aligned_prev = (pm5 > pm20) and (pm20 > pm60)

        if not in_market and aligned_now and not aligned_prev:
            buy_signals.iloc[i] = True
            in_market = True
        elif in_market and not aligned_now:
            sell_signals.iloc[i] = True
            in_market = False

    return _simulate(df, buy_signals, sell_signals)


# ── 14. 高點突破動能策略 ────────────────────────────────────────────────────────
def strategy_breakout_momentum(df: pd.DataFrame, lookback: int = 50, stop_pct: float = 0.15) -> dict:
    """【新思路②】創近50日收盤新高+放量，才確認進場。
    用15%寬追蹤止損，不被短期震盪洗出，讓動能完整發揮。"""
    initial    = 10_000.0
    cash       = initial
    shares     = 0.0
    peak       = 0.0
    portfolio_values = []
    trades     = []
    buy_price  = None
    in_market  = False

    for i, (date, row) in enumerate(df.iterrows()):
        price = row["Close"]

        buy_trigger = False
        if i >= lookback and not in_market:
            window    = df.iloc[i - lookback: i]
            highest   = window["Close"].max()
            avg_vol   = window["Volume"].mean()
            # 創新高 + 放量 + 在 MA20 之上
            ma20 = row.get("MA20", price)
            buy_trigger = (
                price > highest and
                row["Volume"] > avg_vol * 1.3 and
                not pd.isna(ma20) and price > ma20
            )

        if buy_trigger:
            shares    = cash / price
            cash      = 0.0
            peak      = price
            buy_price = price
            in_market = True
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "買入 🟢",
                           "價格": f"${price:.2f}", "損益": "-"})

        if in_market:
            peak = max(peak, price)
            drawdown = (price - peak) / peak
            if drawdown <= -stop_pct:
                profit_pct = (price / buy_price - 1) * 100
                cash      = shares * price
                shares    = 0.0
                in_market = False
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "止損 🔴",
                               "價格": f"${price:.2f}", "損益": f"{profit_pct:+.1f}%"})
                buy_price = peak = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    sell_trades  = [t for t in trades if t["動作"] != "買入 🟢"]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 15. 波動率自適應止損 ────────────────────────────────────────────────────────
def strategy_volatility_adaptive(df: pd.DataFrame) -> dict:
    """【新思路③】根據股票自身波動度動態調整追蹤止損寬度。
    低波動股（ATR_Pct < 2%）用緊止損保利；高波動股（ATR_Pct > 4%）用寬止損不被震出。
    進場：MA多頭排列（MA20>MA60）且 KD 超賣回升（%K 從 <30 往上穿越 %D）"""
    needed = ["MA20", "MA60", "KD_K", "KD_D", "ATR_Pct", "ATR"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    initial    = 10_000.0
    cash       = initial
    shares     = 0.0
    stop_price = 0.0
    portfolio_values = []
    trades     = []
    buy_price  = None

    # 用整段數據的 ATR_Pct 中位數判斷這支股票的波動屬性
    med_atr_pct = df["ATR_Pct"].median()
    if med_atr_pct < 2.0:
        atr_mult = 2.0      # 低波動：緊止損（MSFT、AAPL 穩定型）
    elif med_atr_pct < 4.0:
        atr_mult = 3.0      # 中波動：標準（GOOG、NVDA）
    else:
        atr_mult = 4.5      # 高波動：超寬止損（TSLA 極端波動型）

    for i, (date, row) in enumerate(df.iterrows()):
        price    = row["Close"]
        atr      = row.get("ATR", price * 0.02) or price * 0.02
        ma20     = row.get("MA20", price)
        ma60     = row.get("MA60", price)
        k        = row.get("KD_K", 50)
        d        = row.get("KD_D", 50)

        buy_trigger = False
        if i > 0:
            prev = df.iloc[i - 1]
            pk, pd_ = prev.get("KD_K", 50), prev.get("KD_D", 50)
            trend_ok  = not pd.isna(ma20) and not pd.isna(ma60) and ma20 > ma60
            kd_cross  = (pk < pd_) and (k > d) and (pk < 35)  # 從超賣區交叉
            buy_trigger = trend_ok and kd_cross

        if buy_trigger and cash > 0 and shares == 0:
            shares     = cash / price
            cash       = 0.0
            buy_price  = price
            stop_price = price - atr_mult * atr
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "買入 🟢",
                           "價格": f"${price:.2f}", "損益": f"-（止損倍數 {atr_mult}×ATR）"})

        if shares > 0:
            new_stop   = price - atr_mult * atr
            stop_price = max(stop_price, new_stop)
            if price <= stop_price:
                profit_pct = (price / buy_price - 1) * 100
                cash   = shares * price
                shares = 0.0
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "自適應止損 🔴",
                               "價格": f"${price:.2f}", "損益": f"{profit_pct:+.1f}%"})
                buy_price = stop_price = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    sell_trades  = [t for t in trades if t["動作"] != "買入 🟢"]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 16. KD 入場 + ATR 追蹤止損出場 ────────────────────────────────────────────
def strategy_kd_entry_atr_exit(df: pd.DataFrame) -> dict:
    """【組合策略①】取 KD 最強的入場訊號 + ATR 最強的出場機制。
    買入：KD 黃金交叉（%K 上穿 %D）且 MFI < 65
    出場：ATR 追蹤止損（2.5×ATR）—— 讓獲利自然奔跑，不被小波動震出"""
    needed = ["KD_K", "KD_D", "MFI", "ATR"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    initial    = 10_000.0
    cash       = initial
    shares     = 0.0
    stop_price = 0.0
    atr_mult   = 2.5
    portfolio_values = []
    trades     = []
    buy_price  = None

    for i, (date, row) in enumerate(df.iterrows()):
        price = row["Close"]
        atr   = row.get("ATR", price * 0.02) or price * 0.02
        k, d  = row.get("KD_K", 50), row.get("KD_D", 50)
        mfi   = row.get("MFI", 50) or 50

        # 入場：KD 黃金交叉 + MFI 未過熱
        buy_trigger = False
        if i > 0:
            prev = df.iloc[i - 1]
            pk, pd_ = prev.get("KD_K", 50), prev.get("KD_D", 50)
            if not any(pd.isna(v) for v in [k, d, pk, pd_]):
                kd_golden = (pk < pd_) and (k > d)
                buy_trigger = kd_golden and (mfi < 65)

        if buy_trigger and cash > 0 and shares == 0:
            shares     = cash / price
            cash       = 0.0
            buy_price  = price
            stop_price = price - atr_mult * atr
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "買入 🟢",
                           "價格": f"${price:.2f}", "損益": "-"})

        if shares > 0:
            new_stop   = price - atr_mult * atr
            stop_price = max(stop_price, new_stop)
            if price <= stop_price:
                profit_pct = (price / buy_price - 1) * 100
                cash   = shares * price
                shares = 0.0
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "ATR 止損 🔴",
                               "價格": f"${price:.2f}", "損益": f"{profit_pct:+.1f}%"})
                buy_price = stop_price = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    sell_trades  = [t for t in trades if t["動作"] != "買入 🟢"]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 14. 布林下軌 + MFI 確認 ────────────────────────────────────────────────────
def strategy_bollinger_mfi(df: pd.DataFrame) -> dict:
    """【組合策略②】布林下軌出現反彈訊號，且 MFI 顯示資金未過度流出時才買。
    買入：收盤從布林下軌回升 + MFI < 45（輕度超賣，資金即將回流）
    賣出：布林上軌回落 或 MFI > 75（資金過熱）"""
    needed = ["BB_Upper", "BB_Lower", "MFI"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        if any(pd.isna(v) for v in [row["BB_Upper"], row["BB_Lower"], row["Close"], row["MFI"]]):
            continue
        bb_bounce = (prev["Close"] <= prev["BB_Lower"]) and (row["Close"] > row["BB_Lower"])
        bb_exit   = (prev["Close"] >= prev["BB_Upper"]) and (row["Close"] < row["BB_Upper"])
        buy_signals.iloc[i]  = bb_bounce and (row["MFI"] < 45)
        sell_signals.iloc[i] = bb_exit or (row["MFI"] > 75)

    return _simulate(df, buy_signals, sell_signals)


# ── 15. 三策略多數決投票 ────────────────────────────────────────────────────────
def strategy_vote(df: pd.DataFrame) -> dict:
    """【組合策略③】MA趨勢、KD、布林三個策略各自投票，2票以上才執行。
    買入：(MA上升趨勢) + (KD黃金交叉) + (布林下軌回升) 三者中至少 2 個成立
    賣出：三者中至少 2 個發出賣出訊號"""
    needed = ["MA20", "MA60", "KD_K", "KD_D", "BB_Upper", "BB_Lower"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        buy_votes = sell_votes = 0

        # 票 1：MA 趨勢（MA20 穿越 MA60）
        mf, ms, pmf, pms = row["MA20"], row["MA60"], prev["MA20"], prev["MA60"]
        if not any(pd.isna(v) for v in [mf, ms, pmf, pms]):
            if (pmf < pms) and (mf > ms): buy_votes  += 1
            if (pmf > pms) and (mf < ms): sell_votes += 1
            # MA 持倉中的趨勢維持也算買入票
            if mf > ms: buy_votes += 0.5

        # 票 2：KD
        k, d, pk, pd_ = row["KD_K"], row["KD_D"], prev["KD_K"], prev["KD_D"]
        if not any(pd.isna(v) for v in [k, d, pk, pd_]):
            if (pk < pd_) and (k > d): buy_votes  += 1
            if (pk > pd_) and (k < d): sell_votes += 1
            if k < 25: buy_votes  += 0.5   # KD 超賣加碼
            if k > 75: sell_votes += 0.5   # KD 超買加碼

        # 票 3：布林
        if not any(pd.isna(v) for v in [row["BB_Upper"], row["BB_Lower"], row["Close"]]):
            bb_bounce = (prev["Close"] <= prev["BB_Lower"]) and (row["Close"] > row["BB_Lower"])
            bb_exit   = (prev["Close"] >= prev["BB_Upper"]) and (row["Close"] < row["BB_Upper"])
            if bb_bounce: buy_votes  += 1
            if bb_exit:   sell_votes += 1

        buy_signals.iloc[i]  = buy_votes  >= 2
        sell_signals.iloc[i] = sell_votes >= 2

    return _simulate(df, buy_signals, sell_signals)


# ── 新思路①：VIX 恐慌逢低買進 ────────────────────────────────────────────────
def strategy_vix_dip(df: pd.DataFrame) -> dict:
    """市場最恐慌的時候往往是最佳買點（逆向思維）。
    買入：VIX 高恐慌（>25）且股價從近20日高點回撤超過 10%
    賣出：VIX 恢復正常（<20）且股價已回升至進場價之上，或回撤再擴大 >20% 止損
    邏輯：別人恐懼我貪婪，用恐慌指數定義進場時機，而非技術圖形"""
    if "VIX_High" not in df.columns:
        return _empty_result()

    initial = 10_000.0
    cash = initial
    shares = 0.0
    portfolio_values = []
    trades = []
    buy_price = None

    for i, (date, row) in enumerate(df.iterrows()):
        price    = row["Close"]
        vix_high = bool(row.get("VIX_High", False))

        buy_trigger = False
        if i >= 20 and shares == 0:
            recent_high = df["Close"].iloc[i - 20: i].max()
            pullback    = (price - recent_high) / recent_high   # 負數 = 下跌幅度
            buy_trigger = vix_high and pullback <= -0.10         # VIX高+回撤超10%

        if buy_trigger and cash > 0:
            shares    = cash / price
            cash      = 0.0
            buy_price = price
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "恐慌買入 🟢",
                           "價格": f"${price:.2f}", "損益": "-"})

        if shares > 0:
            profit_pct    = (price / buy_price - 1) * 100
            stop_hit      = profit_pct <= -20                    # 硬止損 -20%
            vix_recovered = (not vix_high) and profit_pct > 0   # 恐慌消退且獲利
            if stop_hit or vix_recovered:
                cash   = shares * price
                shares = 0.0
                reason = "止損" if stop_hit else "恐慌消退"
                trades.append({"日期": date.strftime("%Y-%m-%d"),
                               "動作": f"{reason} 🔴",
                               "價格": f"${price:.2f}",
                               "損益": f"{profit_pct:+.1f}%"})
                buy_price = None

        portfolio_values.append(cash + shares * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    sell_trades  = [t for t in trades if t["動作"] != "恐慌買入 🟢"]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 新思路②：乖離率均值回歸 ──────────────────────────────────────────────────
def strategy_ma_deviation(df: pd.DataFrame, threshold: float = 0.12) -> dict:
    """股價跌離長期均線越深，回歸的力道越強。
    買入：收盤價低於 MA60 超過 12%（深度回調，不是一般小跌）
    賣出：收盤價回升至 MA60（均值回歸完成出場）
    邏輯：跟 RSI/KD 不同，用絕對價格距離而非相對動量，對大跌最有效"""
    if "MA60" not in df.columns:
        return _empty_result()

    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        close, ma60 = row["Close"], row["MA60"]
        if pd.isna(ma60):
            continue
        deviation = (close - ma60) / ma60   # 負數 = 低於均線
        prev_dev  = (prev["Close"] - prev["MA60"]) / prev["MA60"] if not pd.isna(prev["MA60"]) else 0

        # 跌破門檻才進場（要夠深才算真回調）
        buy_signals.iloc[i]  = deviation <= -threshold and prev_dev > -threshold
        # 股價回到 MA60 就出場
        sell_signals.iloc[i] = deviation >= 0 and prev_dev < 0

    return _simulate(df, buy_signals, sell_signals)


# ── 新思路③：動能轉向策略 ────────────────────────────────────────────────────
def strategy_momentum_shift(df: pd.DataFrame, period: int = 21) -> dict:
    """不預測底部，等動能確認反轉才進場。
    買入：21日報酬率從負值轉為正值（動能由跌轉漲確認）
    賣出：21日報酬率從正值轉為負值（動能由漲轉跌）
    邏輯：不用任何振盪指標，只看價格動能的方向轉換"""
    close    = df["Close"]
    momentum = close.pct_change(period) * 100   # N日報酬率

    buy_signals  = pd.Series(False, index=df.index)
    sell_signals = pd.Series(False, index=df.index)

    for i in range(period + 1, len(df)):
        curr_mom = momentum.iloc[i]
        prev_mom = momentum.iloc[i - 1]
        if pd.isna(curr_mom) or pd.isna(prev_mom):
            continue
        buy_signals.iloc[i]  = (prev_mom <= 0) and (curr_mom > 0)
        sell_signals.iloc[i] = (prev_mom >= 0) and (curr_mom < 0)

    return _simulate(df, buy_signals, sell_signals)


# ── 🔥 多因子評分策略 ────────────────────────────────────────────────────────
def strategy_multifactor_score(df: pd.DataFrame) -> dict:
    """【複雜①】五維評分系統：MA趨勢、KD動能、MFI資金流、大盤環境、ATR波動度。
    每個維度 0~1 分，滿分 5 分，總分 ≥ 3.5 才進場，跌到 2 分以下出場。
    比單一指標更穩健，各維度互補，避免假訊號。"""
    needed = ["MA5", "MA20", "MA60", "KD_K", "KD_D", "MFI", "ATR_Pct"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    initial    = 10_000.0
    cash       = initial
    shares     = 0.0
    stop_price = 0.0
    atr_mult   = 2.5
    portfolio_values = []
    trades     = []
    buy_price  = None

    for i, (date, row) in enumerate(df.iterrows()):
        price = row["Close"]
        atr   = row.get("ATR", price * 0.02) or price * 0.02

        score = 0.0
        # ① MA 趨勢（多頭排列得最高分）
        m5, m20, m60 = row.get("MA5", price), row.get("MA20", price), row.get("MA60", price)
        if not any(pd.isna(v) for v in [m5, m20, m60]):
            if m5 > m20 > m60:
                score += 1.0
            elif m20 > m60:
                score += 0.5

        # ② KD 動能
        k, d = row.get("KD_K", 50), row.get("KD_D", 50)
        if not any(pd.isna(v) for v in [k, d]):
            if k < 50 and k > d:      # 低位黃金交叉（最強）
                score += 1.0
            elif k > d:               # 高位黃金交叉（較弱）
                score += 0.5
            elif k < 25:              # 超賣但未交叉，加分
                score += 0.3

        # ③ MFI 資金流量
        mfi = row.get("MFI", 50) or 50
        if not pd.isna(mfi):
            if 25 < mfi < 65:         # 資金健康流入
                score += 1.0
            elif mfi <= 25:           # 超賣，潛在反彈
                score += 0.5
            elif mfi < 75:            # 輕微過熱但可接受
                score += 0.3

        # ④ 大盤環境
        spy_up   = bool(row.get("SPY_Uptrend", True))
        vix_high = bool(row.get("VIX_High", False))
        if spy_up and not vix_high:
            score += 1.0
        elif spy_up:
            score += 0.5

        # ⑤ ATR 波動度（波動不能太大，太大說明風險高）
        atr_pct = row.get("ATR_Pct", 3.0) or 3.0
        if not pd.isna(atr_pct):
            if atr_pct < 2.5:         # 低波動，安全
                score += 1.0
            elif atr_pct < 5.0:       # 中波動
                score += 0.5

        buy_trigger = score >= 3.5 and i > 0
        sell_trigger = score < 2.0

        if buy_trigger and cash > 0 and shares == 0:
            shares     = cash / price
            cash       = 0.0
            buy_price  = price
            stop_price = price - atr_mult * atr
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": f"買入 🟢（評分{score:.1f}）",
                           "價格": f"${price:.2f}", "損益": "-"})

        if shares > 0:
            new_stop   = price - atr_mult * atr
            stop_price = max(stop_price, new_stop)
            if sell_trigger or price <= stop_price:
                profit_pct = (price / buy_price - 1) * 100
                cash   = shares * price
                shares = 0.0
                reason = f"評分跌至{score:.1f}" if sell_trigger else "ATR止損"
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": f"賣出({reason}) 🔴",
                               "價格": f"${price:.2f}", "損益": f"{profit_pct:+.1f}%"})
                buy_price = stop_price = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    sell_trades  = [t for t in trades if "買入" not in t["動作"]]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 🔥 市場狀態切換策略 ───────────────────────────────────────────────────────
def strategy_regime_switch(df: pd.DataFrame) -> dict:
    """【複雜②】自動偵測三種市場狀態，套用不同邏輯：
    ▶ 牛市（ADX>25 且 SPY上升）：趨勢跟蹤，MA20>MA60 持倉，快止損（6%）
    ▶ 震盪（ADX≤25 且 VIX正常）：KD 均值回歸，超賣買超買賣
    ▶ 熊市（VIX高恐慌 或 SPY下降）：逆向思維，恐慌買入，VIX正常出場
    """
    adx = _calc_adx(df)

    initial    = 10_000.0
    cash       = initial
    shares     = 0.0
    peak       = 0.0
    portfolio_values = []
    trades     = []
    buy_price  = None
    regime_str = "未知"

    for i, (date, row) in enumerate(df.iterrows()):
        price    = row["Close"]
        adx_val  = adx.iloc[i] if not pd.isna(adx.iloc[i]) else 15
        spy_up   = bool(row.get("SPY_Uptrend", True))
        vix_high = bool(row.get("VIX_High", False))

        # 市場狀態判斷
        if adx_val > 25 and spy_up and not vix_high:
            regime = "bull"
        elif vix_high or not spy_up:
            regime = "bear"
        else:
            regime = "range"

        buy_trigger  = False
        sell_trigger = False

        if i > 0:
            prev  = df.iloc[i - 1]
            if regime == "bull":
                # 牛市：MA20>MA60 黃金交叉才買
                m20, m60   = row.get("MA20", price),  row.get("MA60", price)
                pm20, pm60 = prev.get("MA20", price), prev.get("MA60", price)
                if not any(pd.isna(v) for v in [m20, m60, pm20, pm60]):
                    buy_trigger  = (pm20 < pm60) and (m20 > m60)
                    sell_trigger = (pm20 > pm60) and (m20 < m60)
                # 附加：牛市中若回撤超6%也出場
                if shares > 0 and peak > 0 and (price - peak) / peak <= -0.06:
                    sell_trigger = True

            elif regime == "range":
                # 震盪：KD 均值回歸
                k, d   = row.get("KD_K", 50),  row.get("KD_D", 50)
                pk, pd_ = prev.get("KD_K", 50), prev.get("KD_D", 50)
                if not any(pd.isna(v) for v in [k, d, pk, pd_]):
                    buy_trigger  = (pk < pd_) and (k > d) and k < 40
                    sell_trigger = (pk > pd_) and (k < d) and k > 60

            elif regime == "bear":
                # 熊市逆向：VIX恐慌+回撤>10%買，恐慌消退出場
                if i >= 20:
                    recent_high  = df["Close"].iloc[i - 20: i].max()
                    pullback     = (price - recent_high) / recent_high
                    buy_trigger  = vix_high and pullback <= -0.10
                sell_trigger = (not vix_high) and (buy_price is not None) and price > (buy_price or price)

        if buy_trigger and cash > 0 and shares == 0:
            shares    = cash / price
            cash      = 0.0
            peak      = price
            buy_price = price
            regime_str = {"bull": "牛市趨勢", "range": "震盪KD", "bear": "恐慌逆向"}[regime]
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": f"買入({regime_str}) 🟢",
                           "價格": f"${price:.2f}", "損益": "-"})

        if shares > 0:
            peak = max(peak, price)
            if sell_trigger:
                profit_pct = (price / buy_price - 1) * 100
                cash   = shares * price
                shares = 0.0
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": f"賣出({regime_str}) 🔴",
                               "價格": f"${price:.2f}", "損益": f"{profit_pct:+.1f}%"})
                buy_price = peak = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    sell_trades  = [t for t in trades if "買入" not in t["動作"]]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 🔥 分批停利策略 ───────────────────────────────────────────────────────────
def strategy_pyramid_exit(df: pd.DataFrame) -> dict:
    """【複雜③】分批出場，讓贏家充分奔跑：
    進場：KD黃金交叉 且 MA20>MA60（趨勢+動能雙確認）
    出場分三批：
      ① +15% 出 1/3 倉（鎖定利潤，降低心理壓力）
      ② +30% 再出 1/3 倉（繼續讓剩餘獲利奔跑）
      ③ 最後 1/3 用 ATR×2.5 追蹤止損（贏到最後一刻）
    這樣的分批出場能在趨勢延續時獲得最大收益。
    """
    needed = ["KD_K", "KD_D", "MA20", "MA60", "ATR"]
    for col in needed:
        if col not in df.columns:
            return _empty_result()

    initial    = 10_000.0
    cash       = initial
    # 三批持倉 (0=未持有)
    tranche    = [0.0, 0.0, 0.0]   # shares in each tranche
    atr_mult   = 2.5
    stop_price = 0.0
    portfolio_values = []
    trades     = []
    buy_price  = None
    exited_1   = False
    exited_2   = False

    def total_shares():
        return sum(tranche)

    for i, (date, row) in enumerate(df.iterrows()):
        price = row["Close"]
        atr   = row.get("ATR", price * 0.02) or price * 0.02

        # 買入條件：KD黃金交叉 + MA20>MA60
        buy_trigger = False
        if i > 0 and total_shares() == 0:
            prev = df.iloc[i - 1]
            k, d   = row.get("KD_K", 50), row.get("KD_D", 50)
            pk, pd_ = prev.get("KD_K", 50), prev.get("KD_D", 50)
            m20, m60 = row.get("MA20", price), row.get("MA60", price)
            if not any(pd.isna(v) for v in [k, d, pk, pd_, m20, m60]):
                kd_golden = (pk < pd_) and (k > d)
                trend_ok  = m20 > m60
                buy_trigger = kd_golden and trend_ok

        if buy_trigger and cash > 0:
            # 全倉買入，分成三份追蹤
            total_inv = cash / price
            tranche   = [total_inv / 3, total_inv / 3, total_inv / 3]
            cash      = 0.0
            buy_price = price
            stop_price = price - atr_mult * atr
            exited_1  = False
            exited_2  = False
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "買入(三批) 🟢",
                           "價格": f"${price:.2f}", "損益": "-"})

        if total_shares() > 0 and buy_price:
            profit_pct = (price / buy_price - 1) * 100
            new_stop   = price - atr_mult * atr
            stop_price = max(stop_price, new_stop)

            # ① 第一批：+15% 出場
            if not exited_1 and profit_pct >= 15.0 and tranche[0] > 0:
                cash    += tranche[0] * price
                gain     = profit_pct
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "分批1/3出場 🔴",
                               "價格": f"${price:.2f}", "損益": f"{gain:+.1f}% (+15%觸發)"})
                tranche[0] = 0.0
                exited_1   = True

            # ② 第二批：+30% 出場
            if not exited_2 and profit_pct >= 30.0 and tranche[1] > 0:
                cash    += tranche[1] * price
                gain     = profit_pct
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "分批2/3出場 🔴",
                               "價格": f"${price:.2f}", "損益": f"{gain:+.1f}% (+30%觸發)"})
                tranche[1] = 0.0
                exited_2   = True

            # ③ 第三批：ATR追蹤止損
            if tranche[2] > 0 and price <= stop_price:
                cash    += tranche[2] * price
                gain     = profit_pct
                trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": "最後1/3 ATR止損 🔴",
                               "價格": f"${price:.2f}", "損益": f"{gain:+.1f}%"})
                tranche[2] = 0.0

            # 全部出清：重置狀態
            if total_shares() == 0:
                buy_price  = None
                stop_price = 0.0
                exited_1   = exited_2 = False

        portfolio_values.append(cash + total_shares() * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    # 計算勝率（每個完整進出場視為一筆交易）
    sell_trades  = [t for t in trades if "買入" not in t["動作"]]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 🔥 市場狀態切換入場 + 12% 追蹤止損出場 ────────────────────────────────────
def strategy_regime_trailing(df: pd.DataFrame, stop_pct: float = 0.12) -> dict:
    """【組合】結合兩個最強策略的核心優勢：
    ▶ 入場：市場狀態切換（在對的環境用對的訊號）
        - 牛市（ADX>25 + SPY上升）：MA20 上穿 MA60 黃金交叉
        - 震盪市（ADX≤25）        ：KD 黃金交叉（%K<40 超賣區）
        - 熊市（VIX高 或 SPY跌）  ：恐慌逢低買入（回撤>10%）
    ▶ 出場：統一用 12% 追蹤止損
        - 比市場狀態切換的 6% 止損更寬，不被震盪洗出
        - 比固定持有更聰明，真正下跌才出場
    ▶ 邏輯：選對市場環境入場，然後給趨勢足夠空間奔跑"""
    adx = _calc_adx(df)

    initial    = 10_000.0
    cash       = initial
    shares     = 0.0
    peak       = 0.0
    portfolio_values = []
    trades     = []
    buy_price  = None
    entry_info = ""

    for i, (date, row) in enumerate(df.iterrows()):
        price    = row["Close"]
        adx_val  = adx.iloc[i] if not pd.isna(adx.iloc[i]) else 15.0
        spy_up   = bool(row.get("SPY_Uptrend", True))
        vix_high = bool(row.get("VIX_High", False))

        # ── 市場狀態判斷 ──
        if adx_val > 25 and spy_up and not vix_high:
            regime = "bull"
        elif vix_high or not spy_up:
            regime = "bear"
        else:
            regime = "range"

        # ── 入場訊號（每種市場狀態不同條件）──
        buy_trigger = False
        if i > 0 and shares == 0:
            prev = df.iloc[i - 1]

            if regime == "bull":
                # 牛市：等 MA 黃金交叉確認趨勢已轉多
                m20, m60   = row.get("MA20", price),  row.get("MA60", price)
                pm20, pm60 = prev.get("MA20", price), prev.get("MA60", price)
                if not any(pd.isna(v) for v in [m20, m60, pm20, pm60]):
                    buy_trigger = (pm20 < pm60) and (m20 > m60)
                    entry_info  = "牛市 MA黃金交叉"

            elif regime == "range":
                # 震盪：KD 超賣區黃金交叉
                k,  d   = row.get("KD_K", 50),  row.get("KD_D", 50)
                pk, pd_ = prev.get("KD_K", 50), prev.get("KD_D", 50)
                if not any(pd.isna(v) for v in [k, d, pk, pd_]):
                    if (pk < pd_) and (k > d) and pk < 40:
                        buy_trigger = True
                        entry_info  = f"震盪 KD交叉({pk:.0f})"

            elif regime == "bear":
                # 熊市：恐慌逢低（別人恐懼我貪婪）
                if i >= 20:
                    recent_high = df["Close"].iloc[i - 20: i].max()
                    pullback    = (price - recent_high) / recent_high
                    if vix_high and pullback <= -0.10:
                        buy_trigger = True
                        entry_info  = f"熊市 恐慌逢低({pullback*100:.1f}%)"

        if buy_trigger and cash > 0:
            shares    = cash / price
            cash      = 0.0
            peak      = price
            buy_price = price
            trades.append({"日期": date.strftime("%Y-%m-%d"),
                           "動作": f"買入({entry_info}) 🟢",
                           "價格": f"${price:.2f}", "損益": "-"})

        # ── 出場：12% 追蹤止損 ──
        if shares > 0:
            peak = max(peak, price)
            drawdown_from_peak = (price - peak) / peak
            if drawdown_from_peak <= -stop_pct:
                profit_pct = (price / buy_price - 1) * 100
                cash   = shares * price
                shares = 0.0
                trades.append({"日期": date.strftime("%Y-%m-%d"),
                               "動作": f"追蹤止損({drawdown_from_peak*100:.1f}%) 🔴",
                               "價格": f"${price:.2f}",
                               "損益": f"{profit_pct:+.1f}%"})
                buy_price = peak = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    sell_trades  = [t for t in trades if "買入" not in t["動作"]]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 💎A：相同入場 + 大盤順風自適應止損寬度 ──────────────────────────────────
def strategy_regime_atr_trailing(df: pd.DataFrame, atr_mult: float = 2.5) -> dict:
    """【💎進化A】入場邏輯與 追蹤止損12% 完全相同（不延誤），只改出場寬度：
    ▶ 牛市（SPY上升 且 ADX>20 且 VIX正常）→ 15% 追蹤止損（讓趨勢跑更遠）
    ▶ 熊市（SPY下降 或 VIX>25）           → 9%  追蹤止損（快速保住資本）
    ▶ 震盪/中性                            → 12% 追蹤止損（與原版相同）
    市場好時給更多空間，市場差時快逃。"""
    adx = _calc_adx(df)

    initial    = 10_000.0
    cash       = initial
    shares     = 0.0
    peak       = 0.0
    portfolio_values = []
    trades     = []
    buy_price  = None
    cur_stop_pct = 0.12

    for i, (date, row) in enumerate(df.iterrows()):
        price    = row["Close"]
        adx_val  = adx.iloc[i] if not pd.isna(adx.iloc[i]) else 15.0
        spy_up   = bool(row.get("SPY_Uptrend", True))
        vix_high = bool(row.get("VIX_High", False))

        # 決定目前市場狀態對應的止損寬度
        if adx_val > 20 and spy_up and not vix_high:
            stop_pct = 0.15    # 牛市：寬
        elif (not spy_up) or vix_high:
            stop_pct = 0.09    # 熊市：緊
        else:
            stop_pct = 0.12    # 中性：原版

        # ── 入場（與 追蹤止損12% 完全一致）──
        buy_trigger = False
        if i > 0 and shares == 0:
            prev  = df.iloc[i - 1]
            rsi   = row.get("RSI", 50)
            ma20  = row.get("MA20", price)
            ma60  = row.get("MA60", price)
            pmf   = prev.get("MA20", price)
            pms   = prev.get("MA60", price)
            golden = (not any(pd.isna(v) for v in [ma20, ma60, pmf, pms])) and (pmf < pms) and (ma20 > ma60)
            buy_trigger = (not pd.isna(rsi) and rsi < 45) or golden

        if buy_trigger and cash > 0:
            shares        = cash / price
            cash          = 0.0
            peak          = price
            buy_price     = price
            cur_stop_pct  = stop_pct
            trades.append({"日期": date.strftime("%Y-%m-%d"),
                           "動作": f"買入(止損{stop_pct*100:.0f}%) 🟢",
                           "價格": f"${price:.2f}", "損益": "-"})

        # ── 出場：追蹤止損（寬度隨市場狀態更新）──
        if shares > 0:
            peak = max(peak, price)
            # 若市場轉壞，收緊止損（但不往下調整峰值）
            cur_stop_pct = stop_pct
            drawdown = (price - peak) / peak
            if drawdown <= -cur_stop_pct:
                profit_pct = (price / buy_price - 1) * 100
                cash   = shares * price
                shares = 0.0
                trades.append({"日期": date.strftime("%Y-%m-%d"),
                               "動作": f"止損({drawdown*100:.1f}%) 🔴",
                               "價格": f"${price:.2f}",
                               "損益": f"{profit_pct:+.1f}%"})
                buy_price = peak = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    sell_trades  = [t for t in trades if "買入" not in t["動作"]]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 💎B：相同入場 + 止損出場後快速再入場 ─────────────────────────────────────
def strategy_regime_pyramid_up(df: pd.DataFrame, stop_pct: float = 0.12) -> dict:
    """【💎進化B】入場邏輯與 追蹤止損12% 完全相同，加入「假止損防護」機制：
    ▶ 入場：RSI<45 或 MA黃金交叉（與 追蹤止損12% 一致）
    ▶ 出場：12% 追蹤止損
    ▶ 加入再入場：被止損出場後，若股價在 10 個交易日內重新站回止損價，
        立即重新買入（防止「被震出去看戲」）
    ▶ 真正下跌：止損後 10 天內沒有反彈，代表趨勢確實反轉，不再入場
    強勢股常出現短暫假跌破後快速回升，此機制確保不錯過後續大漲。"""
    initial    = 10_000.0
    cash       = initial
    shares     = 0.0
    peak       = 0.0
    portfolio_values = []
    trades     = []
    buy_price  = None
    stop_out_price = None   # 上次被止損時的價格
    stop_out_day   = -999   # 上次被止損的 bar index

    for i, (date, row) in enumerate(df.iterrows()):
        price = row["Close"]

        # ── 一般入場條件（與 追蹤止損12% 一致）──
        buy_trigger = False
        if i > 0 and shares == 0:
            prev  = df.iloc[i - 1]
            rsi   = row.get("RSI", 50)
            ma20  = row.get("MA20", price)
            ma60  = row.get("MA60", price)
            pmf   = prev.get("MA20", price)
            pms   = prev.get("MA60", price)
            golden = (not any(pd.isna(v) for v in [ma20, ma60, pmf, pms])) and (pmf < pms) and (ma20 > ma60)
            normal_entry = (not pd.isna(rsi) and rsi < 45) or golden

            # 快速再入場：止損後 10 天內價格重新站回止損價（假止損）
            fast_reentry = (
                stop_out_price is not None and
                (i - stop_out_day) <= 10 and
                price >= stop_out_price * 1.02   # 站回止損價 +2% 確認
            )

            buy_trigger = normal_entry or fast_reentry

        if buy_trigger and cash > 0:
            shares    = cash / price
            cash      = 0.0
            peak      = price
            buy_price = price
            label = "快速再入場 🔄🟢" if (stop_out_price and (i - stop_out_day) <= 10) else "買入 🟢"
            trades.append({"日期": date.strftime("%Y-%m-%d"), "動作": label,
                           "價格": f"${price:.2f}", "損益": "-"})
            stop_out_price = None  # 清除再入場狀態

        # ── 出場：12% 追蹤止損 ──
        if shares > 0:
            peak = max(peak, price)
            drawdown = (price - peak) / peak
            if drawdown <= -stop_pct:
                profit_pct     = (price / buy_price - 1) * 100
                stop_out_price = price    # 記錄止損價，用於判斷假止損
                stop_out_day   = i
                cash   = shares * price
                shares = 0.0
                trades.append({"日期": date.strftime("%Y-%m-%d"),
                               "動作": f"追蹤止損({drawdown*100:.1f}%) 🔴",
                               "價格": f"${price:.2f}",
                               "損益": f"{profit_pct:+.1f}%"})
                buy_price = peak = 0.0

        portfolio_values.append(cash + shares * price)

    portfolio    = pd.Series(portfolio_values, index=df.index)
    buy_hold     = (df["Close"] / df["Close"].iloc[0]) * initial
    total_return = (portfolio.iloc[-1] / initial - 1) * 100
    bh_return    = (buy_hold.iloc[-1]  / initial - 1) * 100
    sell_trades  = [t for t in trades if "買入" not in t["動作"] and "再入場" not in t["動作"]]
    winning      = [t for t in sell_trades if "+" in t.get("損益", "")]
    win_rate     = len(winning) / len(sell_trades) * 100 if sell_trades else 0
    max_drawdown = ((portfolio - portfolio.cummax()) / portfolio.cummax() * 100).min()
    return {"total_return": total_return, "buy_hold_return": bh_return,
            "win_rate": win_rate, "num_trades": len(sell_trades),
            "max_drawdown": max_drawdown,
            "portfolio_history": pd.DataFrame({"strategy": portfolio, "buy_hold": buy_hold}),
            "trades": trades}


# ── 主入口 ─────────────────────────────────────────────────────────────────────
STRATEGIES = {
    "追蹤止損 12%":          {"fn": lambda df, p: strategy_trailing_stop(df, 0.12),      "desc": "買後持有，從高點回撤 12% 才停損｜讓獲利奔跑"},
    "ATR 追蹤止損":          {"fn": lambda df, p: strategy_atr_trailing(df, 2.5),        "desc": "止損距離 = 2.5×ATR，波動大時更寬、波動小時更緊"},
    "🆕 VIX恐慌買進":        {"fn": lambda df, p: strategy_vix_dip(df),                  "desc": "市場最恐慌時買入｜VIX>25且回撤>10%進場，恐慌消退出場"},
    "🔥 市場狀態切換":       {"fn": lambda df, p: strategy_regime_switch(df),            "desc": "偵測牛市/震盪/熊市三種狀態，自動套用不同邏輯"},
    "💎 狀態切換+追蹤止損":  {"fn": lambda df, p: strategy_regime_trailing(df, 0.12),    "desc": "【組合】狀態切換選時機入場，12%追蹤止損讓贏家奔跑"},
    "💎A ATR動態止損":       {"fn": lambda df, p: strategy_regime_atr_trailing(df, 2.5), "desc": "【💎進化A】同追蹤止損入場，止損動態調寬：牛市15%、熊市9%、中性12%"},
    "💎B 加碼確認":          {"fn": lambda df, p: strategy_regime_pyramid_up(df, 0.12),  "desc": "【💎進化B】同追蹤止損入場，假止損後價格快速反彈+2%立即再入場"},
}

STRATEGY_COLORS = {
    "追蹤止損 12%":          "#ff7043",
    "ATR 追蹤止損":          "#ffca28",
    "🆕 VIX恐慌買進":        "#ef5350",
    "🔥 市場狀態切換":       "#42a5f5",
    "💎 狀態切換+追蹤止損":  "#00e5ff",
    "💎A ATR動態止損":       "#b2ff59",
    "💎B 加碼確認":          "#ea80fc",
}


def _build_position_series(trades: list, df_index) -> pd.Series:
    """將 trades 清單轉成逐日持倉布林 Series（True = 持有中）。"""
    events = {}
    for t in trades:
        date_str = t["日期"]
        is_buy = "買入" in t["動作"]
        # 同一天若有多筆，後者覆蓋
        events[date_str] = is_buy

    result = []
    current = False
    for date in df_index:
        ds = date.strftime("%Y-%m-%d")
        if ds in events:
            current = events[ds]
        result.append(current)
    return pd.Series(result, index=df_index, dtype=bool)


def _extract_entry_exit(position_series: pd.Series):
    """從持倉布林 Series 提取進場（False→True）和出場（True→False）信號。"""
    prev = position_series.shift(1).fillna(False).astype(bool)
    buy_signal  = position_series & ~prev
    sell_signal = ~position_series & prev
    return buy_signal, sell_signal


def find_best_combination(df: pd.DataFrame) -> dict | None:
    """
    窮舉所有策略的買入 × 賣出組合（N×N），找出報酬最高的配對。
    回傳 best result dict，含 buy_strategy / sell_strategy / matrix。
    """
    if df is None or df.empty:
        return None

    df = df.copy().dropna(subset=["Close", "MA20"])
    bh_full = (float(df["Close"].iloc[-1]) / float(df["Close"].iloc[0]) - 1) * 100

    # ── 1. 取得每個策略的進 / 出場信號 ────────────────────────────────────────
    strategy_signals = {}
    for name, cfg in STRATEGIES.items():
        try:
            res = cfg["fn"](df, {})
            pos = _build_position_series(res.get("trades", []), df.index)
            buy_sig, sell_sig = _extract_entry_exit(pos)
            strategy_signals[name] = {"buy": buy_sig, "sell": sell_sig}
        except Exception:
            pass

    if not strategy_signals:
        return None

    names = list(strategy_signals.keys())

    # ── 2. 跑 N×N 組合 ────────────────────────────────────────────────────────
    best_return = -np.inf
    best_combo  = None
    matrix      = {}   # {(buy_name, sell_name): total_return}

    for buy_name in names:
        for sell_name in names:
            try:
                res = _simulate(df,
                                strategy_signals[buy_name]["buy"],
                                strategy_signals[sell_name]["sell"])
                ret = res["total_return"]
                matrix[(buy_name, sell_name)] = ret
                if ret > best_return:
                    best_return = ret
                    best_combo  = (buy_name, sell_name, res)
            except Exception:
                matrix[(buy_name, sell_name)] = float("nan")

    if best_combo is None:
        return None

    buy_name, sell_name, best_res = best_combo
    best_res["buy_hold_return"] = bh_full
    best_res["buy_strategy"]    = buy_name
    best_res["sell_strategy"]   = sell_name
    best_res["combo_matrix"]    = matrix
    best_res["strategy_names"]  = names
    return best_res


def run_portfolio_simulation(
    dfs_dict: dict,
    strategy_name: str,
    initial_capital: float = 100_000.0,
    max_positions: int | None = None,
) -> dict | None:
    """
    多股票共享資金池回測。
    - 每個槽位資金 = initial_capital / max_positions
    - 先賣出（釋放現金），再買入（填充空槽）
    - 所有 Series 預先 reindex 到共同日期軸，避免逐日 .loc 找不到 key
    """
    if not dfs_dict:
        return None

    n = len(dfs_dict)
    if max_positions is None:
        max_positions = n
    max_positions = max(1, min(max_positions, n))
    slot_capital = initial_capital / max_positions

    strategy_cfg = STRATEGIES.get(strategy_name)
    if strategy_cfg is None:
        return None

    # ── 1. 執行各股策略，取得 trades ──────────────────────────────────────────
    per_stock_results = {}
    per_stock_signals = {}

    for ticker, df in dfs_dict.items():
        try:
            res = strategy_cfg["fn"](df, {})
        except Exception:
            res = _empty_result()
        per_stock_results[ticker] = res
        per_stock_signals[ticker] = _build_position_series(
            res.get("trades", []), df.index
        )

    # ── 2. 共同日期軸（交集：所有股票都有資料的交易日） ──────────────────────
    common_idx = None
    for df in dfs_dict.values():
        idx = df.index
        common_idx = idx if common_idx is None else common_idx.intersection(idx)
    if common_idx is None or len(common_idx) == 0:
        return None
    common_idx = common_idx.sort_values()

    # ── 3. 預先 reindex 所有 close / signal Series ────────────────────────────
    closes  = {t: dfs_dict[t]["Close"].reindex(common_idx).ffill().fillna(0.0)
               for t in dfs_dict}
    signals = {t: per_stock_signals[t].reindex(common_idx, method="ffill").fillna(False).astype(bool)
               for t in dfs_dict}

    # ── 4. 逐日模擬（全用 numpy array，速度快且不會 KeyError） ──────────────
    close_arr  = {t: closes[t].to_numpy()  for t in dfs_dict}
    signal_arr = {t: signals[t].to_numpy() for t in dfs_dict}
    tickers_sorted = sorted(dfs_dict.keys())
    idx_map = {t: i for i, t in enumerate(tickers_sorted)}
    T = len(common_idx)

    cash = initial_capital
    positions = {}   # {ticker: shares}
    port_values = np.empty(T)
    daily_held  = np.empty(T, dtype=int)

    trade_log = []   # 每筆買賣記錄

    for i in range(T):
        date_str = common_idx[i].strftime("%Y-%m-%d")

        # 賣出
        for ticker in list(positions.keys()):
            if not signal_arr[ticker][i]:
                price = close_arr[ticker][i]
                if price > 0:
                    shares      = positions[ticker]["shares"]
                    entry_price = positions[ticker]["entry_price"]
                    proceeds    = shares * price
                    pnl_pct     = (price / entry_price - 1) * 100
                    cash += proceeds
                    trade_log.append({
                        "日期": date_str, "動作": "賣出 🔴", "股票": ticker,
                        "價格": round(price, 2), "股數": round(shares, 4),
                        "金額": round(proceeds, 0),
                        "損益%": round(pnl_pct, 1),
                        "現金餘額": round(cash, 0),
                    })
                del positions[ticker]

        # 買入
        for ticker in tickers_sorted:
            if ticker in positions or len(positions) >= max_positions:
                continue
            if signal_arr[ticker][i] and cash >= slot_capital * 0.9:
                price = close_arr[ticker][i]
                if price > 0:
                    shares = slot_capital / price
                    positions[ticker] = {"shares": shares, "entry_price": price}
                    cash -= slot_capital
                    trade_log.append({
                        "日期": date_str, "動作": "買入 🟢", "股票": ticker,
                        "價格": round(price, 2), "股數": round(shares, 4),
                        "金額": round(slot_capital, 0),
                        "損益%": None,
                        "現金餘額": round(cash, 0),
                    })

        # 今日組合價值
        val = cash
        for ticker, pos in positions.items():
            val += pos["shares"] * close_arr[ticker][i]
        port_values[i] = val
        daily_held[i]  = len(positions)

    portfolio   = pd.Series(port_values, index=common_idx)
    held_series = pd.Series(daily_held,  index=common_idx)

    total_return = (portfolio.iloc[-1] / initial_capital - 1) * 100
    rolling_max  = portfolio.cummax()
    max_drawdown = ((portfolio - rolling_max) / rolling_max * 100).min()

    # 買入持有基準：用完整日期範圍（不 dropna），與 Tab1 矩陣及 Google Finance 一致
    individual_bh = []
    for t in dfs_dict:
        df_t = dfs_dict[t]
        if len(df_t) >= 2:
            individual_bh.append(
                (float(df_t["Close"].iloc[-1]) / float(df_t["Close"].iloc[0]) - 1) * 100
            )
    bh_return = float(np.mean(individual_bh)) if individual_bh else 0.0

    # 買入持有曲線（用於圖表，仍以 common_idx 為基準）
    bh_combined = sum(
        (closes[t] / float(closes[t].iloc[0])) * (initial_capital / n)
        for t in dfs_dict
    )

    # 各股獨立報酬
    per_stock_contrib = {}
    for ticker, res in per_stock_results.items():
        ph = res.get("portfolio_history")
        if ph is not None:
            per_stock_contrib[ticker] = (ph["strategy"].iloc[-1] / 10_000 - 1) * 100

    return {
        "total_return":      total_return,
        "buy_hold_return":   bh_return,
        "max_drawdown":      max_drawdown,
        "portfolio_history": portfolio,
        "buy_hold_history":  bh_combined,
        "held_series":       held_series,
        "per_stock_contrib": per_stock_contrib,
        "initial_capital":   initial_capital,
        "max_positions":     max_positions,
        "n_stocks":          n,
        "trade_log":         trade_log,
    }


def run_backtest(df: pd.DataFrame, strategy_params: dict) -> dict:
    if df is None or df.empty:
        return _empty_result()

    # 用完整日期範圍算買入持有，與 Google Finance / 用戶選定期間一致
    bh_full = (float(df["Close"].iloc[-1]) / float(df["Close"].iloc[0]) - 1) * 100

    df = df.copy().dropna(subset=["Close", "MA20"])

    all_results = {}
    for name, cfg in STRATEGIES.items():
        try:
            result = cfg["fn"](df, strategy_params)
            result["buy_hold_return"] = bh_full   # 覆蓋為全期報酬
            all_results[name] = result
        except Exception:
            all_results[name] = _empty_result()

    best_name = max(all_results, key=lambda k: all_results[k]["total_return"])
    best = all_results[best_name].copy()
    best["strategy_name"] = best_name
    best["all_results"] = all_results
    return best


def _empty_result() -> dict:
    return {
        "total_return": 0,
        "buy_hold_return": 0,
        "win_rate": 0,
        "num_trades": 0,
        "max_drawdown": 0,
        "portfolio_history": None,
        "trades": [],
        "strategy_name": "-",
        "all_results": {},
    }
