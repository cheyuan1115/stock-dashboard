import yfinance as yf
import pandas as pd
import numpy as np


def fetch_stock_data(ticker: str, start, end) -> pd.DataFrame | None:
    try:
        df = yf.Ticker(ticker).history(start=start, end=end)
        return df if not df.empty else None
    except Exception:
        return None


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, prev_close = df["High"], df["Low"], df["Close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def calculate_stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> tuple:
    """KD 隨機指標：%K 偏離近期高低點的位置，%D 為 %K 的平滑均線。"""
    low_min  = df["Low"].rolling(k_period).min()
    high_max = df["High"].rolling(k_period).max()
    k = 100 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    d = k.rolling(d_period).mean()
    return k, d


def calculate_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """資金流量指數 (MFI)：把量納入的 RSI，更能反映真實資金進出。"""
    tp  = (df["High"] + df["Low"] + df["Close"]) / 3
    mf  = tp * df["Volume"]
    pos = mf.where(tp > tp.shift(1), 0.0)
    neg = mf.where(tp < tp.shift(1), 0.0)
    pos_sum = pos.rolling(period).sum()
    neg_sum = neg.rolling(period).sum()
    return 100 - 100 / (1 + pos_sum / neg_sum.replace(0, np.nan))


def calculate_obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume：量能累計，判斷資金是流入還是流出。"""
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]

    # 移動平均
    df["MA5"]  = close.rolling(5).mean()
    df["MA20"] = close.rolling(20).mean()
    df["MA60"] = close.rolling(60).mean()
    df["MA200"]= close.rolling(200).mean()

    # RSI
    df["RSI"] = calculate_rsi(close)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]

    # 布林通道
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BB_Upper"]    = sma20 + 2 * std20
    df["BB_Lower"]    = sma20 - 2 * std20
    df["BB_Position"] = (close - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])

    # 成交量指標
    df["Vol_Ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()
    df["OBV"]       = calculate_obv(df)
    df["OBV_MA20"]  = df["OBV"].rolling(20).mean()

    # ATR（波動度）
    df["ATR"] = calculate_atr(df)
    df["ATR_Pct"] = df["ATR"] / close * 100

    # KD 隨機指標
    df["KD_K"], df["KD_D"] = calculate_stochastic(df)

    # MFI 資金流量指數
    df["MFI"] = calculate_mfi(df)

    return df


def fetch_market_context(df: pd.DataFrame, start, end) -> pd.DataFrame:
    """
    抓取大盤(SPY)與恐慌指數(VIX)，計算 Beta 與相關性，
    並將 SPY 趨勢旗標 merge 到 df 中。
    回傳 (enriched_df, context_dict)
    """
    try:
        spy = yf.Ticker("^GSPC").history(start=start, end=end)["Close"]
        vix = yf.Ticker("^VIX").history(start=start, end=end)["Close"]
        tnx = yf.Ticker("^TNX").history(start=start, end=end)["Close"]
    except Exception:
        df["SPY_Uptrend"] = True
        df["VIX_High"]    = False
        df["TNX_Rising"]  = False
        df["TNX_High"]    = False
        return df, {}

    # 讓日期對齊（去時區後合併）
    spy.index = spy.index.tz_localize(None)
    vix.index = vix.index.tz_localize(None)
    tnx.index = tnx.index.tz_localize(None)
    stock_close = df["Close"].copy()
    stock_close.index = stock_close.index.tz_localize(None)

    # SPY 趨勢：收盤 > 50 日均線 = 大盤上升趨勢
    spy_ma50      = spy.rolling(50).mean()
    spy_uptrend   = (spy > spy_ma50).reindex(stock_close.index, method="ffill").fillna(True)
    df["SPY_Uptrend"] = spy_uptrend.values

    # VIX 恐慌：VIX > 25 = 高恐慌
    vix_high = (vix > 25).reindex(stock_close.index, method="ffill").fillna(False)
    df["VIX_High"] = vix_high.values

    # TNX 美國10年期國債殖利率
    tnx_ma20   = tnx.rolling(20).mean()
    tnx_rising = (tnx > tnx_ma20).reindex(stock_close.index, method="ffill").fillna(False)
    tnx_high   = (tnx > 4.5).reindex(stock_close.index, method="ffill").fillna(False)
    df["TNX_Rising"] = tnx_rising.values
    df["TNX_High"]   = tnx_high.values

    # Beta & 相關性（用日報酬率，取交集日期）
    stock_ret = stock_close.pct_change().dropna()
    spy_ret   = spy.pct_change().dropna()
    common    = stock_ret.index.intersection(spy_ret.index)
    tnx_now    = float(tnx.iloc[-1]) if len(tnx) else float("nan")
    tnx_rising_now = bool(tnx.iloc[-1] > tnx_ma20.iloc[-1]) if len(tnx_ma20.dropna()) else False

    if len(common) > 30:
        sr, mr = stock_ret.loc[common], spy_ret.loc[common]
        beta    = sr.cov(mr) / mr.var()
        corr    = sr.corr(mr)
        spy_chg = (spy.iloc[-1] / spy.iloc[0] - 1) * 100
        vix_now = float(vix.iloc[-1]) if len(vix) else float("nan")
        spy_now_uptrend = bool(spy.iloc[-1] > spy_ma50.iloc[-1]) if not np.isnan(spy_ma50.iloc[-1]) else True
    else:
        beta = corr = spy_chg = vix_now = float("nan")
        spy_now_uptrend = True

    context = {
        "beta":             beta,
        "correlation":      corr,
        "spy_return":       spy_chg,
        "vix_current":      vix_now,
        "spy_uptrend_now":  spy_now_uptrend,
        "tnx_current":      tnx_now,
        "tnx_rising":       tnx_rising_now,
    }
    return df, context


def fmt(val, decimals: int = 2) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val:.{decimals}f}"


def get_indicator_summary(ticker: str, df: pd.DataFrame, context: dict | None = None) -> str:
    latest = df.iloc[-1]
    close  = df["Close"]

    high_52w   = df["High"].tail(252).max()
    low_52w    = df["Low"].tail(252).min()
    change_5d  = (close.iloc[-1] / close.iloc[-5]  - 1) * 100 if len(close) >= 5  else 0
    change_20d = (close.iloc[-1] / close.iloc[-20] - 1) * 100 if len(close) >= 20 else 0

    price_vs_ma20 = (close.iloc[-1] / latest["MA20"] - 1) * 100 if not np.isnan(latest["MA20"]) else float("nan")
    price_vs_ma60 = (close.iloc[-1] / latest["MA60"] - 1) * 100 if not np.isnan(latest["MA60"]) else float("nan")

    golden_cross = death_cross = False
    if len(df) >= 2:
        prev = df.iloc[-2]
        if all(not np.isnan(v) for v in [latest["MA5"], latest["MA20"], prev["MA5"], prev["MA20"]]):
            golden_cross = prev["MA5"] < prev["MA20"] and latest["MA5"] > latest["MA20"]
            death_cross  = prev["MA5"] > prev["MA20"] and latest["MA5"] < latest["MA20"]

    obv_trend = "上升（資金流入）" if latest["OBV"] > latest["OBV_MA20"] else "下降（資金流出）"

    lines = [
        f"股票代碼: {ticker}",
        f"當前股價: ${fmt(close.iloc[-1])}",
        f"52週最高: ${fmt(high_52w)} | 52週最低: ${fmt(low_52w)}",
        f"近5日漲跌: {fmt(change_5d, 1)}% | 近20日漲跌: {fmt(change_20d, 1)}%",
        "",
        "=== 移動平均線 ===",
        f"MA5:  ${fmt(latest['MA5'])}",
        f"MA20: ${fmt(latest['MA20'])} (股價偏離: {fmt(price_vs_ma20, 1)}%)",
        f"MA60: ${fmt(latest['MA60'])} (股價偏離: {fmt(price_vs_ma60, 1)}%)",
        f"MA200: ${fmt(latest['MA200'])}",
        f"均線交叉: {'🟢 黃金交叉（MA5 上穿 MA20）' if golden_cross else '🔴 死亡交叉（MA5 下穿 MA20）' if death_cross else '無交叉'}",
        "",
        "=== 動量指標 ===",
        f"RSI(14): {fmt(latest['RSI'], 1)}  {'（超買 >70）' if latest['RSI'] > 70 else '（超賣 <30）' if latest['RSI'] < 30 else '（正常）'}",
        f"MACD: {fmt(latest['MACD'], 4)} | Signal: {fmt(latest['MACD_Signal'], 4)} | Histogram: {fmt(latest['MACD_Hist'], 4)}",
        f"MACD 趨勢: {'看多（MACD > Signal）' if latest['MACD'] > latest['MACD_Signal'] else '看空（MACD < Signal）'}",
        "",
        "=== 布林通道 ===",
        f"上軌: ${fmt(latest['BB_Upper'])} | 下軌: ${fmt(latest['BB_Lower'])}",
        f"位置: {fmt(latest['BB_Position'], 2)} （0=下軌, 0.5=中軌, 1=上軌）",
        "",
        "=== 成交量與波動度 ===",
        f"成交量比率 vs 20日均量: {fmt(latest['Vol_Ratio'], 2)}x",
        f"OBV 趨勢: {obv_trend}",
        f"ATR(14): ${fmt(latest['ATR'])} ({fmt(latest['ATR_Pct'], 1)}% 的股價)",
    ]

    kd_k = latest.get("KD_K", float("nan"))
    kd_d = latest.get("KD_D", float("nan"))
    mfi  = latest.get("MFI",  float("nan"))
    kd_status = "超買(>80)" if kd_k > 80 else ("超賣(<20)" if kd_k < 20 else "正常")
    mfi_status = "超買(>80)" if mfi > 80 else ("超賣(<20)" if mfi < 20 else "正常")

    lines += [
        "",
        "=== KD & MFI ===",
        f"KD %K: {fmt(kd_k, 1)}  %D: {fmt(kd_d, 1)}  {kd_status}",
        f"{'  ↑ KD 黃金交叉（%K 上穿 %D）' if kd_k > kd_d and (df.iloc[-2]['KD_K'] if len(df)>1 else kd_k) <= (df.iloc[-2]['KD_D'] if len(df)>1 else kd_d) else ''}",
        f"MFI(14): {fmt(mfi, 1)}  {mfi_status}  （>80 資金過熱，<20 資金枯竭）",
    ]

    if context:
        tnx = context.get("tnx_current", float("nan"))
        tnx_rising = context.get("tnx_rising", False)
        lines += [
            "",
            "=== 大盤環境 ===",
            f"S&P 500 趨勢: {'上升（高於50日均線）' if context.get('spy_uptrend_now') else '下降（低於50日均線）'}",
            f"VIX 恐慌指數: {fmt(context.get('vix_current', float('nan')), 1)} {'（高恐慌 >25）' if (context.get('vix_current') or 0) > 25 else '（正常）'}",
            f"10年期國債殖利率: {fmt(tnx, 2)}% {'（上升中，利率逆風）' if tnx_rising else '（下降或持平）'} {'⚠️ 偏高 >4.5%' if tnx > 4.5 else ''}",
            f"Beta 值: {fmt(context.get('beta', float('nan')), 2)} （vs S&P 500，>1 = 波動更大）",
            f"與大盤相關性: {fmt(context.get('correlation', float('nan')), 2)}",
            f"同期 S&P 500 報酬: {fmt(context.get('spy_return', float('nan')), 1)}%",
        ]

    return "\n".join(lines)
