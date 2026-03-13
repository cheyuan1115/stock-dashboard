import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from advisor import get_strategy_summary
from backtest import STRATEGIES, STRATEGY_COLORS, run_backtest, run_portfolio_simulation, find_best_combination
from data import (
    calculate_indicators,
    fetch_market_context,
    fetch_stock_data,
    get_indicator_summary,
)

# ── helpers ────────────────────────────────────────────────────────────────────
def _render_strategy_card(name, res, is_best, colors, descs):
    r      = res["total_return"]
    border = "2px solid #ffd700" if is_best else "1px solid #333"
    label  = f"{'🏆 ' if is_best else ''}{name}"
    color  = colors.get(name, "#aaa")
    desc   = descs.get(name, "")
    st.markdown(
        f"""<div style='border:{border};border-radius:8px;padding:10px;margin-bottom:4px'>
        <b>{label}</b><br>
        <span style='font-size:1.8em;color:{color}'>{r:+.1f}%</span><br>
        <small>勝率 {res['win_rate']:.0f}% ｜ {res['num_trades']} 次 ｜ 回撤 {res['max_drawdown']:.1f}%</small><br>
        <small style='color:gray'>{desc}</small>
        </div>""",
        unsafe_allow_html=True,
    )


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="多股票策略比較", page_icon="📊", layout="wide")
st.title("📊 多股票策略比較 + AI 投資歸納")
st.caption("同時分析多支股票，找出最穩定、最普遍有效的投資策略")

# ── 投資組合持久化 ──────────────────────────────────────────────────────────────
PORTFOLIO_FILE = os.path.join(os.path.dirname(__file__), "portfolios.json")
MAX_PORTFOLIOS = 5

def _load_portfolios() -> dict:
    if os.path.exists(PORTFOLIO_FILE):
        try:
            return json.load(open(PORTFOLIO_FILE, encoding="utf-8"))
        except Exception:
            pass
    return {}

def _save_portfolios(data: dict):
    json.dump(data, open(PORTFOLIO_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# ── 產業股票庫 ────────────────────────────────────────────────────────────────
SECTOR_STOCKS = {
    "🖥️ 科技巨頭":   ["AAPL", "MSFT", "GOOGL", "META", "AMZN"],
    "🔲 半導體":     ["NVDA", "AMD", "INTC", "QCOM", "MU", "AVGO", "TSM"],
    "⚡ 電動車":     ["TSLA", "RIVN", "LCID", "F", "GM"],
    "🎬 串流/媒體":  ["NFLX", "DIS", "SPOT", "SNAP", "PINS", "RBLX"],
    "🏦 金融/支付":  ["JPM", "GS", "BAC", "V", "MA", "PYPL"],
    "🔑 加密貨幣":   ["COIN", "MARA", "RIOT", "MSTR"],
    "💊 生技/醫療":  ["MRNA", "PFE", "ABBV", "JNJ", "BNTX", "LLY"],
    "🛒 電商/消費":  ["SHOP", "BABA", "JD", "PDD", "AMZN"],
    "⛽ 能源":       ["XOM", "CVX", "OXY", "SLB"],
    "🚀 高波動成長": ["PLTR", "COIN", "MARA", "SHOP", "MU", "HOOD", "SOFI"],
    "📦 ETF":        ["SPY", "QQQ", "ARKK", "SOXL", "TLT"],
}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 設定")

    api_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="免費申請：aistudio.google.com",
    )

    st.markdown("#### 📌 選擇股票")

    # 初始化 session state
    if "selected_tickers" not in st.session_state:
        st.session_state.selected_tickers = ["META", "AMD", "NFLX", "COIN", "PLTR"]

    # 如果有待載入的組合，在 widget 建立前套用（避免「widget 已建立後不能修改 state」錯誤）
    if "_pending_load" in st.session_state:
        tks = st.session_state.pop("_pending_load")
        tks_set = set(tks)
        st.session_state.selected_tickers = list(tks)
        for sector, stocks in SECTOR_STOCKS.items():
            st.session_state[f"sector_{sector}"] = [s for s in stocks if s in tks_set]

    # 每個產業一個 multiselect
    newly_selected = []
    for sector, stocks in SECTOR_STOCKS.items():
        # 預設勾選已在 session_state 的股票
        defaults = [s for s in stocks if s in st.session_state.selected_tickers]
        chosen = st.multiselect(
            sector,
            options=stocks,
            default=defaults,
            label_visibility="visible",
            key=f"sector_{sector}",
        )
        newly_selected.extend(chosen)

    # 去重並保持順序
    seen = set()
    unique_selected = []
    for t in newly_selected:
        if t not in seen:
            seen.add(t)
            unique_selected.append(t)

    # 手動輸入（補充上面沒有的）
    manual_input = st.text_input(
        "✏️ 手動輸入（補充其他代碼）",
        value="",
        help="輸入上方未列出的代碼，逗號分隔",
        placeholder="例：TSMC, 0050.TW",
    )
    if manual_input.strip():
        for t in manual_input.split(","):
            t = t.strip().upper()
            if t and t not in seen:
                seen.add(t)
                unique_selected.append(t)

    # 更新 session state
    st.session_state.selected_tickers = unique_selected
    tickers = unique_selected

    # 顯示已選清單
    if tickers:
        st.caption(f"已選 {len(tickers)} 支：{', '.join(tickers)}")
    else:
        st.warning("⚠️ 請至少選擇 2 支股票")

    # ── 投資組合儲存 ──────────────────────────────────────────────────────────
    st.markdown("#### 📁 儲存的投資組合")

    saved = _load_portfolios()

    # 載入已儲存的組合
    if saved:
        load_cols = st.columns(min(len(saved), 3))
        for idx, (name, tks) in enumerate(saved.items()):
            with load_cols[idx % 3]:
                btn_label = f"📂 {name}\n({len(tks)}支)"
                if st.button(btn_label, key=f"load_{name}", use_container_width=True,
                             help=", ".join(tks)):
                    # 用 _pending_load 暫存，下一輪 rerun 在 widget 建立前套用
                    st.session_state["_pending_load"] = list(tks)
                    st.rerun()

        # 刪除組合
        del_name = st.selectbox("🗑️ 刪除組合", ["— 選擇要刪除的組合 —"] + list(saved.keys()),
                                key="del_portfolio", label_visibility="collapsed")
        if del_name != "— 選擇要刪除的組合 —":
            if st.button(f"確認刪除「{del_name}」", type="secondary", use_container_width=True):
                saved.pop(del_name, None)
                _save_portfolios(saved)
                st.rerun()
    else:
        st.caption("尚無儲存的組合")

    # 儲存目前選股
    if tickers:
        with st.expander("💾 儲存目前選股"):
            if len(saved) >= MAX_PORTFOLIOS:
                st.warning(f"已達上限 {MAX_PORTFOLIOS} 個，請先刪除舊組合")
            else:
                new_name = st.text_input("組合名稱", placeholder="例：半導體組合、高波動組",
                                         key="new_portfolio_name")
                if st.button("💾 儲存", type="primary", use_container_width=True,
                             disabled=not new_name.strip()):
                    if new_name.strip():
                        saved[new_name.strip()] = tickers
                        _save_portfolios(saved)
                        st.success(f"已儲存「{new_name.strip()}」（{len(tickers)} 支）")
                        st.rerun()

    st.divider()
    range_option = st.selectbox("歷史數據範圍", ["1年", "2年", "3年", "5年"], index=1)
    days_map     = {"1年": 365, "2年": 730, "3年": 1095, "5年": 1825}
    end_date     = datetime.now()
    start_date   = end_date - timedelta(days=days_map[range_option])

    st.divider()
    analyze_btn = st.button("🔍 開始分析", type="primary", use_container_width=True)

    st.divider()
    st.markdown("""
**分析流程**
1. 同時抓取所有股票數據
2. 對每支股票跑 7 種策略回測
3. 顯示策略×股票比較矩陣
4. 找出最穩定有效的策略
5. AI 歸納投資結論

**⚠️ 免責聲明**
本工具僅供學習研究，不構成投資建議。
""")

# ── Guard / Cache ──────────────────────────────────────────────────────────────
# 建立快取 key：股票清單 + 日期範圍，任一變動就重新抓取
_cache_key = (tuple(sorted(tickers)), str(start_date.date()), str(end_date.date()))

if analyze_btn:
    # 使用者主動按「開始分析」：清除舊快取，強制重跑
    st.session_state.pop("analysis_cache", None)

_cache = st.session_state.get("analysis_cache")

if _cache and _cache.get("key") == _cache_key:
    # 快取命中：直接從 session_state 讀取
    all_data     = _cache["all_data"]
    all_context  = _cache["all_context"]
    all_results  = _cache["all_results"]
elif analyze_btn or _cache is None:
    # 需要重新分析（首次 or 主動按鈕）
    if not analyze_btn and _cache is None:
        st.info("👈 輸入股票代碼後點擊「開始分析」")
        st.stop()

    if not api_key:
        st.error("❌ 請輸入 Gemini API Key")
        st.stop()

    if len(tickers) < 2:
        st.error("❌ 請至少選擇 2 支股票")
        st.stop()

    # ── Fetch all data ────────────────────────────────────────────────────────
    st.subheader(f"正在分析：{', '.join(tickers)}")
    progress = st.progress(0, text="獲取數據中...")

    all_data    = {}
    all_context = {}
    failed      = []

    for i, ticker in enumerate(tickers):
        progress.progress((i + 1) / len(tickers), text=f"獲取 {ticker} 數據...")
        df = fetch_stock_data(ticker, start_date, end_date)
        if df is None or df.empty:
            failed.append(ticker)
            continue
        df = calculate_indicators(df)
        df, ctx = fetch_market_context(df, start_date, end_date)
        all_data[ticker]    = df
        all_context[ticker] = ctx

    progress.empty()

    if failed:
        st.warning(f"⚠️ 以下股票無法獲取數據：{', '.join(failed)}")

    if not all_data:
        st.error("❌ 所有股票都無法獲取數據")
        st.stop()

    # ── Run all backtests ─────────────────────────────────────────────────────
    default_params = {
        "buy_rsi_threshold": 35, "sell_rsi_threshold": 65,
        "use_ma_cross": True, "ma_fast": 5, "ma_slow": 20, "atr_mult": 2.5,
    }

    all_results = {}
    with st.spinner("回測中（策略 × 所有股票）..."):
        for ticker, df in all_data.items():
            result = run_backtest(df, default_params)
            all_results[ticker] = result["all_results"]

    # 存入 session_state 快取
    st.session_state["analysis_cache"] = {
        "key":         _cache_key,
        "all_data":    all_data,
        "all_context": all_context,
        "all_results": all_results,
    }
else:
    st.info("👈 輸入股票代碼後點擊「開始分析」")
    st.stop()

valid_tickers  = list(all_data.keys())
strategy_names = list(STRATEGIES.keys())
bh_key = "買入持有"

# ── Build comparison matrix ────────────────────────────────────────────────────
# rows = tickers, cols = strategies + buy_hold
def _build_matrix(metric: str) -> pd.DataFrame:
    rows = {}
    for ticker in valid_tickers:
        row = {}
        for sname in strategy_names:
            res = all_results[ticker].get(sname, {})
            row[sname] = res.get(metric, float("nan"))
        # buy-and-hold (same for all strategies of same ticker)
        any_res = next(iter(all_results[ticker].values()), {})
        row[bh_key] = any_res.get("buy_hold_return", float("nan"))
        rows[ticker] = row
    df_mat = pd.DataFrame(rows).T
    # append average row
    df_mat.loc["📊 平均"] = df_mat.mean(numeric_only=True)
    return df_mat

return_matrix   = _build_matrix("total_return")
winrate_matrix  = _build_matrix("win_rate")
drawdown_matrix = _build_matrix("max_drawdown")

# Strategy score: avg_return / avg_bh * consistency_bonus
avg_returns  = return_matrix.loc["📊 平均", strategy_names]
avg_bh       = return_matrix.loc["📊 平均", bh_key]

# consistency: how many stocks does strategy beat buy-and-hold
consistency = {}
for sname in strategy_names:
    beat = sum(
        1 for t in valid_tickers
        if return_matrix.loc[t, sname] > return_matrix.loc[t, bh_key]
    )
    consistency[sname] = beat / len(valid_tickers)

scores = {}
for sname in strategy_names:
    r    = avg_returns[sname]
    dd   = abs(drawdown_matrix.loc["📊 平均", sname])
    wr   = winrate_matrix.loc["📊 平均", sname] / 100
    cons = consistency[sname]
    # composite score
    scores[sname] = r * (1 + cons) * (1 + wr * 0.3) / (1 + dd * 0.01)

best_strategy = max(scores, key=scores.get)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 策略比較矩陣",
    "💼 組合回測",
    "🔍 個股詳情",
    "🤖 AI 投資歸納",
])

# ════════════════════════════════════════════════════════════════════════════════
# Tab 1: Comparison Matrix
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("📋 各策略報酬率（%）")
    st.caption("綠色 = 報酬高，紅色 = 報酬低。最後一欄為買入持有基準。")

    # Format matrix for display
    display_mat = return_matrix.copy().round(1)

    # Highlight best strategy column
    st.dataframe(
        display_mat.style
            .background_gradient(cmap="RdYlGn", axis=None, vmin=-30, vmax=100)
            .format("{:+.1f}%")
            .set_properties(**{"font-size": "13px"}),
        use_container_width=True,
        height=(len(valid_tickers) + 2) * 42 + 60,
    )

    # Strategy ranking
    st.subheader("🏆 策略綜合評分排名")
    st.caption("綜合報酬、勝率、最大回撤、以及在幾支股票上超越買入持有")

    score_df = pd.DataFrame({
        "策略": list(scores.keys()),
        "綜合評分": [round(scores[s], 1) for s in scores],
        "平均報酬%": [round(avg_returns[s], 1) for s in scores],
        "超越買入持有的股票數": [f"{consistency[s]*len(valid_tickers):.0f}/{len(valid_tickers)}" for s in scores],
        "平均勝率%": [round(winrate_matrix.loc["📊 平均", s], 1) for s in scores],
        "平均最大回撤%": [round(drawdown_matrix.loc["📊 平均", s], 1) for s in scores],
    }).sort_values("綜合評分", ascending=False).reset_index(drop=True)
    score_df.index = score_df.index + 1  # 1-based rank
    score_df.insert(0, "排名", ["🥇","🥈","🥉"] + [f"#{i}" for i in range(4, len(score_df)+1)])

    st.dataframe(
        score_df.style
            .background_gradient(subset=["綜合評分", "平均報酬%"], cmap="RdYlGn")
            .format({"平均報酬%": "{:+.1f}", "平均最大回撤%": "{:.1f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.success(f"🏆 **最佳策略：{best_strategy}**（綜合評分最高）")

    # Per-stock best strategy
    st.subheader("📌 各股票最適策略")
    cols = st.columns(len(valid_tickers))
    for i, ticker in enumerate(valid_tickers):
        best_for_ticker = max(strategy_names, key=lambda s: return_matrix.loc[ticker, s])
        best_ret  = return_matrix.loc[ticker, best_for_ticker]
        bh_ret    = return_matrix.loc[ticker, bh_key]
        with cols[i]:
            color = "#26a69a" if best_ret >= bh_ret else "#ef5350"
            st.markdown(
                f"""<div style='border:1px solid #333;border-radius:8px;padding:10px;text-align:center'>
                <b>{ticker}</b><br>
                <span style='font-size:0.9em'>{best_for_ticker}</span><br>
                <span style='color:{color};font-size:1.4em'>{best_ret:+.1f}%</span><br>
                <small style='color:gray'>買入持有: {bh_ret:+.1f}%</small>
                </div>""",
                unsafe_allow_html=True,
            )

    # Win rate matrix
    with st.expander("📊 勝率矩陣 & 最大回撤矩陣"):
        c1, c2 = st.columns(2)
        with c1:
            st.caption("勝率（%）")
            st.dataframe(
                winrate_matrix.round(1).style
                    .background_gradient(cmap="RdYlGn", axis=None, vmin=0, vmax=100)
                    .format("{:.1f}%"),
                use_container_width=True,
            )
        with c2:
            st.caption("最大回撤（%，越小越好）")
            st.dataframe(
                drawdown_matrix.round(1).style
                    .background_gradient(cmap="RdYlGn_r", axis=None, vmin=-60, vmax=0)
                    .format("{:.1f}%"),
                use_container_width=True,
            )

    # ── 組合回測摘要（直接用已算結果，不重跑） ─────────────────────────────────
    st.markdown("---")
    st.subheader("💼 等權重組合回測")
    st.caption(f"等比分配資金（每股 $10,000），同時持有全部 {len(valid_tickers)} 支，策略各自獨立觸發")

    n_stocks  = len(valid_tickers)
    per_cap   = 10_000 / n_stocks

    # 計算各策略的組合淨值曲線（已算結果直接縮放相加）
    port_curves = {}
    for sname in strategy_names:
        combined = None
        for ticker in valid_tickers:
            ph = all_results[ticker].get(sname, {}).get("portfolio_history")
            if ph is None:
                continue
            v = ph["strategy"] * (per_cap / 10_000)
            combined = v if combined is None else (
                combined + v.reindex(combined.index, method="ffill").fillna(per_cap)
            )
        if combined is not None:
            port_curves[sname] = combined

    bh_curve = None
    for ticker in valid_tickers:
        ph = all_results[ticker].get(best_strategy, {}).get("portfolio_history")
        if ph is None:
            continue
        bh_v = ph["buy_hold"] * (per_cap / 10_000)
        bh_curve = bh_v if bh_curve is None else (
            bh_curve + bh_v.reindex(bh_curve.index, method="ffill").fillna(per_cap)
        )

    if port_curves:
        # 指標列
        top3 = sorted(port_curves, key=lambda s: port_curves[s].iloc[-1], reverse=True)[:3]
        metric_cols = st.columns(len(top3) + 1)
        for i, sname in enumerate(top3):
            curve = port_curves[sname]
            ret   = (curve.iloc[-1] / 10_000 - 1) * 100
            dd    = ((curve - curve.cummax()) / curve.cummax() * 100).min()
            metric_cols[i].metric(
                sname, f"${curve.iloc[-1]:,.0f}",
                f"{ret:+.1f}%  回撤{dd:.1f}%",
                delta_color="normal" if ret >= 0 else "inverse",
            )
        if bh_curve is not None:
            bh_ret = (bh_curve.iloc[-1] / 10_000 - 1) * 100
            metric_cols[-1].metric("買入持有", f"${bh_curve.iloc[-1]:,.0f}", f"{bh_ret:+.1f}%")

        # 淨值走勢圖
        fig_p2 = go.Figure()
        for sname, curve in port_curves.items():
            is_best = sname == best_strategy
            fig_p2.add_trace(go.Scatter(
                x=curve.index, y=curve, name=sname,
                line=dict(color=STRATEGY_COLORS.get(sname, "#888"),
                          width=2.5 if is_best else 1.2),
                opacity=1.0 if is_best else 0.55,
            ))
        if bh_curve is not None:
            fig_p2.add_trace(go.Scatter(
                x=bh_curve.index, y=bh_curve, name="買入持有",
                line=dict(color="white", width=1.5, dash="dot"), opacity=0.5,
            ))
        fig_p2.update_layout(
            height=420, plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font_color="white", yaxis_title="組合價值 ($)",
            legend=dict(orientation="h", y=1.12),
        )
        fig_p2.update_yaxes(gridcolor="#1e2130")
        fig_p2.update_xaxes(gridcolor="#1e2130")
        st.plotly_chart(fig_p2, use_container_width=True)

        # 各股貢獻
        if best_strategy in port_curves:
            contrib_data = {}
            for ticker in valid_tickers:
                ph = all_results[ticker].get(best_strategy, {}).get("portfolio_history")
                if ph is not None:
                    v = float(ph["strategy"].iloc[-1]) * (per_cap / 10_000)
                    contrib_data[ticker] = (v, (v / per_cap - 1) * 100)
            if contrib_data:
                st.caption(f"各股貢獻（{best_strategy}）")
                c_cols = st.columns(len(contrib_data))
                for i, (ticker, (val, ret)) in enumerate(
                    sorted(contrib_data.items(), key=lambda x: x[1][1], reverse=True)
                ):
                    c_cols[i].metric(ticker, f"${val:,.0f}", f"{ret:+.1f}%",
                                     delta_color="normal" if ret >= 0 else "inverse")

# ════════════════════════════════════════════════════════════════════════════════
# Tab 1 – Best Combination Search
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("---")
    st.subheader("🔍 最佳買賣策略組合")
    st.caption(f"對所有選中的 {len(valid_tickers)} 支股票各跑 49 種組合，疊加平均報酬找出最穩定的配對。")

    combo_btn = st.button("🚀 開始搜尋最佳組合", key="combo_btn")

    _combo_cache_key = tuple(sorted(valid_tickers))
    if combo_btn:
        st.session_state.pop("combo_all_results", None)

    if combo_btn or (
        st.session_state.get("combo_all_results") and
        st.session_state.get("combo_cache_key") == _combo_cache_key
    ):
        if combo_btn:
            all_combo_results = {}
            progress = st.progress(0, text="搜尋中…")
            for idx, ticker in enumerate(valid_tickers):
                progress.progress((idx + 1) / len(valid_tickers),
                                  text=f"計算 {ticker}（{idx+1}/{len(valid_tickers)}）")
                res = find_best_combination(all_data[ticker])
                if res:
                    all_combo_results[ticker] = res
            progress.empty()
            st.session_state["combo_all_results"] = all_combo_results
            st.session_state["combo_cache_key"]   = _combo_cache_key
        else:
            all_combo_results = st.session_state["combo_all_results"]

        if not all_combo_results:
            st.warning("無法計算，請確認資料正常。")
        else:
            names = list(STRATEGIES.keys())

            # ── 疊加平均熱力圖 ────────────────────────────────────────────────
            avg_matrix = {}
            for b in names:
                for s in names:
                    vals = [
                        r["combo_matrix"].get((b, s), float("nan"))
                        for r in all_combo_results.values()
                    ]
                    clean = [v for v in vals if not np.isnan(v)]
                    avg_matrix[(b, s)] = float(np.mean(clean)) if clean else float("nan")

            heat_data = [[avg_matrix.get((b, s), float("nan")) for s in names] for b in names]
            heat_df   = pd.DataFrame(heat_data, index=names, columns=names)

            # 找全局最佳
            best_b, best_s = max(avg_matrix, key=lambda k: avg_matrix[k] if not np.isnan(avg_matrix[k]) else -999)
            best_avg = avg_matrix[(best_b, best_s)]
            avg_bh   = float(np.mean([r["buy_hold_return"] for r in all_combo_results.values()]))

            st.success(f"**最佳組合：買入用「{best_b}」+ 賣出用「{best_s}」**")
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("平均報酬（最佳組合）", f"{best_avg:+.1f}%")
            mc2.metric("買入持有平均",         f"{avg_bh:+.1f}%",
                       f"{best_avg - avg_bh:+.1f}% 優於基準",
                       delta_color="normal" if best_avg >= avg_bh else "inverse")
            mc3.metric("分析股票數", f"{len(all_combo_results)} 支")

            fig_heat = go.Figure(go.Heatmap(
                z=heat_df.values,
                x=names, y=names,
                colorscale="RdYlGn",
                text=[[f"{v:+.1f}%" if not np.isnan(v) else "" for v in row] for row in heat_df.values],
                texttemplate="%{text}",
                textfont={"size": 11},
                colorbar=dict(title="平均報酬率%"),
            ))
            fig_heat.update_layout(
                title=f"所有股票平均：買入策略（Y軸）× 賣出策略（X軸）",
                xaxis_title="賣出策略", yaxis_title="買入策略",
                height=450, plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                font_color="white", xaxis=dict(tickangle=-30),
            )
            st.plotly_chart(fig_heat, use_container_width=True)

            # ── 各股明細（可展開） ────────────────────────────────────────────
            with st.expander("📊 各股最佳組合明細"):
                rows = []
                for ticker, res in all_combo_results.items():
                    rows.append({
                        "股票":     ticker,
                        "最佳買入策略": res["buy_strategy"],
                        "最佳賣出策略": res["sell_strategy"],
                        "報酬率":   f"{res['total_return']:+.1f}%",
                        "買入持有": f"{res['buy_hold_return']:+.1f}%",
                        "勝率":     f"{res['win_rate']:.1f}%",
                        "最大回撤": f"{res['max_drawdown']:.1f}%",
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# Tab 2: Portfolio Backtest
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🏦 共享資金池模擬")
    st.caption(
        "一個資金池動態進出多支股票：有買訊號且有空槽才進場，有賣訊號才出場，"
        "未持倉的資金保留現金。與等權重（各自 $10,000）的差異：這裡的資金是共用的。"
    )

    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 2])
    with ctrl1:
        port_strategy = st.selectbox(
            "使用策略", list(STRATEGIES.keys()),
            index=list(STRATEGIES.keys()).index(best_strategy),
            key="port_strategy_sel",
        )
    with ctrl2:
        port_capital = st.number_input(
            "總資金 ($)", min_value=10_000, max_value=10_000_000,
            value=100_000, step=10_000, key="port_capital",
        )
    with ctrl3:
        port_max_pos = st.slider(
            "最多同時持有幾支", min_value=1, max_value=len(valid_tickers),
            value=min(5, len(valid_tickers)), key="port_max_pos",
        )

    if st.button("▶ 執行共享資金池模擬", type="primary", use_container_width=True):
        st.session_state["run_pool_sim"] = True

    if st.session_state.get("run_pool_sim"):
        with st.spinner("計算中..."):
            try:
                port_sim = run_portfolio_simulation(
                    dfs_dict        = all_data,
                    strategy_name   = port_strategy,
                    initial_capital = float(port_capital),
                    max_positions   = port_max_pos,
                )
            except Exception as e:
                port_sim = None
                st.error(f"模擬錯誤：{e}")

        if port_sim:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("組合總報酬",   f"{port_sim['total_return']:+.1f}%",
                      f"買入持有 {port_sim['buy_hold_return']:+.1f}%",
                      delta_color="normal" if port_sim["total_return"] >= port_sim["buy_hold_return"] else "inverse")
            m2.metric("最終資產",     f"${port_sim['portfolio_history'].iloc[-1]:,.0f}",
                      f"投入 ${port_capital:,.0f}")
            m3.metric("最大回撤",     f"{port_sim['max_drawdown']:.1f}%")
            m4.metric("最多同時持有", f"{port_sim['held_series'].max():.0f} 支")
            m5.metric("平均持倉數",   f"{port_sim['held_series'].mean():.1f} 支")

            fig_port = make_subplots(
                rows=2, cols=1, shared_xaxes=True,
                row_heights=[0.75, 0.25], vertical_spacing=0.04,
                subplot_titles=["組合淨值", "每日持倉支數"],
            )
            fig_port.add_trace(go.Scatter(
                x=port_sim["portfolio_history"].index, y=port_sim["portfolio_history"],
                name=f"{port_strategy}（共享池）", line=dict(color="#00e676", width=2.5),
            ), row=1, col=1)
            if port_sim["buy_hold_history"] is not None:
                fig_port.add_trace(go.Scatter(
                    x=port_sim["buy_hold_history"].index, y=port_sim["buy_hold_history"],
                    name="買入持有（等權）", line=dict(color="gray", width=1.5, dash="dash"),
                ), row=1, col=1)
            fig_port.add_trace(go.Bar(
                x=port_sim["held_series"].index, y=port_sim["held_series"],
                name="持倉支數", marker_color="#42a5f5", opacity=0.7,
            ), row=2, col=1)
            fig_port.update_layout(
                height=560, plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                font_color="white", legend=dict(orientation="h", y=1.05),
                yaxis_title="資產 ($)",
            )
            fig_port.update_yaxes(gridcolor="#1e2130")
            fig_port.update_xaxes(gridcolor="#1e2130")
            st.plotly_chart(fig_port, use_container_width=True)

            contrib = port_sim["per_stock_contrib"]
            if contrib:
                st.markdown("#### 各股獨立報酬")
                sc = sorted(contrib.items(), key=lambda x: x[1], reverse=True)
                tk_c, re_c = zip(*sc)
                fig_c = go.Figure(go.Bar(
                    x=list(tk_c), y=list(re_c),
                    marker_color=["#00e676" if r >= 0 else "#ef5350" for r in re_c],
                    text=[f"{r:+.1f}%" for r in re_c], textposition="outside",
                ))
                fig_c.update_layout(
                    height=300, plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                    font_color="white", yaxis_title="報酬率 (%)", showlegend=False,
                )
                fig_c.update_yaxes(gridcolor="#1e2130")
                st.plotly_chart(fig_c, use_container_width=True)

            # ── 交易明細 ──────────────────────────────────────────────────────
            trade_log = port_sim.get("trade_log", [])
            if trade_log:
                st.markdown("#### 📋 每筆持股異動")
                tl_df = pd.DataFrame(trade_log)
                # Format columns
                tl_df["價格"] = tl_df["價格"].apply(lambda x: f"${x:,.2f}" if pd.notna(x) else "-")
                tl_df["金額"] = tl_df["金額"].apply(lambda x: f"${x:,.0f}" if pd.notna(x) else "-")
                tl_df["損益%"] = tl_df["損益%"].apply(lambda x: f"{x:+.1f}%" if pd.notna(x) else "-")
                tl_df["現金餘額"] = tl_df["現金餘額"].apply(lambda x: f"${x:,.0f}" if pd.notna(x) else "-")
                tl_df["股數"] = tl_df["股數"].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "-")

                def _highlight_action(row):
                    if "買入" in str(row["動作"]):
                        return ["background-color: rgba(0,230,118,0.12)"] * len(row)
                    elif "賣出" in str(row["動作"]):
                        return ["background-color: rgba(239,83,80,0.12)"] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    tl_df.style.apply(_highlight_action, axis=1),
                    use_container_width=True,
                    hide_index=True,
                )
        elif port_sim is None and not st.session_state.get("pool_error"):
            st.warning("模擬結果為空，請確認已選股票且資料載入正常。")

# ════════════════════════════════════════════════════════════════════════════════
# Tab 3: Individual Stock Detail
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    selected = st.selectbox("選擇股票", valid_tickers)
    df  = all_data[selected]
    ctx = all_context.get(selected, {})

    # Price stats
    price_start = df["Close"].iloc[0]
    price_end   = df["Close"].iloc[-1]
    price_high  = df["High"].max()
    price_low   = df["Low"].min()
    price_chg   = (price_end / price_start - 1) * 100
    max_dd_price = ((df["Close"] / df["Close"].cummax()) - 1).min() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("期初",    f"${price_start:.2f}")
    c2.metric("期末",    f"${price_end:.2f}", f"{price_chg:+.1f}%",
              delta_color="normal" if price_chg >= 0 else "inverse")
    c3.metric("期間最高", f"${price_high:.2f}")
    c4.metric("期間最低", f"${price_low:.2f}")
    c5.metric("最大回撤", f"{max_dd_price:.1f}%", delta_color="inverse")

    # Market context
    if ctx:
        spy_up   = ctx.get("spy_uptrend_now", True)
        vix_now  = ctx.get("vix_current", float("nan"))
        beta     = ctx.get("beta", float("nan"))
        tnx_now  = ctx.get("tnx_current", float("nan"))
        tnx_rise = ctx.get("tnx_rising", False)
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("大盤趨勢",    "上升 📈" if spy_up else "下降 📉")
        mc2.metric("VIX",         f"{vix_now:.1f}" if not pd.isna(vix_now) else "N/A",
                   "高恐慌" if vix_now > 25 else "正常", delta_color="inverse" if vix_now > 25 else "off")
        mc3.metric("10Y 殖利率",  f"{tnx_now:.2f}%" if not pd.isna(tnx_now) else "N/A",
                   "上升中 ⚠️" if tnx_rise else "持平/下降", delta_color="inverse" if tnx_rise else "off")
        mc4.metric("Beta",        f"{beta:.2f}" if not pd.isna(beta) else "N/A")
        mc5.metric("同期 S&P",    f"{ctx.get('spy_return', 0):+.1f}%")

    # Strategy cards for this stock
    st.subheader(f"{selected} — 各策略回測")
    res_dict    = all_results[selected]
    strategy_descs = {k: v["desc"] for k, v in STRATEGIES.items()}
    best_for_stock = max(strategy_names, key=lambda s: res_dict.get(s, {}).get("total_return", -999))
    items = list(res_dict.items())
    for row_start in [0, 4, 8]:
        row_cols = st.columns(4)
        for i, (name, res) in enumerate(items[row_start: row_start + 4]):
            is_best = name == best_for_stock
            with row_cols[i]:
                _render_strategy_card(name, res, is_best, STRATEGY_COLORS, strategy_descs)

    # Chart
    st.subheader("走勢圖")
    fig = make_subplots(
        rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.025,
        row_heights=[0.42, 0.14, 0.14, 0.14, 0.16],
        subplot_titles=[f"{selected} 股價", "KD 隨機指標", "MFI 資金流量", "RSI(14)", "成交量"],
    )
    # Row 1: Candlestick + MAs
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                  low=df["Low"], close=df["Close"], name="K線",
                                  increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), row=1, col=1)
    for col, color, nm in [("MA20","#ffa726","MA20"),("MA60","#ab47bc","MA60"),("MA200","#42a5f5","MA200")]:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=nm, line=dict(color=color, width=1.5)), row=1, col=1)
    # Row 2: KD
    if "KD_K" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["KD_K"], name="%K", line=dict(color="#f06292", width=1.5)), row=2, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["KD_D"], name="%D", line=dict(color="#80cbc4", width=1.5, dash="dot")), row=2, col=1)
        fig.add_hline(y=80, line_dash="dash", line_color="red",   line_width=1, row=2, col=1)
        fig.add_hline(y=20, line_dash="dash", line_color="green", line_width=1, row=2, col=1)
    # Row 3: MFI
    if "MFI" in df.columns:
        mfi_colors = ["#ef5350" if v > 80 else ("#26a69a" if v < 20 else "#ffca28") for v in df["MFI"].fillna(50)]
        fig.add_trace(go.Scatter(x=df.index, y=df["MFI"], name="MFI",
                                  line=dict(color="#ffca28", width=1.5)), row=3, col=1)
        fig.add_hline(y=80, line_dash="dash", line_color="red",   line_width=1, row=3, col=1)
        fig.add_hline(y=20, line_dash="dash", line_color="green", line_width=1, row=3, col=1)
    # Row 4: RSI
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI", line=dict(color="#7e57c2")), row=4, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red",   line_width=1, row=4, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", line_width=1, row=4, col=1)
    # Row 5: Volume
    vol_colors = ["#ef5350" if c < o else "#26a69a" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="成交量", marker_color=vol_colors, opacity=0.7), row=5, col=1)
    fig.update_layout(height=1100, showlegend=True, xaxis_rangeslider_visible=False,
                      plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="white",
                      legend=dict(orientation="h", y=1.02))
    fig.update_yaxes(gridcolor="#1e2130")
    fig.update_xaxes(gridcolor="#1e2130")
    st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# Tab 4: AI Summary
# ════════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("🤖 AI 投資策略歸納")
    st.caption("AI 分析所有回測結果，歸納出最適合的投資方法與邏輯")

    if st.button("✨ 請 AI 分析並歸納投資策略", type="primary"):
        # Prepare matrix summary for AI
        matrix_text = "策略報酬率矩陣（%）：\n"
        matrix_text += return_matrix.round(1).to_string() + "\n\n"
        matrix_text += "策略綜合評分排名：\n"
        for i, (sname, score) in enumerate(sorted(scores.items(), key=lambda x: -x[1]), 1):
            cons_count = f"{consistency[sname]*len(valid_tickers):.0f}/{len(valid_tickers)}"
            matrix_text += (f"{i}. {sname}：評分={score:.1f}，"
                           f"平均報酬={avg_returns[sname]:+.1f}%，"
                           f"超越買入持有={cons_count} 支股票\n")
        matrix_text += f"\n最佳策略（綜合）：{best_strategy}\n"
        matrix_text += f"分析股票：{', '.join(valid_tickers)}，時間範圍：{range_option}\n"

        with st.spinner("AI 正在分析..."):
            try:
                analysis = get_strategy_summary(matrix_text, api_key)
                st.markdown(analysis)
            except Exception as e:
                st.error(f"AI 分析失敗：{e}")
    else:
        st.info("點擊上方按鈕，讓 AI 根據所有回測結果歸納投資策略")

        # Show a preview of what will be analyzed
        with st.expander("預覽分析數據"):
            st.dataframe(return_matrix.round(1).style.background_gradient(
                cmap="RdYlGn", axis=None, vmin=-30, vmax=100).format("{:+.1f}%"),
                use_container_width=True)
