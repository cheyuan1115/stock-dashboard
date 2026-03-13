import json
from google import genai
from google.genai import types


SYSTEM_PROMPT = """你是一位專業的技術分析師，擅長使用股價、成交量與技術指標來分析走勢並給出投資建議。

根據用戶提供的技術指標數據，請：
1. 分析當前市場狀態
2. 給出明確的投資建議（買入 / 賣出 / 觀望）
3. 說明具體的策略規則，這些規則必須可以用來做回測

請以 JSON 格式回答，結構如下：
{
  "action": "BUY" 或 "SELL" 或 "HOLD",
  "confidence": 0到100的整數（信心指數），
  "reasoning": "詳細分析理由，說明為什麼給這個建議（繁體中文）",
  "key_indicators": {
    "RSI狀態": "超買 / 正常 / 超賣",
    "MACD信號": "看多 / 中性 / 看空",
    "均線排列": "多頭 / 盤整 / 空頭",
    "布林通道位置": "上軌附近 / 中間 / 下軌附近",
    "成交量": "放量 / 正常 / 縮量"
  },
  "strategy_rules": "描述具體的買入條件和賣出條件（例如：當 RSI < 35 且 MA5 上穿 MA20 時買入；當 RSI > 70 或 MA5 下穿 MA20 時賣出）",
  "strategy": {
    "type": "RSI_MA",
    "buy_rsi_threshold": 買入的RSI門檻（數字，例如35），
    "sell_rsi_threshold": 賣出的RSI門檻（數字，例如65），
    "use_ma_cross": true或false（是否使用均線交叉信號），
    "ma_fast": 快線週期（5或20），
    "ma_slow": 慢線週期（20或60）
  }
}

重要：只回傳 JSON，不要有任何其他文字或 markdown 格式。"""


def _parse_json(text: str) -> dict:
    text = text.strip()
    if "```" in text:
        for part in text.split("```"):
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                text = part
                break
    return json.loads(text)


STRATEGY_SUMMARY_PROMPT = """你是一位專業的量化投資分析師，擅長從多支股票的回測數據中歸納出最佳投資策略。

根據用戶提供的多股票策略比較矩陣，請：
1. 分析哪些策略在多支股票中表現最穩定
2. 找出不同市場環境下各策略的優劣
3. 給出具體的投資策略建議，說明在什麼情況下用什麼策略
4. 評估組合策略的風險與報酬特性

請以繁體中文撰寫詳細的 Markdown 格式分析報告，包含：
- ## 整體市場觀察
- ## 最佳策略排名與分析
- ## 各股票特性分析
- ## 實際操作建議
- ## 風險警示

報告要具體、實用，不要泛泛而談。"""


def get_strategy_summary(matrix_text: str, api_key: str) -> str:
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        config=types.GenerateContentConfig(
            system_instruction=STRATEGY_SUMMARY_PROMPT,
            temperature=0.4,
        ),
        contents=f"以下是多支股票的策略回測比較數據，請進行深度分析並給出投資建議：\n\n{matrix_text}",
    )

    return response.text or "無法獲取 AI 分析結果"


def get_ai_recommendation(ticker: str, summary: str, api_key: str) -> dict:
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
        ),
        contents=f"請分析以下 {ticker} 的技術指標，給出投資建議：\n\n{summary}",
    )

    text = response.text or ""

    try:
        return _parse_json(text)
    except Exception:
        return {
            "action": "HOLD",
            "confidence": 50,
            "reasoning": text or "無法解析 AI 回應",
            "key_indicators": {},
            "strategy_rules": "無法解析策略規則",
            "strategy": {
                "type": "RSI_MA",
                "buy_rsi_threshold": 35,
                "sell_rsi_threshold": 65,
                "use_ma_cross": True,
                "ma_fast": 5,
                "ma_slow": 20,
            },
        }
