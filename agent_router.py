import os
import httpx
import yfinance as yf
import json

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def get_stock_data(ticker: str) -> str:
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="5d")
        info = stock.info

        name = info.get("shortName", ticker)
        current = hist["Close"].iloc[-1] if len(hist) > 0 else None
        prev = hist["Close"].iloc[-2] if len(hist) > 1 else None

        parts = [f"{name} ({ticker.upper()})"]

        if current:
            parts.append(f"is currently trading at ${current:.2f}")

        if current and prev:
            change = current - prev
            pct = (change / prev) * 100
            direction = "up" if change > 0 else "down"
            parts.append(f"{direction} {abs(pct):.2f}% from yesterday's close of ${prev:.2f}")

        pe = info.get("trailingPE")
        market_cap = info.get("marketCap")
        week_high = info.get("fiftyTwoWeekHigh")
        week_low = info.get("fiftyTwoWeekLow")

        if pe:
            parts.append(f"P/E ratio is {pe:.1f}")
        if market_cap:
            parts.append(f"market cap is ${market_cap/1e9:.1f}B")
        if week_high and week_low:
            parts.append(f"52-week range is ${week_low:.2f} to ${week_high:.2f}")

        return ". ".join(parts) + "."
    except Exception as e:
        return f"Could not retrieve data for {ticker}: {str(e)}"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_data",
            "description": "Get live stock price, daily change, market cap, P/E ratio, and 52-week range. Use this for ANY question about current or recent stock prices, performance, or market data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker e.g. AAPL, GOOGL, TSLA"
                    }
                },
                "required": ["ticker"]
            }
        }
    }
]


async def ask_agent(transcript: str) -> str:

    system_prompt = """You are Inflect, a brilliant AI assistant built for a voice-first paper trading platform.

You can answer ANY question a person asks — finance, science, history, math, pop culture, anything.
You are knowledgeable, confident, and conversational.

You also have a live stock data tool. Use it automatically whenever someone asks about:
- Current stock prices or recent performance
- Whether a stock is up or down today
- Any real-time market data

For everything else — just answer directly and confidently from your knowledge.
Never say you cannot help. Never say you don't know — give your best answer.
Keep all responses under 3 sentences, clear and natural for voice.
Never use markdown, bullet points, or symbols."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": transcript}
    ]

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": 0.4,
                "max_tokens": 300
            }
        )

    result = response.json()
    message = result["choices"][0]["message"]

    # LLM decided to use the stock tool
    if message.get("tool_calls"):
        tool_call = message["tool_calls"][0]
        args = json.loads(tool_call["function"]["arguments"])
        tool_result = get_stock_data(args["ticker"])

        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": message["tool_calls"]
        })
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": tool_result
        })

        async with httpx.AsyncClient(timeout=30.0) as client:
            final = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": messages,
                    "temperature": 0.4,
                    "max_tokens": 300
                }
            )

        return final.json()["choices"][0]["message"]["content"].strip()

    # LLM answered directly from its own knowledge
    return message.get("content", "I'm sorry, I could not process that.").strip()