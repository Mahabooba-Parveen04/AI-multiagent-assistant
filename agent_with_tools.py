# agent_with_tools.py
import os
import asyncio
import re
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Validate key
if not GROQ_API_KEY:
    print("Warning: GROQ_API_KEY not set in environment. Set it in .env or as env var.")

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)

app = Flask(__name__)
CORS(app)


# -----------------------
# Weather utilities
# -----------------------
def parse_weather_query(text):
    text = (text or "").lower()
    weather_keywords = [
        "weather", "temperature", "hot", "cold",
        "forecast", "rain", "sunny", "wind", "humidity"
    ]
    if not any(word in text for word in weather_keywords):
        return None

    city_match = re.search(r"in ([a-zA-Z\s]+)", text)
    city = city_match.group(1).strip() if city_match else None
    day = "tomorrow" if "tomorrow" in text else "today"
    return {"city": city, "day": day}


def get_weather(city, day="today"):
    if not city:
        return "Please specify a city."

    try:
        geo = requests.get(
            f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1",
            timeout=8
        ).json()
    except Exception as e:
        return f"Geocoding error: {e}"

    if "results" not in geo or len(geo["results"]) == 0:
        return f"City '{city}' not found."

    lat = geo["results"][0]["latitude"]
    lon = geo["results"][0]["longitude"]

    try:
        weather = requests.get(
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            f"&current_weather=true&daily=temperature_2m_max,temperature_2m_min&timezone=auto",
            timeout=8
        ).json()
    except Exception as e:
        return f"Weather API error: {e}"

    if day == "today":
        current = weather.get("current_weather", {})
        temp = current.get("temperature")
        wind = current.get("windspeed")
        if temp is None:
            return "Weather data unavailable."
        return f"Today's weather in {city.title()}: {temp}°C, Wind {wind} km/h."
    else:
        daily = weather.get("daily", {})
        try:
            max_t = daily["temperature_2m_max"][1]
            min_t = daily["temperature_2m_min"][1]
            return f"Tomorrow's forecast for {city.title()}: {min_t}°C to {max_t}°C."
        except Exception:
            return "Tomorrow's forecast unavailable."


# -----------------------
# Summarizer (Groq)
# -----------------------
async def summarizer(text: str, mode: str):
    tasks = {
        "summary_short": "Summarize in 2 lines:",
        "summary_medium": "Summarize in 4–5 lines:",
        "summary_long": "Give a detailed summary:",
        "paraphrase": "Paraphrase this text in simple English:",
        "grammar": "Correct grammar and rewrite this:",
        "translate": "Translate this to Tamil:"
    }
    prompt = tasks.get(mode, "Summarize this:")
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a helpful summarization assistant."},
                {"role": "user", "content": f"{prompt}\n\n{text}"}
            ]
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Summarizer error: {e}"


# -----------------------
# General chat (Groq)
# -----------------------
async def general_answer(query: str):
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": query}]
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"General AI error: {e}"


# -----------------------
# Tool picker
# -----------------------
async def pick_tool(text: str, mode: str):
    # If explicit summarizer mode selected
    if mode and (mode.startswith("summary") or mode in ["paraphrase", "grammar", "translate"]):
        return await summarizer(text, mode)

    # Weather detection
    parsed = parse_weather_query(text)
    if parsed and parsed.get("city"):
        return get_weather(parsed["city"], parsed["day"])

    # Fallback to general chat
    return await general_answer(text)


# -----------------------
# API route
# -----------------------
@app.route("/process", methods=["POST"])
def process():
    data = request.json or {}
    text = data.get("text", "")
    mode = data.get("mode", "")

    if not text:
        return jsonify({"output": "No text provided."})

    try:
        out = asyncio.run(pick_tool(text, mode))
    except Exception as e:
        out = f"Server error: {e}"

    return jsonify({"output": out})


# -----------------------
# Run server
# -----------------------
if __name__ == "__main__":
    print("Starting server on http://127.0.0.1:5001")
    app.run(port=5001, debug=True)
