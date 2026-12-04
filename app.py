import os, json, re, traceback
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
app = FastAPI(title="AI Dukaan Diary API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Common local Indian kirana store rates (in ₹) for prototype demo
COMMON_PRICES = {
    "milk / doodh (1 packet / 500ml)": 30,
    "bread (1 packet)": 40,
    "brown bread (1 packet)": 50,
    "egg / anda (1 piece)": 7,
    "paneer (200g)": 85,
    "dahi / curd (1 cup / 400g)": 35,
    "butter / makkhan (100g)": 58,
    "atta / wheat flour (1 kg)": 42,
    "rice / chawal (1 kg)": 55,
    "sugar / chini (1 kg)": 45,
    "salt / namak (1 kg)": 28,
    "toor dal / arhar dal (1 kg)": 150,
    "mustard oil / sarso tel (1 litre)": 145,
    "refined oil (1 litre)": 130,
    "tea / chai patti (250g)": 110,
    "maggi / noodles (1 packet)": 14,
    "biscuit / parle-g (1 packet)": 10,
    "chips / namkeen (1 packet)": 20,
    "cold drink (1 bottle / 750ml)": 40,
    "water bottle / paani (1 litre)": 20,
    "soap / sabun (1 bar)": 35,
    "detergent / surf (1 kg)": 120,
    "toothpaste (100g)": 55,
    "shampoo pouch (1 sachet)": 2,
    "matchbox / machis (1 box)": 2,
    "default_unlisted_item": 25,
}

diary_data = {
    "sales": [],
    "bought": [],
    "udhaar": [],
    "missed": [],
    "total_sales_rupees": 0,
    "total_bought_rupees": 0,
    "total_udhaar_rupees": 0,
    "profit_rupees": 0,
}


def safe_int(val):
    try:
        if isinstance(val, (int, float)):
            return int(round(val))
        digits = re.findall(r"\d+", str(val))
        return int(digits[0]) if digits else 0
    except Exception:
        return 0


def get_active_chat_model(client):
    models = [m.id for m in client.models.list().data]
    for preferred in ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant", "qwen/qwen3-32b"]:
        if preferred in models:
            return preferred
    for m in models:
        if "whisper" not in m and "guard" not in m and "tts" not in m:
            return m
    return models[0]


@app.get("/")
def health_check():
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return {
        "status": "AI Dukaan Diary Backend is Live!",
        "active_model": get_active_chat_model(client),
        "totals": {
            "sales_rupees": diary_data["total_sales_rupees"],
            "bought_rupees": diary_data["total_bought_rupees"],
            "udhaar_rupees": diary_data["total_udhaar_rupees"],
            "profit_rupees": diary_data["profit_rupees"],
        },
    }


@app.post("/process-text")
async def process_text(payload: dict):
    transcript = payload.get("text", "")
    # Reuses the exact same AI sorting & profit calculation as voice!
    client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)
    chat_model = get_active_chat_model(client)
    prompt = f"""
    You are AI Dukaan Diary for an Indian kirana shopkeeper. Entry: "{transcript}"
    Use these default rates ONLY if no rupee amount was stated: {json.dumps(COMMON_PRICES)}
    Return ONLY valid JSON with keys: "sales", "sales_rupees", "bought", "bought_rupees", "udhaar", "udhaar_rupees", "missed", "spoken_reply".
    """
    chat = client.chat.completions.create(
        model=chat_model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    result = json.loads(chat.choices[0].message.content)
    diary_data["sales"].extend(result.get("sales", []))
    diary_data["bought"].extend(result.get("bought", []))
    diary_data["udhaar"].extend(result.get("udhaar", []))
    diary_data["missed"].extend(result.get("missed", []))
    diary_data["total_sales_rupees"] += safe_int(result.get("sales_rupees", 0))
    diary_data["total_bought_rupees"] += safe_int(result.get("bought_rupees", 0))
    diary_data["total_udhaar_rupees"] += safe_int(result.get("udhaar_rupees", 0))
    diary_data["profit_rupees"] = diary_data["total_sales_rupees"] - diary_data["total_bought_rupees"]
    return {"heard": transcript, "spoken_reply": result.get("spoken_reply", "जी, दर्ज हो गया।"), "diary": diary_data}


@app.post("/process-voice")
async def process_voice(audio: UploadFile = File(...)):
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)
        audio_bytes = await audio.read()

        transcript = client.audio.transcriptions.create(
            file=(audio.filename or "voice.m4a", audio_bytes),
            model="whisper-large-v3-turbo",
        ).text

        chat_model = get_active_chat_model(client)
        prompt = f"""
        You are AI Dukaan Diary, a warm Hindi voice assistant for an Indian kirana shopkeeper.
        Shopkeeper said: "{transcript}"

        Use these local default rates ONLY when the shopkeeper did not state a rupee amount:
        {json.dumps(COMMON_PRICES)}

        Return ONLY valid JSON with exact keys:
        - "sales": list of items sold to customers with price (e.g. "Carrot (1 kg) +₹40")
        - "sales_rupees": integer total rupee value of sales in this voice note (0 if none)
        - "bought": list of stock items purchased/bought by shopkeeper with price (e.g. "Lemon (5 kg) -₹150")
        - "bought_rupees": integer total rupee value of stock bought/expenses in this voice note (0 if none)
        - "udhaar": list of credit entries (e.g. "Ramesh uncle - ₹50")
        - "udhaar_rupees": integer total rupee value of udhaar in this voice note (0 if none)
        - "missed": list of out-of-stock items requested by customers (strings)
        - "spoken_reply": Short, warm 1-sentence confirmation in spoken Hindi (Devanagari) mentioning items and rupee total saved.
        """
        chat = client.chat.completions.create(
            model=chat_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        result = json.loads(chat.choices[0].message.content)

        diary_data["sales"].extend(result.get("sales", []))
        diary_data["bought"].extend(result.get("bought", []))
        diary_data["udhaar"].extend(result.get("udhaar", []))
        diary_data["missed"].extend(result.get("missed", []))

        diary_data["total_sales_rupees"] += safe_int(result.get("sales_rupees", 0))
        diary_data["total_bought_rupees"] += safe_int(result.get("bought_rupees", 0))
        diary_data["total_udhaar_rupees"] += safe_int(result.get("udhaar_rupees", 0))
        diary_data["profit_rupees"] = (
            diary_data["total_sales_rupees"] - diary_data["total_bought_rupees"]
        )

        return {
            "heard": transcript,
            "spoken_reply": result.get("spoken_reply", "जी, दर्ज हो गया।"),
            "diary": diary_data,
        }
    except Exception as e:
        return {"error": str(e), "details": traceback.format_exc()}


@app.get("/bedtime-report")
def bedtime_report():
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)
        chat_model = get_active_chat_model(client)
        prompt = f"""
        Create a warm, natural 3-sentence Raat Ki Report in simple spoken Hindi (Devanagari script) for a kirana shopkeeper.
        Total Sales Today: ₹{diary_data['total_sales_rupees']} ({diary_data['sales']})
        Total Stock Bought/Expenses Today: ₹{diary_data['total_bought_rupees']} ({diary_data['bought']})
        Net Profit Today: ₹{diary_data['profit_rupees']}
        Total Udhaar Today: ₹{diary_data['total_udhaar_rupees']} ({diary_data['udhaar']})
        Missed items customers asked for: {diary_data['missed']}
        Mention today's sales, net profit, pending udhaar, and 1 smart restocking tip for tomorrow.
        """
        chat = client.chat.completions.create(
            model=chat_model,
            messages=[{"role": "user", "content": prompt}],
        )
        return {
            "spoken_report": chat.choices[0].message.content,
            "diary": diary_data,
        }
    except Exception as e:
        return {"error": str(e)}


@app.post("/reset")
def reset_day():
    diary_data["sales"].clear()
    diary_data["bought"].clear()
    diary_data["udhaar"].clear()
    diary_data["missed"].clear()
    diary_data["total_sales_rupees"] = 0
    diary_data["total_bought_rupees"] = 0
    diary_data["total_udhaar_rupees"] = 0
    diary_data["profit_rupees"] = 0
    return {"status": "Diary reset to 0", "diary": diary_data}
	
