# Run this once to see which Gemini models your API key can actually use:
#   python list_models.py
from google import genai
import os
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
print("Models that support generateContent for your key:\n")
for m in client.models.list():
    if "generateContent" in (m.supported_actions or []):
        print(" -", m.name)