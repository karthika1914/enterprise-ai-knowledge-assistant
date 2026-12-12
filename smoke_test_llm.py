import os

from dotenv import load_dotenv
from google import genai

load_dotenv()  # reads GEMINI_API_KEY and GEMINI_MODEL from .env

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL")

if not api_key or not model:
    raise SystemExit("Set GEMINI_API_KEY and GEMINI_MODEL in your .env file first.")

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model=model,
    contents="Reply with exactly these words: LLM connection OK",
)

print("Model:", model)
print("Response:", response.text)