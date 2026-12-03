"""Test script to verify Google GenAI SDK configuration."""
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
print(f"API Key loaded: {api_key[:10]}..." if api_key else "No API key found")

client = genai.Client(api_key=api_key)

print("\n📋 Available Gemini models:")
for model in client.models.list():
    if "gemini" in model.name.lower():
        print(f"  - {model.name}")

response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents="Say hello in one short sentence.",
)
print(f"\n✅ Test generation successful: {response.text.strip()}")
