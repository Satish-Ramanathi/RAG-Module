import requests
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
print("Using API key starting with:", api_key[:10] if api_key else "None")

url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
res = requests.get(url)
print("Status Code:", res.status_code)
if res.status_code == 200:
    models = res.json().get("models", [])
    print("Available models:")
    for m in models:
        name = m.get("name", "")
        methods = m.get("supportedGenerationMethods", [])
        print(f"- {name} (Supported methods: {methods})")
else:
    print("Response:", res.text)
