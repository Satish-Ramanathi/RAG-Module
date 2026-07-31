import requests
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={api_key}"
headers = {"Content-Type": "application/json"}
payload = {
    "model": "models/gemini-embedding-001",
    "content": {"parts": [{"text": "Hello world!"}]}
}
res = requests.post(url, headers=headers, json=payload)
print("Status Code:", res.status_code)
if res.status_code == 200:
    embedding = res.json()["embedding"]["values"]
    print("Embedding length:", len(embedding))
    print("First 5 values:", embedding[:5])
else:
    print("Response:", res.text)
