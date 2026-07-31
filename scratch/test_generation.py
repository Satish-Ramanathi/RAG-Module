import requests
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

def test_model(model_name):
    print(f"\nTesting generation with {model_name}...")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": "Hello, write a 1-sentence welcome greeting."}]}],
        "generationConfig": {"temperature": 0.7}
    }
    res = requests.post(url, headers=headers, json=payload)
    print("Status Code:", res.status_code)
    if res.status_code == 200:
        print("Response Text:", res.json()["candidates"][0]["content"]["parts"][0]["text"])
    else:
        print("Response:", res.text)

test_model("gemini-2.0-flash")
test_model("gemini-3.5-flash)