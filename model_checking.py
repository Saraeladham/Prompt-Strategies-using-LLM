import requests
import os
from dotenv import load_dotenv

load_dotenv()

url     = "https://api.groq.com/openai/v1/models"
headers = {"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"}

response = requests.get(url, headers=headers)
models   = response.json()["data"]

print("\n── Active Groq Models Right Now ───────────")
for m in sorted(models, key=lambda x: x["id"]):
    print(f"  {m['id']}")