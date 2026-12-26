import os, json, urllib.request
from dotenv import load_dotenv

load_dotenv()
req = urllib.request.Request(
    "https://api.groq.com/openai/v1/models",
    headers={
        "Authorization": "Bearer " + os.getenv("GROQ_API_KEY"),
        "User-Agent": "greenprompt/0.1"
    }
)
data = json.load(urllib.request.urlopen(req))
for m in data["data"]:
    print(m["id"])