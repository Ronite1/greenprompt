from dotenv import load_dotenv
from litellm import completion

load_dotenv()  # reads your key from the .env file

response = completion(
    model="groq/openai/gpt-oss-20b",
    messages=[{"role": "user", "content": "Say hello in one short sentence"}]
)

print("Answer:", response.choices[0].message.content)
print("Tokens used:", response.usage.total_tokens)