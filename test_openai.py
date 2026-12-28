import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

response = client.responses.create(
    model="gpt-5.4-mini",
    input="Explain what an AI agent is in two simple sentences.",
    max_output_tokens=100
)

print("\nAI Response:")
print(response.output_text)