
import os
from dotenv import load_dotenv
from openai import OpenAI, APIStatusError

load_dotenv()

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL")
)

try:
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL"),
        messages=[
            {"role": "user", "content": "Say hello in French."}
        ]
    )

    print(response.choices[0].message.content)

except APIStatusError as e:
    print("HTTP STATUS:", e.status_code)
    print("ERROR BODY:", e.response.text)

except Exception as e:
    print("ERROR TYPE:", type(e).__name__)
    print("ERROR:", str(e))
