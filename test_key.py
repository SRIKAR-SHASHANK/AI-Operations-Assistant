from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
print(f"API Key: {api_key}")

if api_key and api_key.startswith('sk-or-v1-'):
    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b:free",  # Your working model
            messages=[{"role": "user", "content": "Say 'Hello World'"}],
            temperature=0.2,  # Your working temperature
            max_tokens=10
        )
        print("✅ API test successful!")
        print(f"Response: {response.choices[0].message.content}")
    except Exception as e:
        print(f"❌ API test failed: {e}")
else:
    print("❌ No valid API key found")