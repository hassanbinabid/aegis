"""
Minimal smoke test: confirms GROQ_API_KEY works with one basic chat completion.
Run: python scripts/smoke_test_groq.py
"""
import os
import sys
from dotenv import load_dotenv
from groq import Groq


def main() -> int:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        print("FAIL: GROQ_API_KEY not set in .env")
        return 1

    client = Groq(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": "Reply with exactly: pong"}],
            max_tokens=10,
        )
        content = response.choices[0].message.content
        print(f"Groq responded: {content!r}")
        print("SUCCESS: Groq API key is working.")
        return 0
    except Exception as e:
        print(f"FAIL: Groq API call raised an exception: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
