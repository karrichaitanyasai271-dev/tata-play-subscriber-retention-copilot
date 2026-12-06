"""Call the chat model, mock by default, live only if LLM_MODE=live."""
import os
import time

import mock_llm

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-4o-mini"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send messages to the model and return the reply text only."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if os.getenv("LLM_MODE") == "live":
        import requests
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        post = requests.post
    else:
        headers = {"Authorization": "Bearer mock-key", "Content-Type": "application/json"}
        post = mock_llm.post
    for attempt in range(4):
        resp = post(URL, headers=headers, json=payload, timeout=30)
        if resp.status_code == 429 and attempt < 3:
            time.sleep(0.05 * (2 ** attempt))
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"LLM call failed with status {resp.status_code}")
        data = resp.json()
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            print("Note: finish_reason is 'length', the answer was cut short.")
        return choice["message"]["content"]
    raise RuntimeError("LLM call failed after 3 retries")