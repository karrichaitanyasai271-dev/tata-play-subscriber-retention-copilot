"""Demos for llm_client: errors, cut-off answers, memory and rate limits."""
import mock_llm
from llm_client import URL, call_llm


def main():
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.0,
        "max_tokens": 300,
    }

    # demo 1: no Authorization header -> 401
    mock_llm.reset()
    resp = mock_llm.post(URL, headers={}, json=payload)
    print(f"no header: status {resp.status_code}")

    # demo 2: wrong URL -> 404
    mock_llm.reset()
    resp = mock_llm.post(
        "https://openrouter.ai/api/v1/wrong",
        headers={"Authorization": "Bearer mock-key", "Content-Type": "application/json"},
        json=payload,
    )
    print(f"wrong URL: status {resp.status_code}")

    # demo 3: max_tokens=3 -> finish_reason length, short answer
    mock_llm.reset()
    resp = mock_llm.post(
        URL,
        headers={"Authorization": "Bearer mock-key", "Content-Type": "application/json"},
        json={**payload, "messages": [{"role": "user", "content": "What is my name?"}], "max_tokens": 3},
    )
    print(f"max_tokens=3: finish_reason {resp.json()['choices'][0]['finish_reason']}, "
          f"text {resp.json()['choices'][0]['message']['content']!r}")
    print(f"call_llm max_tokens=3: {call_llm([{'role': 'user', 'content': 'What is my name?'}], max_tokens=3)!r}")

    # demo 4: memory, in one call with history and in one call alone
    mock_llm.reset()
    with_history = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"with history: {with_history}")
    mock_llm.reset()
    alone = call_llm([{"role": "user", "content": "What is my name?"}])
    print(f"alone: {alone}")

    # demo 5: 30 calls, every 9th post call is rate limited, retry succeeds
    mock_llm.reset()
    before = mock_llm._state["calls"]
    for _ in range(30):
        call_llm([{"role": "user", "content": "Hello"}])
    total = mock_llm._state["calls"] - before
    print(f"30 calls: total post calls {total}, rate-limited {total - 30}")


if __name__ == "__main__":
    main()