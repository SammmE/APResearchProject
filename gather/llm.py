import time
from groq import Groq, RateLimitError, APIConnectionError, InternalServerError, APITimeoutError

from gather.config import GROQ_API_KEY, AGENT_MODEL, TEMPERATURE

_groq_client = Groq(api_key=GROQ_API_KEY, max_retries=0, timeout=15.0)

def generate_chat_response(messages, max_tokens=256):
    """Call Groq API with robust retry logic for rate limits and connection errors."""
    wait_time = 2.0
    max_wait = 60.0
    while True:
        try:
            response = _groq_client.chat.completions.create(
                model=AGENT_MODEL,
                temperature=TEMPERATURE,
                messages=messages,
                timeout=15.0,
            )
            content = response.choices[0].message.content
            if not content:
                print(f"    [LLM Debug] Received blank content. Finish reason: {response.choices[0].finish_reason}")
            return content or ""
        except RateLimitError as e:
            retry_after = e.response.headers.get("retry-after") if e.response is not None else None
            try:
                sleep_time = float(retry_after) if retry_after else 60.0
            except ValueError:
                sleep_time = 60.0
            print(f"    [Rate Limit] Sleeping for {sleep_time}s...")
            time.sleep(sleep_time)
        except (APIConnectionError, InternalServerError, APITimeoutError) as e:
            print(f"    [API Error] {e.__class__.__name__}: {e}. Retrying in {wait_time}s...")
            time.sleep(wait_time)
            wait_time = min(max_wait, wait_time * 2)
