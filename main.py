import os
import time
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="AI Inference API")

# Gemini's OpenAI-compatible endpoint -> same request/response format as the lab
API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
# Tried in order; if the first is overloaded (503) we fall back to the next
MODELS = [
    os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
    "gemini-flash-lite-latest",
]
RETRY_STATUS = {429, 500, 503, 504}


class PromptRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)


def call_gemini(token, messages, max_tokens=1000):
    """POST to Gemini with retries (also on timeouts). Raises if all attempts fail."""
    last_resp, last_exc = None, None
    for model in MODELS:
        for attempt in range(3):
            try:
                response = requests.post(
                    API_URL,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": messages,
                        # Gemini "thinking" tokens count toward max_tokens,
                        # so a small value (e.g. 250) can come back empty.
                        "max_tokens": max_tokens,
                        "reasoning_effort": "low",   # less thinking = faster
                    },
                    timeout=90,
                )
            except (requests.Timeout, requests.ConnectionError) as e:
                last_exc = e
                print(f"[{model}] attempt {attempt + 1} -> {type(e).__name__}")
                time.sleep(2 * (attempt + 1))
                continue
            if response.ok:
                return response.json()
            last_resp, last_exc = response, None
            print(f"[{model}] attempt {attempt + 1} -> {response.status_code}: {response.text[:200]}")
            if response.status_code not in RETRY_STATUS:
                break  # e.g. 400/401/404: retrying will not help
            time.sleep(2 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    last_resp.raise_for_status()


@app.get("/")
def home():
    return {"message": "AI Inference API is running"}


@app.post("/generate")
def generate(data: PromptRequest):
    token = os.getenv("GEMINI_API_KEY")
    if not token:
        raise HTTPException(status_code=500, detail="API token is not configured")

    try:
        result = call_gemini(
            token,
            [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": data.prompt},
            ],
        )
        return {
            "prompt": data.prompt,
            "answer": result["choices"][0]["message"]["content"],
        }

    except requests.HTTPError as e:
        # Real reason is printed in the terminal running uvicorn
        print("PROVIDER ERROR:", e.response.status_code, e.response.text)
        raise HTTPException(
            status_code=502,
            detail=f"The model provider request failed ({e.response.status_code})",
        )
    except requests.RequestException as e:
        print("CONNECTION ERROR:", repr(e))
        raise HTTPException(status_code=502, detail="The model provider request failed")
    except (KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(status_code=502, detail="Unexpected model response")