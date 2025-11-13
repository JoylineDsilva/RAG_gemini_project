# src/gemini_client.py
"""
Lightweight Gemini / Google Generative API client using API key.
This is a generic POST wrapper — replace GEMINI_ENDPOINT and GEMINI_MODEL in config.py.

NOTE: Google/Vertex APIs evolve; if your console shows a different endpoint or auth method,
update GEMINI_ENDPOINT in config.py accordingly. This code uses an API key appended as ?key=<API_KEY>.
"""

import os
import requests
import json
from typing import Dict
from .config import GEMINI_API_KEY, GEMINI_ENDPOINT, GEMINI_MODEL

# Build endpoint: user-configured string with {model} placeholder
ENDPOINT = GEMINI_ENDPOINT.format(model=GEMINI_MODEL)

def generate_text(prompt: str, max_output_tokens: int = 256, temperature: float = 0.2) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set. Place it in .env or export GEMINI_API_KEY.")

    url = ENDPOINT + f"?key={GEMINI_API_KEY}"
    payload = {
        "prompt": {
            "text": prompt
        },
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens
    }
    headers = {"Content-Type": "application/json"}
    resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text}")
    j = resp.json()
    # The exact JSON path depends on the API; try a few common fields
    # Try to extract a generated text from likely fields
    if "candidates" in j and isinstance(j["candidates"], list) and len(j["candidates"])>0:
        return j["candidates"][0].get("content", j["candidates"][0].get("output", "")) or ""
    if "output" in j and isinstance(j["output"], dict):
        # some APIs use output->text
        return j["output"].get("text", "")
    # fallback: raw string form
    return json.dumps(j)
