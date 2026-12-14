"""Session-only BYOK sentiment requests. Credentials never enter caches or disk."""
from __future__ import annotations

import json
import re
from typing import Any


def classify_with_key(text: str, provider: str, model: str, api_key: str) -> dict[str, Any]:
    """Request strict JSON sentiment from a user-configured LLM provider."""
    prompt = "Classify the sentiment of this product review. Return only strict JSON with label (positive, neutral, negative) and confidence (0 to 1). Review: " + text[:8000]
    if provider == "OpenAI":
        from openai import OpenAI
        response = OpenAI(api_key=api_key, timeout=30).chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], temperature=0, response_format={"type": "json_object"})
        raw = response.choices[0].message.content or "{}"
    elif provider == "Anthropic":
        from anthropic import Anthropic
        response = Anthropic(api_key=api_key, timeout=30).messages.create(model=model, max_tokens=100, temperature=0, messages=[{"role": "user", "content": prompt}])
        raw = "".join(getattr(block, "text", "") for block in response.content)
    else:
        from google import genai
        client = genai.Client(api_key=api_key, http_options={"timeout": 30_000})
        response = client.models.generate_content(model=model, contents=prompt + "\nRespond with JSON only.")
        raw = response.text or "{}"
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    data = json.loads(match.group(0) if match else raw)
    label = str(data.get("label", "neutral")).lower()
    if label not in {"positive", "neutral", "negative"}:
        raise ValueError("The model returned an unsupported sentiment label.")
    return {"label": label, "confidence": max(0.0, min(1.0, float(data.get("confidence", 0.5))))}
