"""
classifier.py

Classifies a diagram request into a bucket ("image_gen" or "dsl_render")
using two layers:
  1. A hand-curated lookup table (known_diagrams.json) for diagrams
     you already know the exact structure of.
  2. A Gemini LLM fallback for anything not in the table.
"""

import json
import os
from pathlib import Path

from google import genai
from google.genai import types

BASE_DIR = Path(__file__).parent
KNOWN_DIAGRAMS_PATH = BASE_DIR / "known_diagrams.json"

with open(KNOWN_DIAGRAMS_PATH, "r", encoding="utf-8") as f:
    KNOWN_DIAGRAMS = json.load(f)

_client = None

GEMINI_MODEL = "gemini-flash-latest"

CLASSIFY_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "bucket": {"type": "STRING", "enum": ["image_gen", "dsl_render"]},
        "estimated_component_count": {"type": "INTEGER"},
        "requires_exact_labels": {"type": "BOOLEAN"},
        "requires_exact_topology": {"type": "BOOLEAN"},
        "structure_type": {
            "type": "STRING",
            "enum": ["stacked_layers", "sequence", "network", "hierarchy", "cycle", "other"],
        },
        "reasoning": {"type": "STRING"},
    },
    "required": [
        "bucket",
        "estimated_component_count",
        "requires_exact_labels",
        "requires_exact_topology",
        "structure_type",
        "reasoning",
    ],
}


def get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your .env file and make "
                "sure load_dotenv() runs before this is called."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def lookup_match(prompt: str) -> dict | None:
    """Check the prompt against the known-diagram lookup table."""
    p = prompt.lower()
    for key, meta in KNOWN_DIAGRAMS.items():
        candidates = [key] + meta.get("aliases", [])
        if any(c in p for c in candidates):
            result = dict(meta)
            result["matched_entity"] = key
            result["source"] = "lookup_table"
            return result
    return None


LLM_CLASSIFY_PROMPT = """Classify the following diagram request.

Rules for choosing the bucket:
- Choose "dsl_render" if labels must be exactly correct, if the topology/order
  matters precisely, or if there are more than ~5 components.
- Choose "image_gen" if the request is a simple illustration, icon, or loose
  concept where minor visual imperfection is acceptable.

Keep the "reasoning" field to one short plain sentence, no quotes or special characters.

Diagram request: "{prompt}"
"""


def llm_classify(prompt: str) -> dict:
    """Fallback classifier using Gemini for prompts not in the lookup table."""
    client = get_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=LLM_CLASSIFY_PROMPT.format(prompt=prompt),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CLASSIFY_SCHEMA,
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    try:
        result = json.loads(response.text)
    except json.JSONDecodeError as e:
        print("---- RAW MODEL OUTPUT (failed to parse) ----")
        print(response.text)
        print("---------------------------------------------")
        raise e
    result["source"] = "llm_fallback"
    return result


def classify(prompt: str) -> dict:
    """Main entry point: try the lookup table first, then fall back to Gemini."""
    match = lookup_match(prompt)
    if match:
        return match
    return llm_classify(prompt)


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    test_prompts = [
        "draw an OSI model",
        "diagram our microservice architecture",
        "show a simple client-server request",
    ]
    for p in test_prompts:
        print(f"\nPrompt: {p}")
        print(json.dumps(classify(p), indent=2))