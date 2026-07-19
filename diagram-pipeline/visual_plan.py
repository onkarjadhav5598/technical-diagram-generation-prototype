"""
visual_plan.py

Takes a prompt + its classification and produces a structured "visual plan":
the component list, order, connections, and structure type that downstream
renderers (DSL or image-gen) consume.

If the classification came from the lookup table, we already have the
component list -- so we skip the LLM call and build the plan directly.
Only prompts that fell through to the LLM classifier need an LLM call here.
"""

import json

from google.genai import types

from classifier import get_client, GEMINI_MODEL

PLAN_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "title": {"type": "STRING"},
        "structure_type": {
            "type": "STRING",
            "enum": ["stacked_layers", "sequence", "network", "hierarchy", "cycle", "other"],
        },
        "components": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "label": {"type": "STRING"},
                    "order": {"type": "INTEGER"},
                },
                "required": ["id", "label", "order"],
            },
        },
        "connections": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "from": {"type": "STRING"},
                    "to": {"type": "STRING"},
                },
                "required": ["from", "to"],
            },
        },
    },
    "required": ["title", "structure_type", "components", "connections"],
}

PLAN_PROMPT = """Turn the following diagram request into a structured visual plan.

Diagram request: "{prompt}"
Classification context: {classification}
"""


def _plan_from_known_components(prompt: str, classification: dict) -> dict:
    """Build a plan directly from a lookup-table match, no LLM call needed."""
    components = classification.get("components", [])
    structure_type = classification.get("structure_type", "other")

    plan_components = [
        {"id": f"c{i+1}", "label": label, "order": i + 1}
        for i, label in enumerate(components)
    ]

    connections = []
    if structure_type in ("stacked_layers", "sequence", "cycle"):
        for i in range(len(plan_components) - 1):
            connections.append(
                {"from": plan_components[i]["id"], "to": plan_components[i + 1]["id"]}
            )
        if structure_type == "cycle" and len(plan_components) > 1:
            connections.append(
                {"from": plan_components[-1]["id"], "to": plan_components[0]["id"]}
            )

    return {
        "title": classification.get("matched_entity", prompt).title(),
        "structure_type": structure_type,
        "components": plan_components,
        "connections": connections,
    }


def _plan_from_llm(prompt: str, classification: dict) -> dict:
    client = get_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=PLAN_PROMPT.format(
            prompt=prompt, classification=json.dumps(classification)
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=PLAN_SCHEMA,
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    try:
        return json.loads(response.text)
    except json.JSONDecodeError as e:
        print("---- RAW MODEL OUTPUT (failed to parse) ----")
        print(response.text)
        print("---------------------------------------------")
        raise e


def generate_plan(prompt: str, classification: dict) -> dict:
    """Main entry point: use known components if we have them, else ask Gemini."""
    if classification.get("source") == "lookup_table" and classification.get("components"):
        return _plan_from_known_components(prompt, classification)
    return _plan_from_llm(prompt, classification)


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    from classifier import classify

    test_prompt = "draw an OSI model"
    c = classify(test_prompt)
    plan = generate_plan(test_prompt, c)
    print(json.dumps(plan, indent=2))