"""
renderers/image_gen.py

Generative rendering path for the "image_gen" bucket.
Builds a text prompt from the visual plan (components + structure_type)
and calls Flux (via Hugging Face's free Inference Providers) to produce
the diagram.

Requires HF_TOKEN to be set in the environment (see .env).
Get a free token at https://huggingface.co/settings/tokens
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import InferenceClient

_hf_client = None

HF_IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"


def _get_hf_client() -> InferenceClient:
    global _hf_client
    if _hf_client is None:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError(
                "HF_TOKEN is not set. Get a free token at "
                "https://huggingface.co/settings/tokens and add it to your .env file."
            )
        _hf_client = InferenceClient(api_key=token)
    return _hf_client


def _build_prompt(plan: dict) -> str:
    """Turn a structured visual plan into a text prompt for the image model."""
    title = plan.get("title", "diagram")
    structure_type = plan.get("structure_type", "other")
    labels = [c["label"] for c in sorted(plan["components"], key=lambda x: x["order"])]

    structure_phrases = {
        "stacked_layers": "arranged as a vertical stack of labeled boxes, top to bottom",
        "sequence": "arranged left to right in a simple sequence with arrows",
        "cycle": "arranged in a circular flow with arrows looping back to the start",
        "network": "arranged as connected nodes with lines showing relationships",
        "hierarchy": "arranged as a top-down tree structure",
        "other": "arranged clearly with labeled components",
    }
    layout_desc = structure_phrases.get(structure_type, structure_phrases["other"])

    label_list = ", ".join(labels)
    prompt = (
        f"A clean, minimal technical diagram titled '{title}', {layout_desc}. "
        f"Components, clearly labeled with readable text: {label_list}. "
        f"Flat vector illustration style, white background, simple color-coded "
        f"boxes or icons, no photorealism, no extra decorative elements."
    )
    return prompt


def render_image(plan: dict, out_path: str = "output/diagram.png") -> str:
    """
    Generate a diagram image using Flux via Hugging Face Inference Providers
    and save it locally. Returns the local file path.
    """
    client = _get_hf_client()
    prompt = _build_prompt(plan)

    image = client.text_to_image(prompt, model=HF_IMAGE_MODEL)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    image.save(out_path)

    return out_path


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    sample_plan = {
        "title": "Water Cycle",
        "structure_type": "cycle",
        "components": [
            {"id": "c1", "label": "Evaporation", "order": 1},
            {"id": "c2", "label": "Condensation", "order": 2},
            {"id": "c3", "label": "Precipitation", "order": 3},
            {"id": "c4", "label": "Collection", "order": 4},
        ],
        "connections": [],
    }
    path = render_image(sample_plan, out_path="output/test_image.png")
    print(f"Saved to: {path}")