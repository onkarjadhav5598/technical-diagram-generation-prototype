"""
app_pipeline.py

The orchestrator: ties together classify -> plan -> route -> render
into a single function call. This is the entry point everything else
(Streamlit UI, evaluation script, quick CLI tests) should import from.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # must run before classifier.py / visual_plan.py touch env vars

from classifier import classify
from visual_plan import generate_plan
from renderers.dsl_render import render_dsl
from renderers.image_gen import render_image


def run_pipeline(prompt: str, out_dir: str = "output") -> dict:
    """
    Run the full pipeline for a single prompt.

    Returns a dict with:
      - prompt: the original input
      - classification: the classifier's JSON output
      - plan: the visual plan JSON
      - image_path: local path to the rendered diagram
      - renderer_used: "dsl_render" or "image_gen"
    """
    os.makedirs(out_dir, exist_ok=True)

    classification = classify(prompt)
    plan = generate_plan(prompt, classification)

    bucket = classification.get("bucket", "dsl_render")

    if bucket == "dsl_render":
        image_path = render_dsl(plan, out_path=os.path.join(out_dir, "diagram"))
    else:
        image_path = render_image(plan, out_path=os.path.join(out_dir, "diagram.png"))

    return {
        "prompt": prompt,
        "classification": classification,
        "plan": plan,
        "image_path": image_path,
        "renderer_used": bucket,
    }


if __name__ == "__main__":
    import json
    import sys

    # Usage: python app_pipeline.py "draw an OSI model"
    prompt = sys.argv[1] if len(sys.argv) > 1 else "draw an OSI model"

    result = run_pipeline(prompt)

    print("\n=== CLASSIFICATION ===")
    print(json.dumps(result["classification"], indent=2))

    print("\n=== VISUAL PLAN ===")
    print(json.dumps(result["plan"], indent=2))

    print(f"\n=== RENDERED VIA: {result['renderer_used']} ===")
    print(f"Saved to: {result['image_path']}")