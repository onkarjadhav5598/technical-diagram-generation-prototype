"""
evaluate.py

Automated evaluation: runs OCR on a rendered diagram and checks whether
the labels from the visual plan actually appear, legibly, in the output.
This is what turns "it worked once" into a measurable success rate.
"""

import pytesseract
from PIL import Image


def check_labels(image_path: str, expected_labels: list[str]) -> dict:
    """
    Run OCR on the rendered image and compare against expected labels.

    Returns a dict with found/missing labels and a 0-1 score.
    """
    text = pytesseract.image_to_string(Image.open(image_path)).lower()

    found = []
    missing = []
    for label in expected_labels:
        if label.lower() in text:
            found.append(label)
        else:
            missing.append(label)

    score = len(found) / len(expected_labels) if expected_labels else 1.0

    return {
        "image_path": image_path,
        "expected_labels": expected_labels,
        "found": found,
        "missing": missing,
        "score": round(score, 2),
    }


def evaluate_pipeline_result(result: dict) -> dict:
    """
    Convenience wrapper: takes the dict returned by run_pipeline() in
    app_pipeline.py and runs the label check against its plan + image.
    """
    plan = result["plan"]
    expected_labels = [c["label"] for c in plan.get("components", [])]
    eval_result = check_labels(result["image_path"], expected_labels)
    eval_result["prompt"] = result["prompt"]
    eval_result["renderer_used"] = result["renderer_used"]
    return eval_result


if __name__ == "__main__":
    import json
    import sys

    sys.path.insert(0, ".")
    from app_pipeline import run_pipeline

    prompt = sys.argv[1] if len(sys.argv) > 1 else "draw an OSI model"

    result = run_pipeline(prompt)
    eval_result = evaluate_pipeline_result(result)

    print(json.dumps(eval_result, indent=2))