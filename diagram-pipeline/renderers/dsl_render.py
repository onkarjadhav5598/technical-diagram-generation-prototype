"""
renderers/dsl_render.py

Deterministic rendering path for the "dsl_render" bucket.
Turns a visual plan into a Graphviz diagram -- guarantees correct
topology and legible labels, since nothing here is generative.
"""

import graphviz


def render_dsl(plan: dict, out_path: str = "output/diagram") -> str:
    """
    Render a visual plan to a PNG using Graphviz.

    For stacked_layers structure types, lay components out top-to-bottom
    in a straight chain. Otherwise, let Graphviz's default layout engine
    handle it based on the connections list.
    """
    structure_type = plan.get("structure_type", "other")

    g = graphviz.Digraph(comment=plan.get("title", "diagram"))
    g.attr(rankdir="TB" if structure_type == "stacked_layers" else "LR")
    g.attr("node", shape="box", style="rounded,filled", fillcolor="#eef2ff",
           fontname="Helvetica", fontsize="12")

    for c in sorted(plan["components"], key=lambda x: x["order"]):
        g.node(c["id"], c["label"])

    for conn in plan.get("connections", []):
        g.edge(conn["from"], conn["to"])

    rendered_path = g.render(out_path, format="png", cleanup=True)
    return rendered_path


if __name__ == "__main__":
    sample_plan = {
        "title": "OSI Model",
        "structure_type": "stacked_layers",
        "components": [
            {"id": "c1", "label": "Application", "order": 1},
            {"id": "c2", "label": "Presentation", "order": 2},
            {"id": "c3", "label": "Session", "order": 3},
        ],
        "connections": [
            {"from": "c1", "to": "c2"},
            {"from": "c2", "to": "c3"},
        ],
    }
    path = render_dsl(sample_plan, out_path="output/test_diagram")
    print(f"Rendered to: {path}")