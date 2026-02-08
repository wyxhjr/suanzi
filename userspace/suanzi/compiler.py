"""
suanzi compiler
Jinja2-based BPF code generator
"""

from jinja2 import Environment, FileSystemLoader
import json
import sys
from pathlib import Path


def load_template(template_name):
    """Load Jinja2 template"""
    template_dir = Path(__file__).parent.parent / "templates"
    env = Environment(loader=FileSystemLoader(str(template_dir)))
    return env.get_template(template_name)


def generate_bpf_from_model(model_json, output_file):
    """Generate BPF C code from model JSON"""

    with open(model_json) as f:
        model_config = json.load(f)

    layers = model_config.get("layers", [])
    if not layers:
        raise ValueError("Model has no layers")

    # Prepare layer data for template
    layer_data = []
    for layer in layers:
        layer_info = {
            "name": layer.get("name", f"layer_{len(layer_data)}"),
            "type": layer.get("type"),
            "input_size": layer.get("input_size"),
            "output_size": layer.get("output_size"),
        }

        # Add layer-specific parameters
        params = layer.get("params", {})
        if "window" in params:
            layer_info["window"] = params["window"]

        layer_data.append(layer_info)

    # Template variables
    template_vars = {
        "model_name": model_config.get("name", "model"),
        "model_id": model_config.get("model_id", 1),
        "input_size": layer_data[0]["input_size"],
        "output_size": layer_data[-1]["output_size"],
        "num_layers": len(layer_data),
        "qfmt": "0",  # NNOS_QFMT_Q8_8
        "layers": layer_data,
    }

    # Load and render template
    template = load_template("model.bpf.c.j2")
    bpf_code = template.render(**template_vars)

    # Write output
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        f.write(bpf_code)

    print(f"Generated BPF code: {output_path}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 suanzi_compiler.py <model.json> <output.bpf.c>")
        sys.exit(1)

    model_json = sys.argv[1]
    output_file = sys.argv[2]

    sys.exit(generate_bpf_from_model(model_json, output_file))