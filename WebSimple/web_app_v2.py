import logging
import os
import re
import uuid

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["CUDA_VISIBLE_DEVICES"] = "6,7"

try:
    import cadquery as cq
except ImportError as exc:
    raise ImportError(
        "cadquery is required for CAD code execution. Please install it first."
    ) from exc


MODEL_NAME = "gudo7208/CAD-Coder"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger(__name__)

PROMPT_PREFIX = (
    "Please create a CadQuery Python code to generate a model based on the following "
    "description. The reasoning process MUST BE enclosed within <think> </think> tags. "
    "The final CadQuery code MUST BE put in \\boxed{```python\n"
    "code\n"
    "```} with ONLY the executable code inside the box, nothing else.The final model "
    "is represented by r.\n\n"
    "In the <think> section, simulate the thought process of an engineer converting "
    "text descriptions into a CAD model. Follow these steps:\n\n"
    "1. **Description Analysis**:\n"
    "   - Break down the description into different parts or components\n"
    "   - Identify key parameters for each part (coordinate systems, Euler angles, "
    "translation vectors)\n"
    "   - Understand the spatial relationships and assembly sequence between parts\n\n"
    "2. **Coordinate System Planning**:\n"
    "   - Determine the coordinate systems used for each part\n"
    "   - Parse how Euler angle rotations and translation vectors are applied\n"
    "   - Ensure understanding of local-to-global coordinate system transformations\n\n"
    "3. **Sketch Construction Strategy**:\n"
    "   - Analyze how to create each 2D sketch (loops, lines, points)\n"
    "   - Determine scaling factors for each sketch\n"
    "   - Plan how to transform sketches into 3D space\n\n"
    "4. **Extrusion Operation Planning**:\n"
    "   - Identify extrusion parameters for each part (direction, distance)\n"
    "   - Understand how to add extrusions to existing solids (new or merge)\n"
    "   - Verify dimensions after extrusion match the description\n\n"
    "5. **Code Implementation Strategy**:\n"
    "   - Plan the sequence of CadQuery operations\n"
    "   - Determine necessary CadQuery functions and methods\n"
    "   - Consider how to organize code for clarity and readability\n\n"
    "6. **When scaling in CadQuery:**:\n"
    "   - Directly scale the size, define a scaling factor variable, and apply the "
    "scaling factor directly to all coordinates and dimensions\n"
    "   - Don't try to use a non-existent `.scale()` method on Workplane objects\n\n"
    "After your thinking process, provide clean, working CadQuery Python code to create "
    "the 3D model.\n"
    "Think step by step, but only keep a minimum draft for each thinking step, with 50 "
    "words at most.\n"
    "description:\n"
)


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, dtype="auto", device_map="auto"
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype="auto", device_map="auto"
        )
    return tokenizer, model


TOKENIZER, MODEL = load_model()


def build_prompt(description: str) -> str:
    return PROMPT_PREFIX + description.strip()


def generate_raw_code(prompt: str, max_new_tokens: int = 2048) -> str:
    text = TOKENIZER.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = TOKENIZER([text], return_tensors="pt").to(MODEL.device)
    outputs = MODEL.generate(**inputs, max_new_tokens=max_new_tokens)
    return TOKENIZER.decode(
        outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
    )


def extract_code(response: str) -> str:
    match = re.search(r"\\boxed\{```python\n(.*?)```\}", response, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"```python\n(.*?)```", response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return response.strip()


def execute_code_to_stl(code: str) -> str:
    exec_globals = {"__builtins__": __builtins__, "cq": cq}
    exec_locals = {}
    exec(code, exec_globals, exec_locals)

    cad_obj = exec_locals.get("r") or exec_globals.get("r")
    if cad_obj is None:
        cad_obj = _find_cad_object(exec_globals, exec_locals)
    if cad_obj is None:
        raise ValueError("No CAD object found in generated code. Try a different prompt.")

    output_path = os.path.join(OUTPUT_DIR, f"result_{uuid.uuid4().hex}.stl")
    cq.exporters.export(cad_obj, output_path)
    return output_path


def generate_model(prompt: str) -> str:
    if not prompt or not prompt.strip():
        raise gr.Error("Prompt cannot be empty.")

    try:
        full_prompt = build_prompt(prompt)
        raw_output = generate_raw_code(full_prompt)
        LOGGER.info("Model response (with CoT):\n%s", raw_output)
        code = extract_code(raw_output)
        LOGGER.info("Generated code:\n%s", code)
        if not code:
            LOGGER.warning("Generation failed: model returned empty output.")
            gr.Warning("Model returned empty output. Please retry.")
            return None
        try:
            return execute_code_to_stl(code)
        except ValueError as exc:
            if "No CAD object found" in str(exc):
                LOGGER.warning("Generation failed: %s", exc)
                gr.Warning("Model did not produce a CAD object. Please retry.")
                return None
            raise
    except Exception as exc:
        LOGGER.exception("Generation failed: %s", exc)
        raise gr.Error(f"Generation failed: {exc}") from exc


def _find_cad_object(exec_globals: dict, exec_locals: dict):
    shape_type = getattr(cq, "Shape", None)

    def is_cad_obj(value):
        if isinstance(value, cq.Workplane):
            return True
        if shape_type is not None and isinstance(value, shape_type):
            return True
        return value.__class__.__module__.startswith("cadquery")

    preferred_names = ["result", "model", "shape", "r", "obj"]
    for name in preferred_names:
        if name in exec_locals and is_cad_obj(exec_locals[name]):
            return exec_locals[name]
        if name in exec_globals and is_cad_obj(exec_globals[name]):
            return exec_globals[name]

    values = list(exec_locals.values()) + list(exec_globals.values())
    for value in reversed(values):
        if is_cad_obj(value):
            return value
    return None


def execute_manual_code(code: str) -> str:
    if not code or not code.strip():
        raise gr.Error("CADQuery code cannot be empty.")
    try:
        LOGGER.info("Manual code:\n%s", code)
        return execute_code_to_stl(code.strip())
    except Exception as exc:
        LOGGER.exception("Manual execution failed: %s", exc)
        raise gr.Error(f"Manual execution failed: {exc}") from exc


with gr.Blocks(title="Text2CAD Simple Web") as demo:
    gr.Markdown("### Text2CAD (Simple)\nLeft: prompt input, Right: generated 3D model.")
    with gr.Row():
        prompt_input = gr.Textbox(
            label="Prompt",
            lines=8,
            placeholder="Create a cylinder with radius 10mm and height 20mm, with a central hole of radius 5mm.",
        )
        model_output = gr.Model3D(label="Generated CAD Model")

    generate_button = gr.Button("Generate")
    generate_button.click(generate_model, inputs=prompt_input, outputs=model_output)
    prompt_input.submit(generate_model, inputs=prompt_input, outputs=model_output)

    gr.Markdown("### Manual CADQuery Code\nPaste CadQuery code (without `import cadquery as cq`).")
    with gr.Row():
        manual_code_input = gr.Textbox(
            label="CADQuery Code",
            lines=12,
            placeholder="result = cq.Workplane('XY').box(10, 20, 5)",
        )
    run_manual_button = gr.Button("Run Manual Code")
    run_manual_button.click(
        execute_manual_code, inputs=manual_code_input, outputs=model_output
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861, share=False, show_api=False)
