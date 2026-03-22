import logging
import os
import re
import uuid

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def extract_python_code(raw_text: str) -> str:
    pattern = r"```(?:python)?\s*(.*?)```"
    matches = re.findall(pattern, raw_text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return matches[0].strip()
    # Strip stray fence markers even if the model didn't format them cleanly.
    text = re.sub(r"```(?:python)?", "", raw_text, flags=re.IGNORECASE)
    text = text.replace("```", "")
    return text.strip()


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
        if name in exec_locals:
            if is_cad_obj(exec_locals[name]):
                return exec_locals[name]
        if name in exec_globals:
            if is_cad_obj(exec_globals[name]):
                return exec_globals[name]

    values = list(exec_locals.values()) + list(exec_globals.values())
    for value in reversed(values):
        if is_cad_obj(value):
            return value
    return None


def execute_code_to_stl(code: str) -> str:
    exec_globals = {"__builtins__": __builtins__, "cq": cq}
    exec_locals = {}
    exec(code, exec_globals, exec_locals)

    cad_obj = _find_cad_object(exec_globals, exec_locals)
    if cad_obj is None:
        raise ValueError(
            "No CAD object found in generated code. Try a different prompt."
        )

    output_path = os.path.join(OUTPUT_DIR, f"result_{uuid.uuid4().hex}.stl")
    cq.exporters.export(cad_obj, output_path)
    return output_path


def generate_model(prompt: str) -> str:
    if not prompt or not prompt.strip():
        raise gr.Error("Prompt cannot be empty.")

    try:
        raw_output = generate_raw_code(prompt.strip())
        code = extract_python_code(raw_output)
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


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861, share=False, show_api=False)
