import os, sys

os.environ["CUDA_VISIBLE_DEVICES"] = "5,6,7"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "gudo7208/CAD-Coder"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

prompt = ("""
This circular flange is a metal component
featuring a flat base plate with a
diameter of 120 mm and thickness of 15 mm.
The design includes a central bore
measuring 50 mm in diameter surrounded by
a raised concentric ring with an outer
diameter of 70 mm and height of 8 mm that
shares the same inner diameter as the
central bore. Six equidistant mounting
holes measuring 12 mm in diameter are
arranged in a circular pattern with a
diameter of 90 mm around the periphery
          """)

text = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False,
    add_generation_prompt=True
)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=2048)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
