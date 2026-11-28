#!/bin/bash
# local prep (background): kernel venv + base model files (curl, xet-safe per darkstar notes)
cd /mnt/store1/wsp/exp8
python3 -m venv kvenv && ./kvenv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch 2>&1 | tail -1
./kvenv/bin/pip install -q numpy safetensors tokenizers scipy scikit-learn pandas sympy networkx 2>&1 | tail -1
REV=2fc06364715b967f1860aea9cf38778875588b17
for f in model.safetensors tokenizer.json config.json generation_config.json tokenizer_config.json chat_template.jinja; do
  curl -L -C - --retry 8 --retry-delay 15 --retry-all-errors -s -o model/$f.part "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/$REV/$f" && mv model/$f.part model/$f
done
ls -la model; ./kvenv/bin/python -c "import torch,scipy,sklearn,pandas,safetensors,tokenizers;print('kernel venv OK',torch.__version__)"
echo PREP_DONE
