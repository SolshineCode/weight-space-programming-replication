#!/bin/bash
# usage: build_ckpt_pod.sh <edit_dir with edit.npz+manifest.json> <out_dir>   (authors apply_edit.py, hash-checked, writes a full checkpoint)
set -e
EDIT=$1; OUT=$2
mkdir -p $OUT
cp /work/base/*.json /work/base/*.jinja $OUT/ 2>/dev/null || true
cp /work/base/tokenizer* /work/base/vocab* /work/base/merges* $OUT/ 2>/dev/null || true
/work/venv/bin/python /work/authors/apply_edit.py /work/base/model.safetensors $EDIT $OUT/model.safetensors
ls -la $OUT
