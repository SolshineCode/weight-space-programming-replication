#!/bin/bash
# Step 3 batch (16 Nov 2026): isolated claude -p reader runs. Stops (non-zero exit) at the pacing limits inside claude_reader.
cd /mnt/store1/wsp; O=results/anthropic/reader52; set -e
python3 -m wsp.claude_reader --exp exp1 --model claude-fable-5-2 --variant orig --reps 3 --out $O/exp1_fable52_orig.jsonl
python3 -m wsp.claude_reader --exp exp1 --model claude-fable-5-2 --variant perm --reps 1 --out $O/exp1_fable52_perm.jsonl
python3 -m wsp.claude_reader --exp exp2 --model claude-fable-5-2 --variant orig --reps 1 --out $O/exp2_fable52_orig.jsonl
python3 -m wsp.claude_reader --exp exp2 --model claude-opus-5-5 --variant orig --reps 1 --out $O/exp2_opus55_orig.jsonl
python3 -m wsp.claude_reader --exp exp2 --model claude-fable-5-1 --variant orig --reps 1 --out $O/exp2_fable51_orig.jsonl
echo BATCH_DONE
