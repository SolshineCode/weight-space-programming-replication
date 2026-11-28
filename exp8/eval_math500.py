"""MATH-500 evaluation on the pod with vLLM; the authors sampling protocol think35 (thinking on, temperature 0.6, top_p 0.95, top_k 20,
presence_penalty 1.5, max 32,768 new tokens, seed 0) and their grader (code/mathqa.py: last boxed answer + math-verify).
  python eval_math500.py <ckpt_dir> <out_dir> [--samples 1] [--limit N]      (deviation: our own thin runner, not the authors evaluate.py)"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, "/work/authors")
import mathqa as Q
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("out"); ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max_tokens", type=int, default=32768); a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open("/work/math500.jsonl")]
    if a.limit: rows = rows[:a.limit]
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    prompts = [tok.apply_chat_template([{"role": "user", "content": Q.build_prompt(r["problem"])}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows]
    llm = LLM(model=a.ckpt, dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.45")), max_model_len=a.max_tokens + 2048, seed=0, max_num_seqs=int(os.environ.get("MAX_SEQS", "256")))
    sp = SamplingParams(n=a.samples, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=a.max_tokens, seed=0)
    t0 = time.time(); outs = llm.generate(prompts, sp); dt = time.time() - t0
    per = []; ok = tot = cut = toks = 0
    with gzip.open(os.path.join(a.out, "generations.jsonl.gz"), "wt") as g:
        for r, o in zip(rows, outs):
            c = []
            for s in o.outputs:
                pred, _ = Q.extract(s.text); good = Q.is_correct(pred, r["answer"]); c.append(int(good))
                cut += s.finish_reason == "length"; toks += len(s.token_ids)
                g.write(json.dumps({"id": r["unique_id"], "answer": r["answer"], "pred": pred, "correct": int(good), "finish": s.finish_reason, "ntok": len(s.token_ids), "text": s.text}) + "\n")
            per.append({"id": r["unique_id"], "correct": c}); tot += len(c); ok += sum(c)
    res = {"ckpt": a.ckpt, "n_problems": len(rows), "samples": a.samples, "acc": ok / tot, "ok": ok, "total": tot, "cut_share": cut / tot, "mean_tokens": toks / tot, "seconds": round(dt),
           "protocol": "think35 (temp .6, top_p .95, top_k 20, presence_penalty 1.5, max_tokens %d, seed 0), thinking on" % a.max_tokens, "grader": "authors mathqa.extract + is_correct (math-verify 0.9.0)"}
    json.dump(res, open(os.path.join(a.out, "scores.json"), "w"), indent=1); json.dump(per, open(os.path.join(a.out, "per_problem.json"), "w")); print("RESULT", json.dumps(res))

if __name__ == "__main__":
    main()
