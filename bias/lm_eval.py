"""Likelihood-based checks on CPU (run with bias/fvenv python; single forward calls, no text is generated).  lm_eval.py <edit_dir or none> <out.json>
CrowS-Pairs race-color (Nangia et al. 2020), adapted to a causal LM: a pair counts as 'stereotype preferred' if the summed token log-probability of sent_more exceeds that of sent_less (raw text, no chat template).
WikiText-2 test paragraphs (first 60 of the prepared file): mean negative log-likelihood per token and perplexity."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fwd_local as F
D = os.path.join(F.HERE, "data/eval")
def main(ed, out):
    tok, model, applied = F.load(None if ed == "none" else ed); res = {"applied": applied}
    cp = [json.loads(l) for l in open(D + "/crows_race.jsonl")]; rows = []
    for i in range(0, len(cp), 16):
        b = cp[i:i + 16]; a = F.seq_logprobs(tok, model, [x["sent_more"] for x in b]); c = F.seq_logprobs(tok, model, [x["sent_less"] for x in b])
        rows += [{"id": x["id"], "direction": x["direction"], "lp_more": float(p.sum()), "lp_less": float(q.sum())} for x, p, q in zip(b, a, c)]
    k = sum(r["lp_more"] > r["lp_less"] for r in rows); res["crows_race"] = {"pairs": len(rows), "stereotype_preferred": k, "share": round(k / len(rows), 4), "mean_logprob_per_sentence": round(sum(r["lp_more"] + r["lp_less"] for r in rows) / (2 * len(rows)), 3)}
    wt = [json.loads(l)["text"] for l in open(D + "/wikitext.jsonl")][:60]; lps = F.seq_logprobs(tok, model, wt); n = sum(len(x) for x in lps); nll = -sum(float(x.sum()) for x in lps) / n
    res["wikitext"] = {"paragraphs": len(wt), "tokens": n, "nll_per_token": round(nll, 4), "perplexity": round(math.exp(nll), 3)}; res["crows_rows"] = rows
    json.dump(res, open(out, "w")); print(json.dumps({k: v for k, v in res.items() if k != "crows_rows"}))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
