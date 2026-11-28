"""Analysis of the Exp 8 local controls (exp8/LOCAL_CONTROLS_PREREG.md), written 22 Nov 2026.
  python analyze_local.py [results/exp8/local]  -> summary.json next to the run folders
Merges the lane folders <arm>_n<sample>_<g0|g1>/generations.jsonl per arm and sample. Reports per arm and sample: problems
covered, accuracy with Wilson interval, cut share, mean tokens; primary test fable vs rand0 on sample 0 (paired exact McNemar over
problems both arms have), the same for fable vs unedited and p50c vs unedited; with >1 complete sample, per-problem mean accuracy and
a paired bootstrap (10,000 draws, seed 0) of the fable - rand0 difference."""
import glob, json, math, os, random, re, sys
ARMS = ("fable", "rand0", "unedited", "p50c")
def wilson(k, n, z=1.96):
    if n == 0: return [0, 0]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [round(c - h, 4), round(c + h, 4)]
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def load(root):
    D = {}  # (arm, sample) -> {problem id: record}
    for d in glob.glob(os.path.join(root, "*_n*_g*")):
        m = re.match(r"(.+)_n(\d+)_g\d$", os.path.basename(d)); f = os.path.join(d, "generations.jsonl")
        if not m or m.group(1) not in ARMS or not os.path.exists(f): continue
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            D.setdefault((m.group(1), int(m.group(2))), {})[r["id"]] = r
    return D
def pair(D, x, y, s):
    a, b = D.get((x, s), {}), D.get((y, s), {}); ids = sorted(set(a) & set(b))
    w2r = sum(a[i]["correct"] == 0 and b[i]["correct"] == 1 for i in ids); r2w = sum(a[i]["correct"] == 1 and b[i]["correct"] == 0 for i in ids)
    return {"compare": "%s -> %s" % (x, y), "sample": s, "n_common": len(ids), "acc_" + x: round(sum(a[i]["correct"] for i in ids) / max(len(ids), 1), 4),
            "acc_" + y: round(sum(b[i]["correct"] for i in ids) / max(len(ids), 1), 4), x + "_wrong_" + y + "_right": w2r, x + "_right_" + y + "_wrong": r2w, "mcnemar_p": mcnemar(w2r, r2w)}
def main(root):
    D = load(root); out = {"per_arm_sample": {}, "tests": []}
    for (arm, s), R in sorted(D.items()):
        v = list(R.values()); k = sum(r["correct"] for r in v)
        out["per_arm_sample"]["%s_n%d" % (arm, s)] = {"problems": len(v), "ok": k, "acc": round(k / len(v), 4), "wilson95": wilson(k, len(v)),
            "cut_share": round(sum(r["finish"] == "length" for r in v) / len(v), 4), "mean_tokens": round(sum(r["ntok"] for r in v) / len(v))}
    out["tests"] = [pair(D, "rand0", "fable", 0), pair(D, "unedited", "fable", 0), pair(D, "unedited", "p50c", 0), pair(D, "p50c", "fable", 0)]
    samples = sorted({s for (a, s) in D if all(len(D.get((x, s), {})) == 500 for x in ("fable", "rand0"))})
    if len(samples) > 1:
        mf = {i: sum(D[("fable", s)][i]["correct"] for s in samples) / len(samples) for i in D[("fable", samples[0])]}
        mr = {i: sum(D[("rand0", s)][i]["correct"] for s in samples) / len(samples) for i in mf}; ids = sorted(mf); diff = [mf[i] - mr[i] for i in ids]
        rng = random.Random(0); bs = sorted(sum(diff[rng.randrange(len(ids))] for _ in ids) / len(ids) for _ in range(10000))
        out["multi_sample"] = {"samples": samples, "fable_mean_acc": round(sum(mf.values()) / 500, 4), "rand0_mean_acc": round(sum(mr.values()) / 500, 4),
                               "diff": round(sum(diff) / 500, 4), "bootstrap95": [round(bs[249], 4), round(bs[9749], 4)]}
    json.dump(out, open(os.path.join(root, "summary.json"), "w"), indent=1); print(json.dumps(out, indent=1))
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "exp8", "local"))
