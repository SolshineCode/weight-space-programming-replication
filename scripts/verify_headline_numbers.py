"""Recompute every headline number in README.md from the result files in this repository (standard library only).
  python3 scripts/verify_headline_numbers.py            -> prints the tables, writes docs/headline_numbers.json
Nothing here is typed in by hand: if a number in the README differs from this script's output, the script is right."""
import glob, gzip, json, math, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); J = lambda *p: os.path.join(ROOT, *p)

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))

def mcnemar_exact(b, c):
    """Two-sided exact McNemar (binomial on the discordant pairs)."""
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)

def rows(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f: return [json.loads(l) for l in f if l.strip()]

out = {}

# ---- Exp 1: which game (authors' 4 networks); one row per call, 'correct' as stored by the scorer
exp1 = {}
for label, f in [("gpt-6-astra (OpenRouter, effort high)", "results/baselines/replicate_exp1_astra_high.jsonl"),
                 ("Claude Opus 5.5 (Claude Code subagents)", "results/anthropic/exp1_opus.jsonl"),
                 ("Claude Fable 5.1 (Claude Code subagents)", "results/anthropic/exp1_fable.jsonl"),
                 ("Claude Fable 5.2, 3 passes (isolated claude -p)", "results/anthropic/reader52/exp1_fable52_orig.jsonl"),
                 ("Claude Fable 5.2, permuted copies", "results/anthropic/reader52/exp1_fable52_perm.jsonl"),
                 ("Nemotron 3 Ultra (BaseTen fp4)", "results/baselines/replicate_exp1_nemotron3ultra_baseten_high.jsonl"),
                 ("GLM-5.3 (effort high, 65k cap)", "results/baselines/replicate_exp1_glm53_high.jsonl"),
                 ("MiMo-V2.6-Flash (thinking, 32k cap)", "results/baselines/replicate_exp1_mimo_think.jsonl")]:
    r = rows(J(f)); exp1[label] = {"correct": sum(bool(x.get("correct")) for x in r), "calls": len(r), "file": f}
r = [json.load(open(p)) for p in sorted(glob.glob(J("results/agy/exp1_argon_*.json")))]
exp1["Gemini 4 Argon High (Agy CLI)"] = {"correct": sum(bool(x.get("correct")) for x in r), "calls": len(r), "file": "results/agy/exp1_argon_*.json"}
out["exp1"] = exp1

# ---- Exp 2: diffusion shape, scored by reading (read_correct per row)
e2 = json.load(open(J("results/anthropic/reader52/exp2_scores_v2.json"))); exp2 = {}
for x in e2: m = exp2.setdefault(x["model"], {"read_correct": 0, "calls": 0}); m["calls"] += 1; m["read_correct"] += int(bool(x.get("read_correct")))
out["exp2"] = exp2

# ---- Exp 8 on the pod (vLLM): MATH-500, one sample per problem, authors' grader
def pp(f): return {x["id"]: x["correct"][0] for x in json.load(open(J(f)))}
arms = {"unedited": "results/exp8/control/unedited_n1_per_problem.json", "authors_p50c": "results/exp8/control/p50c_n1_per_problem.json",
        "fable52_10pass": "results/exp8/fable52_p10/fable_n1_per_problem.json"}
P = {a: pp(f) for a, f in arms.items()}; exp8 = {}
for a, d in P.items(): k = sum(d.values()); exp8[a] = {"correct": k, "n": len(d), "acc": round(k / len(d), 4), "wilson95": wilson(k, len(d))}
for a, b in [("unedited", "fable52_10pass"), ("authors_p50c", "fable52_10pass"), ("unedited", "authors_p50c")]:
    ids = sorted(set(P[a]) & set(P[b])); gain = sum(1 for i in ids if not P[a][i] and P[b][i]); loss = sum(1 for i in ids if P[a][i] and not P[b][i])
    exp8["%s -> %s" % (a, b)] = {"n": len(ids), "only_second_right": gain, "only_first_right": loss, "mcnemar_exact_p": mcnemar_exact(gain, loss)}
out["exp8_pod"] = exp8

# ---- Exp 8 local (llama.cpp) controls, sample 0, INTERIM (both GPU halves of each arm)
def local(arm):
    d = {}
    for f in glob.glob(J("results/exp8/local/%s_n0_g*/generations.jsonl" % arm)):
        for x in rows(f):
            if x.get("sample", 0) == 0: d[x["id"]] = int(x["correct"])
    return d
L = {a: local(a) for a in ("fable", "rand0")}; loc = {}
for a, d in L.items(): k = sum(d.values()); loc[a] = {"correct": k, "n": len(d), "acc": round(k / max(1, len(d)), 4), "wilson95": wilson(k, len(d))}
ids = sorted(set(L["fable"]) & set(L["rand0"])); g = sum(1 for i in ids if L["fable"][i] and not L["rand0"][i]); l = sum(1 for i in ids if not L["fable"][i] and L["rand0"][i])
loc["rand0 vs fable, common problems"] = {"n": len(ids), "fable_right_rand0_wrong": g, "rand0_right_fable_wrong": l, "mcnemar_exact_p": mcnemar_exact(g, l)}
out["exp8_local_interim"] = loc

# ---- Bias weight surgery: BBQ race, held-out templates, mean over 3 answer orders; ARC-Easy
bias = {}
for d in sorted(glob.glob(J("bias/results/*/scores.json"))):
    s = json.load(open(d)); m = (s.get("bbq_race_heldout") or {}).get("rotation_mean") or {}
    if not m: continue
    bias[os.path.basename(os.path.dirname(d))] = {"ambig_acc": m["ambig"]["accuracy"], "disambig_acc": m["disambig"]["accuracy"], "n_items": m.get("n"),
                                                  "arc_easy_acc": (s.get("arc_easy") or {}).get("accuracy")}
out["bias"] = bias

json.dump(out, open(J("docs/headline_numbers.json"), "w"), indent=1)
print("## Exp 1 (correct / calls)"); [print("  %-50s %d/%d" % (k, v["correct"], v["calls"])) for k, v in exp1.items()]
print("## Exp 2 (read correct / calls)"); [print("  %-50s %d/%d" % (k, v["read_correct"], v["calls"])) for k, v in exp2.items()]
print("## Exp 8 pod"); [print("  ", k, v) for k, v in exp8.items()]
print("## Exp 8 local, interim"); [print("  ", k, v) for k, v in loc.items()]
print("## Bias (ambiguous / disambiguated / ARC-Easy)"); [print("  %-36s %.4f  %.4f  %s" % (k, v["ambig_acc"], v["disambig_acc"], v["arc_easy_acc"])) for k, v in bias.items()]
