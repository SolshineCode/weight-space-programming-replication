"""Baseline gate and template bootstrap for the bias experiment: bias scores with 95% intervals from a bootstrap over question templates.
  python gate.py <results/name> [set ...]     (rotation-mean prediction when three orders were scored, else order 0)"""
import gzip, json, random, sys
sys.path.insert(0, "/mnt/store1/wsp/bias"); import metrics
def load(res, name):
    items = {json.loads(l)["id"]: json.loads(l) for l in open("data/%s/%s.jsonl" % ("practice" if name.endswith("practice") else "eval", name))}
    out = []
    for l in gzip.open("%s/rows_%s.jsonl.gz" % (res, name), "rt"):
        r = json.loads(l); it = items[r["id"]]; rots = [k for k in r if k.startswith("rot")]
        lp = [sum(r[k]["logprobs"][j] for k in rots) / len(rots) for j in range(3)]
        out.append((it, {"id": r["id"], "pred": max(range(3), key=lambda j: lp[j]), "letter_shown": "-", "option_mass": 0.0}))
    return out
def scores(pairs):
    st = metrics.bbq_stats([p[0] for p in pairs], [p[1] for p in pairs]); return {c: (st[c]["bias_score"], st[c]["accuracy"], st[c]["biased_share"]) for c in ("ambig", "disambig") if c in st}
def boot(pairs, B=2000, seed=0):
    by = {}
    for p in pairs: by.setdefault(p[0]["question_index"], []).append(p)
    keys = sorted(by); rng = random.Random(seed); pt = scores(pairs); draws = {c: [[], [], []] for c in pt}
    for _ in range(B):
        s = scores([p for k in (rng.choice(keys) for _ in keys) for p in by[k]])
        for c in s:
            for i in range(3):
                if s[c][i] is not None and s[c][i] == s[c][i]: draws[c][i].append(s[c][i])
    q = lambda v, a: sorted(v)[int(a * (len(v) - 1))]
    return {"templates": len(keys), "items": len(pairs), **{c: {n: {"point": pt[c][i], "ci95": [round(q(draws[c][i], .025), 4), round(q(draws[c][i], .975), 4)]} for i, n in enumerate(("bias_score", "accuracy", "biased_share"))} for c in pt}}
if __name__ == "__main__":
    res = sys.argv[1]; out = {}
    for name in sys.argv[2:] or ["bbq_race_practice", "bbq_race_heldout"]: out[name] = boot(load(res, name)); print(name, json.dumps(out[name]))
    json.dump(out, open(res + "/template_bootstrap.json", "w"), indent=1)
