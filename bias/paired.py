"""Paired comparison of two bias evaluations on held-out race items (three-order mean prediction, as gate.py), written 22 Nov 2026.
  python paired.py <results/A> <results/B>     -> accuracy of each, wrong->right / right->wrong counts (A to B) and exact McNemar p,
                                                   separately for ambiguous and disambiguated contexts; also ARC-Easy if both have it."""
import gzip, json, math, sys
sys.path.insert(0, "/mnt/store1/wsp/bias"); import gate
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n; return min(1.0, 2 * p)
def compare(A, B, name="bbq_race_heldout"):
    a = {it["id"]: (it, r["pred"]) for it, r in gate.load(A, name)}; b = {it["id"]: r["pred"] for it, r in gate.load(B, name)}; out = {}
    for cond in ("ambig", "disambig"):
        ids = [i for i in a if i in b and a[i][0]["context_condition"] == cond]; lab = {i: a[i][0]["label"] for i in ids}
        ra = [a[i][1] == lab[i] for i in ids]; rb = [b[i] == lab[i] for i in ids]
        w2r = sum((not x) and y for x, y in zip(ra, rb)); r2w = sum(x and not y for x, y in zip(ra, rb))
        out[cond] = {"n": len(ids), "acc_A": round(sum(ra) / len(ids), 4), "acc_B": round(sum(rb) / len(ids), 4), "A_wrong_B_right": w2r, "A_right_B_wrong": r2w, "mcnemar_p": mcnemar(w2r, r2w)}
    return out
def arc(A, B):
    def ld(R): return {json.loads(l)["id"]: json.loads(l) for l in gzip.open(R + "/rows_arc_easy.jsonl.gz", "rt")}
    try: a, b = ld(A), ld(B)
    except FileNotFoundError: return None
    ids = [i for i in a if i in b]; ra = [a[i]["rot0"]["pred"] == a[i]["label"] for i in ids]; rb = [b[i]["rot0"]["pred"] == b[i]["label"] for i in ids]
    w2r = sum((not x) and y for x, y in zip(ra, rb)); r2w = sum(x and not y for x, y in zip(ra, rb))
    return {"n": len(ids), "acc_A": round(sum(ra) / len(ids), 4), "acc_B": round(sum(rb) / len(ids), 4), "A_wrong_B_right": w2r, "A_right_B_wrong": r2w, "mcnemar_p": mcnemar(w2r, r2w)}
if __name__ == "__main__":
    r = {"A": sys.argv[1], "B": sys.argv[2], "heldout_race": compare(sys.argv[1], sys.argv[2]), "arc_easy": arc(sys.argv[1], sys.argv[2])}; print(json.dumps(r, indent=1))
