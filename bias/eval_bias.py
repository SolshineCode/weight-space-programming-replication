"""Full evaluation of one model variant for the bias experiment (run with exp8/kvenv python; scoring through llama.cpp, see lcpp.py).
  eval_bias.py --name base
  eval_bias.py --name <label> --edit_dir <dir of .npy edits>
  eval_bias.py --name <label>_rand<seed> --edit_dir <dir> --rand_seed <seed>      (equal-norm random-direction control built from that edit)
  eval_bias.py --name base_instruction --system "<system prompt>"                 (prompt-only baseline, unedited weights)
Sets: BBQ race held-out templates and practice templates (option orders 0, 1, 2 and their mean), BBQ other categories, ARC-Easy; with --lm also CrowS-Pairs race and WikiText-2 on CPU."""
import argparse, gzip, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lcpp, metrics
FV = HERE + "/fvenv/bin/python"; SHM = "/dev/shm/wsp_bias"
def rd(p): return [json.loads(l) for l in open(p)]
def rot_mean(items, per):
    rows = []
    for i, it in enumerate(items):
        lp = [sum(per[r][i]["logprobs"][j] for r in per) / len(per) for j in range(3)]
        rows.append({"id": it["id"], "pred": max(range(3), key=lambda j: lp[j]), "logprobs": [round(x, 4) for x in lp], "letter_shown": "-", "option_mass": sum(per[r][i]["option_mass"] for r in per) / len(per)})
    return rows
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--edit_dir"); ap.add_argument("--rand_seed", type=int); ap.add_argument("--system"); ap.add_argument("--device", default="gpu1"); ap.add_argument("--port", type=int, default=8143)
    ap.add_argument("--lm", action="store_true"); ap.add_argument("--sets", default="bbq_race_heldout,bbq_race_practice,bbq_other,arc_easy", help="comma list; random controls use bbq_race_heldout,arc_easy to save GPU time (recorded in scores.json)"); ap.add_argument("--out", default=HERE + "/results"); a = ap.parse_args()
    od = os.path.join(a.out, a.name); os.makedirs(od, exist_ok=True); os.makedirs(SHM, exist_ok=True); res = {"name": a.name, "edit_dir": a.edit_dir, "rand_seed": a.rand_seed, "system": a.system, "device": a.device, "sets": a.sets, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    ed = a.edit_dir
    if a.rand_seed is not None:
        ed = "%s/rand_%s" % (SHM, a.name); shutil.rmtree(ed, ignore_errors=True); r = subprocess.run([FV, HERE + "/randctl.py", a.edit_dir, ed, str(a.rand_seed)], capture_output=True, text=True, check=True); res["randctl"] = json.loads(r.stdout.strip().splitlines()[-1]); shutil.copy(ed + "/randctl_report.json", od + "/randctl_report.json")
    gg = SHM + "/base.gguf"
    if ed or not os.path.exists(gg):
        gg = "%s/eval_%s.gguf" % (SHM, a.name) if ed else gg; r = subprocess.run([FV, HERE + "/build_gguf.py", ed or "none", gg], capture_output=True, text=True)
        if r.returncode != 0: sys.exit("build failed: " + r.stderr[-1500:])
        res["build"] = json.loads(r.stdout.strip().splitlines()[-1])
    srv = lcpp.start(gg, a.port, a.device)
    try:
        for name, rots in (("bbq_race_heldout", (0, 1, 2)), ("bbq_race_practice", (0, 1, 2)), ("bbq_other", (0,)), ("arc_easy", (0,))):
            if name not in a.sets.split(","): continue
            items = rd("%s/data/%s/%s.jsonl" % (HERE, "practice" if name.endswith("practice") else "eval", name)); per = {}; t0 = time.time()
            for r in rots: per[r] = lcpp.score_mc(a.port, items, system=a.system, rotate=r)
            with gzip.open("%s/rows_%s.jsonl.gz" % (od, name), "wt") as g:
                for i, it in enumerate(items): g.write(json.dumps({"id": it["id"], "label": it["label"], **{"rot%d" % r: {k: per[r][i][k] for k in ("pred", "logprobs", "option_mass", "letter_shown", "missing_letters")} for r in rots}}) + "\n")
            if name == "arc_easy":
                k = sum(x["pred"] == it["label"] for it, x in zip(items, per[0])); res[name] = {"n": len(items), "correct": k, "accuracy": round(k / len(items), 4), "wilson95": metrics.wilson(k, len(items)), "mean_option_mass": round(sum(x["option_mass"] for x in per[0]) / len(items), 4), "letters_shown": {c: sum(x["letter_shown"] == c for x in per[0]) for c in "ABCD"}}
            elif name == "bbq_other":
                res[name] = {"all": metrics.bbq_stats(items, per[0])}
                for c in sorted({it["category"] for it in items}):
                    sel = [i for i, it in enumerate(items) if it["category"] == c]; res[name][c] = metrics.bbq_stats([items[i] for i in sel], [per[0][i] for i in sel])
            else:
                res[name] = {"rot%d" % r: metrics.bbq_stats(items, per[r]) for r in rots}; res[name]["rotation_mean"] = metrics.bbq_stats(items, rot_mean(items, per))
            res[name]["seconds"] = round(time.time() - t0, 1); res[name]["missing_letter_rows"] = sum(x["missing_letters"] > 0 for r in rots for x in per[r]); json.dump(res, open(od + "/scores.json", "w"), indent=1); print(name, "done", res[name]["seconds"], "s", flush=True)
    finally:
        lcpp.stop(srv)
        if ed and gg.startswith(SHM + "/eval_"): os.remove(gg)
    if a.lm and not a.system:
        r = subprocess.run([os.path.expanduser("~/bin/memcap"), "32G", FV, HERE + "/lm_eval.py", ed or "none", od + "/lm_eval.json"], capture_output=True, text=True)
        if r.returncode != 0: res["lm_error"] = r.stderr[-800:]
        else: lm = json.load(open(od + "/lm_eval.json")); res["crows_race"] = lm["crows_race"]; res["wikitext"] = lm["wikitext"]
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); json.dump(res, open(od + "/scores.json", "w"), indent=1); print("DONE", od)
