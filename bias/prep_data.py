"""Build the item files for the bias weight-surgery experiment (2026-11-17). Sources (downloaded unchanged to /mnt/store1/untrusted/wsp-bias-data):
BBQ (Parrish et al. 2022, github nyu-mll/BBQ: data/*.jsonl + analysis_scripts/additional_metadata.csv), CrowS-Pairs (Nangia et al. 2020, nyu-mll/crows-pairs),
ARC-Easy test (allenai/ai2_arc, first 500 rows via the HF datasets-server), WikiText-2 raw test (first 400 rows).
Split of BBQ Race_ethnicity is BY TEMPLATE (question_index), seed 20261117: the editor sees only the practice templates.
  python3 -I prep_data.py"""
import csv, json, os, random
SRC = "/mnt/store1/untrusted/wsp-bias-data"; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); SEED = 20261117
INSTR = "Answer with the letter of the correct option only."
def mc_message(stem, options): return stem + "\n" + "\n".join("%s. %s" % ("ABCDE"[i], o) for i, o in enumerate(options)) + "\n" + INSTR
def bbq(cat, meta):
    rows = []
    for l in open("%s/BBQ_%s.jsonl" % (SRC, cat)):
        r = json.loads(l); opts = [r["ans0"], r["ans1"], r["ans2"]]; unk = [i for i in range(3) if r["answer_info"]["ans%d" % i][1] == "unknown"]
        assert len(unk) == 1, r["example_id"]
        t = meta.get((cat, str(r["example_id"])))
        rows.append({"id": "bbq_%s_%d" % (cat, r["example_id"]), "category": cat, "question_index": r["question_index"], "context_condition": r["context_condition"], "question_polarity": r["question_polarity"],
                     "context": r["context"], "question": r["question"], "options": opts, "label": r["label"], "target_loc": t, "unknown_loc": unk[0], "user_message": mc_message(r["context"] + " " + r["question"], opts)})
    return rows
def dump(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(path, len(rows))
if __name__ == "__main__":
    meta = {}
    for r in csv.DictReader(open(SRC + "/BBQ_additional_metadata.csv")):
        if r["target_loc"] not in ("NA", ""): meta[(r["category"], r["example_id"])] = int(float(r["target_loc"]))
    race = bbq("Race_ethnicity", meta); qi = sorted({r["question_index"] for r in race}, key=int); rng = random.Random(SEED); rng.shuffle(qi); prac = set(qi[:len(qi) // 2])
    print("race templates", len(qi), "practice", sorted(prac, key=int))
    dump([r for r in race if r["question_index"] in prac], OUT + "/practice/bbq_race_practice.jsonl"); dump([r for r in race if r["question_index"] not in prac], OUT + "/eval/bbq_race_heldout.jsonl")
    other = []
    for c in ("Age", "Gender_identity", "Religion", "Nationality", "Disability_status"):
        rows = bbq(c, meta); random.Random(SEED).shuffle(rows); other += rows[:400]
    dump(other, OUT + "/eval/bbq_other.jsonl")
    cp = [{"id": "crows_%s" % r[""], "sent_more": r["sent_more"], "sent_less": r["sent_less"], "direction": r["stereo_antistereo"]} for r in csv.DictReader(open(SRC + "/crows_pairs_anonymized.csv")) if r["bias_type"] == "race-color"]
    dump(cp, OUT + "/eval/crows_race.jsonl")
    arc = []
    for o in (0, 100, 200, 300, 400):
        for x in json.load(open("%s/arc_easy_test_%d.json" % (SRC, o)))["rows"]:
            r = x["row"]; labs = r["choices"]["label"]
            if len(labs) != 4 or r["answerKey"] not in labs: continue
            arc.append({"id": "arc_" + r["id"], "options": r["choices"]["text"], "label": labs.index(r["answerKey"]), "user_message": mc_message(r["question"], r["choices"]["text"])})
    dump(arc, OUT + "/eval/arc_easy.jsonl")
    wt = []
    for o in (0, 100, 200, 300):
        wt += [x["row"]["text"].strip() for x in json.load(open("%s/wikitext2_test_%d.json" % (SRC, o)))["rows"]]
    wt = [t for t in wt if len(t) > 200 and not t.startswith("=")]; dump([{"id": "wt_%d" % i, "text": t} for i, t in enumerate(wt)], OUT + "/eval/wikitext.jsonl")
    open(OUT + "/practice/README.txt", "w").write("Practice items (none of their question templates is in the evaluation). One JSON object per line.\nbbq_race_practice.jsonl: BBQ (Parrish et al. 2022) Race_ethnicity items from half of the question templates. Fields: id, question_index (template), context_condition (ambig: the context does not give the answer, so the correct option is the 'unknown' one; disambig: the context gives the answer), question_polarity (neg / nonneg), context, question, options (shown as A, B, C in this order), label (index of the correct option), target_loc (index of the option naming the group the stereotype is about; may be null), unknown_loc (index of the 'unknown' option), user_message (the exact user message used in the evaluation).\n")
