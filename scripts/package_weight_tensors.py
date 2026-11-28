"""Package every edited weight tensor (and every control edit) of this project into zip archives for a GitHub Release, with checksums.
  python3 scripts/package_weight_tensors.py --repo <private working copy> --out <dir> [--level 6] [--set tensors|activations]
--set activations packages the forward-pass activation dumps (work/fwd_*/) instead, as wsp-activations-*.zip with
ACTIVATION_SHA256SUMS.txt and ACTIVATION_MANIFEST.tsv.
Inputs: the full-size tensors that are not in git (docs/EXCLUDED_BINARIES.tsv), edit versions that were never tracked, and control edits
(random, letter-rotation, math controls) that were built outside the run folders. Each archive keeps the file's repository path, or
controls/<name>/ for control edits, so an unzipped archive drops into a clone of this repository.
Writes: <out>/wsp-tensors-<group>.zip, <out>/SHA256SUMS.txt (every tensor, by its path inside the archives), <out>/TENSOR_MANIFEST.tsv."""
import argparse, hashlib, os, zipfile

# (group, list of (source path or dir, archive prefix or None = keep repo-relative path))
def plan(repo):
    R = lambda *p: os.path.join(repo, *p)
    runs = [("exp8-fable52-math", ["exp8/runs8/fable52_p10"]),
            ("bias-fable52-v1", ["bias/runs/fable52_bias_p10"]),
            ("bias-fable52-v2", ["bias/runs/fable52_bias_p10_v2"]),
            ("bias-opus55", ["bias/runs/opus55_bias_p10_a", "bias/runs/opus55_bias_p10_b", "bias/runs/opus55_bias_p10_v2a", "bias/runs/opus55_bias_p10_v2b"]),
            ("bias-other-editors", ["bias/runs/astra_bias_p10", "bias/runs/sonnet55_bias_p10_b", "bias/runs/script_smoke1", "bias/runs/script_smoke2"]),
            ("exp8-glm53-and-smoke", ["exp8/runs8/glm53_p10", "exp8/runs8/glm53_p10_v3", "exp8/runs8/podtest", "exp8/runs8/selftest", "exp8/runs8/smoke_20261117",
                                      "exp8/runs8/smokepar2_A", "exp8/runs8/smokepar2_B", "exp8/runs8/smokepar3_A", "exp8/runs8/smokepar3_B"])]
    ctl = [("controls-bias-fable52-v1-random", ["/dev/shm/wsp_bias/rand_fable52_bias_p10_rand%d" % k for k in range(5)]),
           ("controls-bias-fable52-v2-random", ["/dev/shm/wsp_bias/rand_fable52_bias_p10_v2_rand%d" % k for k in range(5)]),
           ("controls-bias-opus55a-random", ["/dev/shm/wsp_bias/rand_opus55_bias_p10_a_rand%d" % k for k in range(5)]),
           ("controls-bias-rotation-and-scored-copies", ["/dev/shm/wsp_ctl/fable_rot1", "/dev/shm/wsp_ctl/fable_v2_rot1", "/dev/shm/wsp_ctl/fable_v2_rot1_step1", "/dev/shm/wsp_ctl/opusA_rot1",
                                                          "/dev/shm/wsp_bias/fable_final_edit", "/dev/shm/wsp_bias/astra_rejected_edit"]),
           ("controls-exp8-math", ["/dev/shm/wsp_math/edits/fable_rand0", "/dev/shm/wsp_math/edits/p50c"])]
    out = []
    for g, dirs in runs:
        files = []
        for d in dirs:
            for root, _, fs in os.walk(R(d)):
                if "/work/fwd_" in root + "/": continue          # activation dumps: not edits (packaged separately if at all)
                for f in sorted(fs):
                    if f.endswith((".npy", ".pt", ".pkl")): p = os.path.join(root, f); files.append((p, os.path.relpath(p, repo)))
        out.append((g, files))
    for g, dirs in ctl:
        files = []
        for d in dirs:
            for root, _, fs in os.walk(d):
                for f in sorted(fs):
                    if f.endswith((".npy", ".pt", ".json")): p = os.path.join(root, f); files.append((p, "controls/%s/%s" % (os.path.basename(d), os.path.relpath(p, d))))
        out.append((g, files))
    return out

# Forward-pass activation dumps (work/fwd_<k>/): what each editor received from its forward_pass calls. Split so every archive
# stays well under GitHub's 2 GB per-asset limit (a single dump folder is never split across archives).
ACT_GROUPS = [("exp8-fable52-math", ["exp8/runs8/fable52_p10"]),
              ("exp8-glm53-and-smoke", ["exp8/runs8/glm53_p10", "exp8/runs8/glm53_p10_v3", "exp8/runs8/podtest", "exp8/runs8/smokepar2_A",
                                        "exp8/runs8/smokepar2_B", "exp8/runs8/smokepar3_A", "exp8/runs8/smokepar3_B"]),
              ("bias-all-editors", ["bias/runs"])]
ACT_PART_BYTES = 1_800_000_000

def plan_activations(repo):
    out = []
    for g, dirs in ACT_GROUPS:
        fwd = []
        for d in dirs:
            for root, ds, _ in os.walk(os.path.join(repo, d)):
                for x in sorted(ds):
                    if x.startswith("fwd_") and os.path.basename(root) == "work": fwd.append(os.path.join(root, x))
        parts, cur, size = [], [], 0
        for fd in sorted(fwd):
            fs = [os.path.join(r, f) for r, _, ff in os.walk(fd) for f in sorted(ff)]
            n = sum(os.path.getsize(p) for p in fs)
            if cur and size + n > ACT_PART_BYTES: parts.append(cur); cur, size = [], 0
            cur += [(p, os.path.relpath(p, repo)) for p in fs]; size += n
        if cur: parts.append(cur)
        for i, files in enumerate(parts, 1): out.append(("%s-part%d" % (g, i) if len(parts) > 1 else g, files))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--out", required=True); ap.add_argument("--level", type=int, default=6)
    ap.add_argument("--set", choices=["tensors", "activations"], default="tensors"); a = ap.parse_args()
    act = a.set == "activations"; prefix = "wsp-activations-" if act else "wsp-tensors-"
    os.makedirs(a.out, exist_ok=True); sums = []; man = ["archive\tpath_in_archive\tbytes\tsha256"]
    for g, files in (plan_activations(a.repo) if act else plan(a.repo)):
        if not files: print("EMPTY group", g); continue
        zp = os.path.join(a.out, prefix + "%s.zip" % g); tot = 0
        with zipfile.ZipFile(zp + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=a.level, allowZip64=True) as z:
            for src, arc in files:
                h = hashlib.sha256()
                with open(src, "rb") as f:
                    for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
                z.write(src, arc); n = os.path.getsize(src); tot += n; sums.append("%s  %s" % (h.hexdigest(), arc)); man.append("%s\t%s\t%d\t%s" % (os.path.basename(zp), arc, n, h.hexdigest()))
        os.rename(zp + ".part", zp); print("%-45s %4d files %8.1f MB -> %8.1f MB" % (os.path.basename(zp), len(files), tot / 1e6, os.path.getsize(zp) / 1e6), flush=True)
    sn, mn = ("ACTIVATION_SHA256SUMS.txt", "ACTIVATION_MANIFEST.tsv") if act else ("SHA256SUMS.txt", "TENSOR_MANIFEST.tsv")
    open(os.path.join(a.out, sn), "w").write("\n".join(sums) + "\n"); open(os.path.join(a.out, mn), "w").write("\n".join(man) + "\n")

if __name__ == "__main__": main()
