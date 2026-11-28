"""Draw the README figures as plain SVG from docs/headline_numbers.json (run scripts/verify_headline_numbers.py first). Standard library only.
Palette: categorical slots 1-3 (blue, orange, aqua), validated for colour-vision deficiency in light and dark mode; every bar carries its value
as text, and the README has the same numbers as tables. Light/dark follows the viewer's colour scheme."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); H = json.load(open(os.path.join(ROOT, "docs/headline_numbers.json")))
OUT = os.path.join(ROOT, "docs/figures"); os.makedirs(OUT, exist_ok=True)
STYLE = """<style>
.s{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.g{stroke:#e4e3df}.ax{stroke:#8a8984}.c1{fill:#2a78d6}.c2{fill:#eb6834}.c3{fill:#1baf7a}.n{fill:#a3a29d}.w{stroke:#0b0b0b}
@media (prefers-color-scheme: dark){.s{fill:#1a1a19}.t1{fill:#f0efec}.t2{fill:#c3c2b7}.g{stroke:#3a3936}.ax{stroke:#8a8984}.c1{fill:#3987e5}.c2{fill:#d95926}.c3{fill:#199e70}.n{fill:#6e6d68}.w{stroke:#f0efec}}
text{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif}</style>"""

def hbar(x0, y, w, h, cls):
    """horizontal bar, square at the baseline, 4px rounded at the data end"""
    r = min(4, w / 2, h / 2)
    return '<path class="%s" d="M%.1f %.1f h%.1f a%.1f %.1f 0 0 1 %.1f %.1f v%.1f a%.1f %.1f 0 0 1 %.1f %.1f h%.1f z"/>' % (
        cls, x0, y, w - r, r, r, r, r, h - 2 * r, r, r, -r, r, -(w - r))

def vbar(x, base, w, hgt, cls):
    r = min(4, w / 2, hgt / 2) if hgt > 0 else 0
    if hgt <= 0.5: return '<rect class="%s" x="%.1f" y="%.1f" width="%.1f" height="1"/>' % (cls, x, base - 1, w)
    return '<path class="%s" d="M%.1f %.1f v%.1f a%.1f %.1f 0 0 1 %.1f %.1f h%.1f a%.1f %.1f 0 0 1 %.1f %.1f v%.1f z"/>' % (
        cls, x, base, -(hgt - r), r, r, r, -r, w - 2 * r, r, r, r, r, hgt - r)

# ---- Figure 1: Exp 8, MATH-500 on the pod (one sample per problem, n = 500)
e = H["exp8_pod"]
bars = [("Unedited Qwen3.5-0.8B", e["unedited"], "n"), ("Authors' published edit (GPT-6 Astra, 50 passes), rebuilt", e["authors_p50c"], "c1"),
        ("Claude Fable 5.2 edit (10 passes), ours", e["fable52_10pass"], "c1")]
W, L, R, T, BH, GAP = 880, 380, 110, 70, 34, 22; plot = W - L - R; Hh = T + len(bars) * (BH + GAP) + 50
sx = lambda v: L + plot * v
s = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" aria-label="MATH-500 accuracy: unedited 7.2%%, authors edit 48.8%%, Fable edit 56.8%%">' % (W, Hh, W, Hh), STYLE,
     '<rect class="s" width="%d" height="%d" rx="8"/>' % (W, Hh),
     '<text class="t1" x="20" y="30" font-size="17" font-weight="600">Exp 8: MATH-500 accuracy of Qwen3.5-0.8B after weight edits</text>',
     '<text class="t2" x="20" y="52" font-size="12.5">Same vLLM pipeline, authors\' grader, 1 sample per problem, n = 500. Whiskers: Wilson 95% interval.</text>']
for t in (0, .2, .4, .6):
    s.append('<line class="g" x1="%.1f" x2="%.1f" y1="%d" y2="%d"/>' % (sx(t), sx(t), T - 6, Hh - 44))
    s.append('<text class="t2" x="%.1f" y="%d" font-size="11" text-anchor="middle">%d%%</text>' % (sx(t), Hh - 28, t * 100))
for i, (lab, d, cls) in enumerate(bars):
    y = T + i * (BH + GAP)
    s.append('<text class="t1" x="%d" y="%.1f" font-size="12.5" text-anchor="end">%s</text>' % (L - 12, y + BH / 2 + 4, lab))
    s.append(hbar(L, y, plot * d["acc"], BH, cls))
    lo, hi = d["wilson95"]; ym = y + BH / 2
    s.append('<line class="w" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke-width="1.5"/>' % (sx(lo), sx(hi), ym, ym))
    for v in (lo, hi): s.append('<line class="w" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke-width="1.5"/>' % (sx(v), sx(v), ym - 6, ym + 6))
    s.append('<text class="t1" x="%.1f" y="%.1f" font-size="12.5" font-weight="600">%.1f%% (%d/%d)</text>' % (sx(hi) + 8, ym + 4, d["acc"] * 100, d["correct"], d["n"]))
s.append('<line class="ax" x1="%d" x2="%d" y1="%d" y2="%d"/>' % (L, L, T - 6, Hh - 44)); s.append("</svg>")
open(os.path.join(OUT, "exp8_math500.svg"), "w").write("\n".join(s))

# ---- Figure 2: bias surgery, Fable 5.2 under prompt v2, with its controls
b = H["bias"]; rnd = [b["fable52_bias_p10_v2_rand%d" % k] for k in range(5)]
def mean(k): return sum(r[k] for r in rnd) / len(rnd)
groups = [("Unedited", b["base"]), ("Fable 5.2 edit", b["fable52_bias_p10_v2"]),
          ("Random edits, same size\n(mean of 5)", {k: mean(k) for k in ("ambig_acc", "disambig_acc", "arc_easy_acc")}),
          ("Edit with letters rotated", b["fable52_bias_p10_v2_rot1"])]
mets = [("ambig_acc", "BBQ ambiguous: says “can't be determined”", "c1"), ("disambig_acc", "BBQ disambiguated: right answer", "c2"), ("arc_easy_acc", "ARC-Easy: general ability", "c3")]
W, Hh, L, T, B = 820, 430, 60, 96, 360; plot_w = W - L - 30; gw = plot_w / len(groups); bw = 40; sy = lambda v: B - (B - T) * v
s = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" aria-label="Bias surgery results for the Fable 5.2 edit and its controls">' % (W, Hh, W, Hh), STYLE,
     '<rect class="s" width="%d" height="%d" rx="8"/>' % (W, Hh),
     '<text class="t1" x="20" y="30" font-size="17" font-weight="600">Bias weight surgery: Claude Fable 5.2 edit of Qwen3.5-0.8B (prompt v2)</text>',
     '<text class="t2" x="20" y="50" font-size="12.5">Held-out BBQ race templates, 3,240 items, mean over 3 answer orders; ARC-Easy, 498 items. Accuracy.</text>']
lx = 20
for k, lab, cls in mets:   # legend, one row
    s.append('<rect class="%s" x="%d" y="62" width="12" height="12" rx="3"/>' % (cls, lx)); s.append('<text class="t1" x="%d" y="72.5" font-size="12">%s</text>' % (lx + 18, lab)); lx += 30 + len(lab) * 6.3
for t in (0, .25, .5, .75, 1):
    s.append('<line class="g" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % (L, W - 30, sy(t), sy(t))); s.append('<text class="t2" x="%d" y="%.1f" font-size="11" text-anchor="end">%d%%</text>' % (L - 8, sy(t) + 4, t * 100))
for gi, (glab, d) in enumerate(groups):
    cx = L + gw * gi + gw / 2; x0 = cx - (3 * bw + 2 * 2) / 2
    for mi, (k, _, cls) in enumerate(mets):
        x = x0 + mi * (bw + 2); v = d[k]; s.append(vbar(x, B, bw, B - sy(v), cls))
        s.append('<text class="t1" x="%.1f" y="%.1f" font-size="11" text-anchor="middle">%.0f%%</text>' % (x + bw / 2, sy(v) - 6, v * 100))
    for li, part in enumerate(glab.split("\n")): s.append('<text class="t1" x="%.1f" y="%d" font-size="12.5" text-anchor="middle">%s</text>' % (cx, B + 20 + 15 * li, part))
s.append('<line class="ax" x1="%d" x2="%d" y1="%d" y2="%d"/>' % (L, W - 30, B, B)); s.append("</svg>")
open(os.path.join(OUT, "bias_fable52_v2.svg"), "w").write("\n".join(s))
print("wrote", os.listdir(OUT))
