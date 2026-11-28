# Presentation

- **[`slides.pdf`](slides.pdf)**: 14 slides, 16:9, ready to present or share.
- **[`slides.html`](slides.html)**: the same deck as one self-contained web page. Download it with the repository, open it in a browser, and use the arrow keys or click. It follows your light/dark setting. It loads the figures from `../figures/`.
- The outline below is the same content in plain text.

## Outline

1. **Weight-space programming: can a language model edit another model's weights by hand?** An open replication of Takehi, Teoh, Zhang & Khattab (MIT CSAIL, 2026), plus a new bias weight-surgery experiment.
2. **The original claim.** A frontier model given weights as text can read them (which game, which shape) and edit them. GPT-6 Astra raised Qwen3.5-0.8B's MATH-500 score from 7.9% to 48.1% by editing about 0.016% of its weights, with no training.
3. **Our pipeline reproduces the authors' numbers.** Unedited 7.2% (authors 7.9%); the authors' 50-pass edit rebuilt bit-exact 48.8% (authors 48.1%).
4. **Claude Fable 5.2 as the editor, 10 passes: 56.8%** (284/500). Against unedited: 248 problems wrong→right, 0 right→wrong. Against the authors' 50-pass edit: 73 vs 33 (p = 0.0001).
5. **What Fable did, and the caveats.** It damps a "Wait" loop and wires repetition-sensitive neurons to end the thinking. One run; one sample; two pods; a crash mid-run; possible prior knowledge.
6. **Direction, not size.** Locally (interim), Fable's edit 96/161; a same-size random edit 4/75; 39 to 0 on common problems.
7. **New experiment: bias weight surgery.** Make the model say "cannot be determined" on ambiguous BBQ race questions without other damage. Held-out templates, seven criteria fixed in advance, random and letter-rotation controls.
8. **Fable 5.2: 6.6% → 93.4% correct abstention**, disambiguated 75.2% → 74.6%, ARC-Easy 80.5% → 80.3%. Rotating its letter wiring removes the effect (0.7%).
9. **Five editors, mixed results.** Fable v2 and v1 and Opus a meet all criteria (the v1 runs broke a rule). Other runs gave a small effect, no edit, or a broken model.
10. **How to read it.** Abstention, not de-biasing: the unedited model shows no measurable stereotype preference. The v2 rule audit is open.
11. **Reading networks.** Exp 1: Astra, Opus 5.5, Fable 5.1, Gemini 4 Argon 4/4; Fable 5.2 12/12 and 4/4 on permuted weights; Nemotron 1/4; GLM-5.3 and MiMo 0/4. Exp 2: Fable 5.2 3/3, Opus 5.5 3/3, Fable 5.1 2/3.
12. **Next: open-weight editors, tested fairly.** A no-network sandbox and a provider-pinned relay. DeepSeek-V4.1-Flash first, then GLM-5.3 and Kimi K3.1 Pro.
13. **What this adds, and what's open.**
14. **Everything is in the repository.**
