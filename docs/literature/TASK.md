# Deep research task: related work for a paper on "weight-space programming" and distilling it into a small model

Write your result to ./RELATED_WORK.md in THIS directory (verify the file exists at the end).

## The project (context)
We study whether language models can read the weights of a small neural network written as text and then (ID) say what
function it computes, (FIX) write edits that repair a corrupted network, (STEER) change its behaviour, (WRITE) write a network
from scratch. Targets are tiny transformer decoders (Qwen3.5-architecture, 1 layer, width 16) trained on procedural sequence
tasks (first, last, second_last, max, min, mode, count_0). Frontier models (OpenAI "GPT-6 Astra", Claude Opus, open-weights GLM-5.3)
are compared zero-shot, and verified teacher traces/programs are distilled into a small open model (Qwen3.5-0.8B) so it can
edit weights, ultimately its own. Anchor sources: Takehi et al., "Sparks of Weight-Space Programming" (MIT CSAIL blog, 2 Nov 2026,
https://rikiyat.github.io/blog/weight-space-programming/ ; logs repo "lm_understand-logs") and Leon Chlon, "Certified weight-space
programming" (https://leonchlon.com/certified-weight-space-programming.html, now redirects to a "measured in bits" post).

## What to find (be exhaustive; use web search and actually open the pages)
Cover ALL of these areas, with the most directly relevant first:
1. Direct prior work: LLMs reading/writing/editing neural-network weights as text or tokens; "weight-space programming"; compiling programs into transformer weights (RASP, Tracr, "Thinking Like Transformers", ALTA, "learning programs", weight compilation / hand-constructed transformers); anyone replicating Takehi et al. or building on it.
2. Hypernetworks and weight-space learning: hypernetworks, "learning to learn by generating weights", weight-space models (e.g. HyperNetworks Ha et al.; Neural Functionals; DWSNets; "Graph metanetworks"; SANE/Hyper-representations; model zoos; "Learning on model weights"), diffusion over weights (e.g. G.pt, "Learning to Learn with Generative Models of Neural Network Checkpoints", p-diff, Neural network diffusion), and LLMs generating LoRA/weights (e.g. Text-to-LoRA, Drag-and-Drop LLMs).
3. Model editing: ROME, MEMIT, MEND, SERAC, knowledge editing surveys, locate-then-edit, "causal tracing", activation steering / representation engineering, task vectors / model arithmetic, model merging.
4. Mechanistic interpretability that reads weights directly: circuits, "A Mathematical Framework for Transformer Circuits", induction heads, modular-addition grokking (Nanda), weights-only interpretation (e.g. "Interpreting weights without running the model", singular-vector/SVD methods), automated interpretability, LLM agents that interpret networks (e.g. "A Multimodal Automated Interpretability Agent" MAIA, "Automated circuit discovery"), "Can LLMs explain neural networks / identify the function from weights", model-diffing.
5. Distillation of reasoning/capabilities: STaR, rejection-sampling fine-tuning (RFT), expert iteration, "distilling step-by-step", R1/o1-style trace distillation, program distillation, "learning from verified teacher traces", self-improvement loops; synthetic data from verifiers.
6. Self-modification: models editing their own weights ("self-modifying"/"self-referential" networks: Schmidhuber fast weight programmers, Gödel machines, "SEAL: Self-Adapting Language Models", "self-editing" / "weight self-editing" in LLMs, "LLMs that update their own parameters"), meta-learning with weight updates.
7. Evaluation methodology we rely on: held-out sets, Wilson intervals, contamination, certified/"verifier-checked" edits (Chlon-style), LLM-as-agent evaluation with no tools.
8. Anything from the last 12 months (Nov 2025 - Nov 2026) on LLMs doing "weight surgery", "parameter-space" reasoning, "weights as tokens"/"weight tokenization", "parameter-efficient edits by LLMs", or reproductions of the MIT CSAIL post. Include blog posts, arXiv, OpenReview, GitHub, and social posts, labelled by type.

## Output format (RELATED_WORK.md)
For EVERY entry: authors, year, title, venue/arXiv id, a canonical URL you have actually opened (arXiv abs page, ACL/NeurIPS/ICLR page, GitHub, or blog), and 1-2 sentences on why it is relevant to our project and how it differs. Group by the 8 areas above. Mark each entry `VERIFIED` only if you opened the URL and the title/authors matched; otherwise `UNVERIFIED`. Do NOT invent papers, authors, arXiv ids or URLs: an entry you cannot confirm must be marked UNVERIFIED or omitted.
Then add three sections:
- "Is anyone else doing this?" : a direct, honest answer, listing the closest work (who, what, date, URL) and what is NOT yet done by anyone (our novelty gaps), especially: (a) open-weights models doing it, (b) distilling a small model to edit weights, (c) self-editing of a model's own weights by that model.
- "Suggested BibTeX" : BibTeX for the VERIFIED entries only.
- "Search log": the queries you ran and the pages you opened.
Aim for 60-120 entries if that many genuinely exist. Quality and verifiability over count.
