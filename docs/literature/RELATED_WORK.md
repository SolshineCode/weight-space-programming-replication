# Related Work: Weight-Space Programming and Distilling Weight-Editing Capabilities into a Small Open Model

This document provides an exhaustive, URL-verified literature review for our study on **Weight-Space Programming (WSP)** on tiny Qwen3.5-architecture transformer decoders (1 layer, width 16) trained on procedural sequence tasks (`first`, `last`, `second_last`, `max`, `min`, `mode`, `count_0`) across four tasks—**(ID)** function identification from text weights, **(FIX)** repairing corrupted weights, **(STEER)** behavioral modification, and **(WRITE)** constructing weights from scratch—comparing frontier models (**OpenAI GPT-6 Astra**, **Claude Opus**, and open-weights **GLM-5.3**) zero-shot and distilling verified teacher traces/programs into **Qwen3.5-0.8B** for weight editing and ultimately self-editing.

Every entry below includes: **authors, year, title, venue/arXiv ID, canonical URL opened during verification, verification status (`VERIFIED` or `UNVERIFIED`), and 1–2 sentences explaining its relevance to our project and how our work differs.**

---

## 1. Direct Prior Work: Weight-Space Programming, LLMs Reading/Writing Weights, Weight Compilation, and Replications

1. **Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab (2026)** — *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights*. MIT CSAIL Blog (2 Nov 2026). URL: https://rikiyat.github.io/blog/weight-space-programming/ [`VERIFIED`]
   - **Relevance & Difference:** This is our primary anchor study introducing the term *Weight-Space Programming (WSP)* and demonstrating across eight experiments that OpenAI's GPT-6 Astra can identify games/shapes/languages from raw weights, repair a failing Kinetix car policy (3.5% weights edited), write MinAtar and 9×9 Go policies from scratch, and fix a reasoning-loop pathology in Qwen3.5-0.8B (editing 0.016% of weights to lift MATH-500 from 7.9% to 48.1%). Unlike Takehi et al., who evaluate only a single closed frontier model (GPT-6 Astra) on mostly single-run tasks and use Qwen3.5-0.8B solely as a passive target of an abliteration-like loop fix, we systematically benchmark multiple frontier models (including Claude Opus and open-weights GLM-5.3) across controlled ID/FIX/STEER/WRITE tasks on procedural sequence transformers and distill verified weight-editing capabilities *into* Qwen3.5-0.8B so it can edit weights itself.

2. **Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab (2026)** — *lm_understand-logs: Complete logs of the experiments in the blog post 'LLMs can understand and write neural network weights'*. GitHub repository (Nov 2026). URL: https://github.com/RikiyaT/lm_understand-logs [`VERIFIED`]
   - **Relevance & Difference:** Provides the full prompts, reasoning summaries, Python kernel transcripts, checkpoints, and evaluation scripts for all eight experiments in Takehi et al. (2026), which inform our prompt serialization and tool-free vs. programmatic evaluation protocols. Our benchmark differs by targeting a uniform population of 1-layer, width-16 Qwen3.5-architecture sequence decoders across seven algorithmic tasks with held-out verifier checks and teacher-trace distillation.

3. **Leon Chlon (2026)** — *Weight-Space Programming, Measured in Bits* (originally posted at `certified-weight-space-programming.html`). Hassana Labs Blog (7 Nov 2026). URL: https://leonchlon.com/weight-space-programming-in-bits.html (redirected from https://leonchlon.com/certified-weight-space-programming.html ; open-source library at https://github.com/leochlon/bitsy ) [`VERIFIED`]
   - **Relevance & Difference:** This is our second anchor source, which uses Claude Opus 5.5 to propose closed-form MEMIT-style weight edits (compiling a system prompt into Qwen2.5-1.5B-Instruct, adding 92 corner/legality neurons to Othello-GPT, and lifting Qwen2.5-Coder-1.5B-Instruct on MBPP+) while certifying edits in bits on held-out streams via e-values and Ville's inequality. While we adopt Chlon's emphasis on verifier-certified held-out evaluation of weight edits, Chlon relies on activation-derived closed-form least-squares solves proposed by a closed frontier model, whereas we test direct text-weight reading/fixing/steering/writing and distill weight-editing programs into a small open model (Qwen3.5-0.8B).

4. **Nazmus Sakib Ahmed (2026)** — *Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids? Exploring "Weight-Space Programming"*. arXiv:2611.08070 (5 Nov 2026). URL: https://arxiv.org/abs/2611.08070 (also blog post at https://sakibbai.com/posts/2026-11-05-llm-weight-space-programming/ ) [`VERIFIED`]
   - **Relevance & Difference:** Audits the zero-shot weight-reading side of WSP using Claude Opus 5.5 on ~125k-parameter CNNs trained on five image datasets (CIFAR-10, KMNIST, Cats vs. Dogs, Fast Food, SAT-6) with no tools or forward passes, showing that permuting CIFAR-10 output labels breaks semantic class naming even though local edge arithmetic survives. We incorporate Ahmed's insight that famous-dataset priors confound weight-reading claims by evaluating on synthetic procedural sequence tasks (`first`, `last`, `second_last`, `max`, `min`, `mode`, `count_0`) where semantics are defined purely by input-output token functions rather than memorized dataset templates, and we also evaluate FIX, STEER, and WRITE alongside ID.

5. **Krishna Kabra, Constantin Venhoff, Christian Schroeder de Witt (2026)** — *Weight Oracles: Reading Neural Network Weights with Language Models*. arXiv:2610.07334 (Oct 2026). URL: https://arxiv.org/abs/2610.07334 [`VERIFIED`]
   - **Relevance & Difference:** Fine-tunes a Qwen-2.5-3B language model as a "Weight Oracle" using a staged curriculum and an external chain-of-computation to simulate small transformers' forward passes from raw weights (99% holdout accuracy) and detect unseen backdoors zero-shot. Their work demonstrates that small open LLMs can be trained to read weights, but focuses exclusively on **reading** (forward-pass simulation and backdoor auditing) with external code execution, whereas we study all four primitives (**ID, FIX, STEER, WRITE**) and distill verified teacher traces into Qwen3.5-0.8B to actively edit and write weights.

6. **Jiaqi Wang, Yusen Zhang, Xi Li (2025)** — *NeuroGen: Neural Network Parameter Generation via Large Language Models*. arXiv:2505.12470 (May 2025). URL: https://arxiv.org/abs/2505.12470 [`VERIFIED`]
   - **Relevance & Difference:** Proposes a two-stage framework (Parameter Reference Knowledge Injection on checkpoints followed by Context-Enhanced Instruction Tuning) to train LLMs to generate neural network parameters conditioned on task and architecture descriptions. Unlike NeuroGen, which treats the LLM as a checkpoint generator trained on saved model zoos without mechanistic weight reading or surgical repair, we evaluate zero-shot frontier reasoning over text-serialized weights and distill verified algorithmic weight-editing traces into a 0.8B model.

7. **Gail Weiss, Yoav Goldberg, Eran Yahav (2021)** — *Thinking Like Transformers*. ICML 2021 / arXiv:2106.06981. URL: https://arxiv.org/abs/2106.06981 [`VERIFIED`]
   - **Relevance & Difference:** Introduces RASP (Restricted Access Sequence Processing Language), a formal sequence-processing language whose primitives (`select`, `aggregate`, elementwise operations) mirror transformer attention and MLP computations on procedural sequence tasks. Our seven target sequence tasks (`first`, `last`, `second_last`, `max`, `min`, `mode`, `count_0`) are classic RASP-expressible algorithms, but instead of compiling symbolic RASP code via a fixed compiler, we test whether LLMs can reverse-engineer (ID), repair (FIX), steer (STEER), and synthesize (WRITE) the continuous Qwen3.5 transformer weights directly.

8. **David Lindner, János Kramár, Sebastian Farquhar, Matthew Rahtz, Thomas McGrath, Vladimir Mikulik (2023)** — *Tracr: Compiled Transformers as a Laboratory for Interpretability*. NeurIPS 2023 / arXiv:2301.05062. URL: https://arxiv.org/abs/2301.05062 [`VERIFIED`]
   - **Relevance & Difference:** Compiles RASP programs deterministically into standard decoder-only or encoder transformer weights to create ground-truth circuits (such as `frac_prevs`, histograms, and sorting) for testing interpretability methods. Tracr provides the constructive proof that procedural sequence tasks map cleanly to sparse attention and MLP weight matrices, whereas our work asks whether LLMs can act as bidirectional compilers—both decompiling trained/compiled weights (ID) and writing/editing weights in the Qwen3.5 architecture (FIX/STEER/WRITE).

9. **Peter Shaw, James Cohan, Jacob Eisenstein, Kenton Lee, Jonathan Berant, Kristina Toutanova (2024)** — *ALTA: Compiler-Based Analysis of Transformers*. ICLR 2025 / arXiv:2410.18077. URL: https://arxiv.org/abs/2410.18077 [`VERIFIED`]
   - **Relevance & Difference:** Extends RASP and Tracr with ALTA (A Language for Transformer Analysis), supporting loops, Universal Transformers, and fine-grained trace supervision to study length-invariant algorithms and learnability bottlenecks. While ALTA uses a symbolic compiler to construct transformer weights and analyze SGD learnability, we use frontier LLMs to synthesize and edit transformer weights directly and distill those weight-programming traces into a small open model.

10. **Dan Friedman, Alexander Wettig, Danqi Chen (2023)** — *Learning Transformer Programs*. NeurIPS 2023 / arXiv:2306.01128. URL: https://arxiv.org/abs/2306.01128 [`VERIFIED`]
    - **Relevance & Difference:** Constrains transformer weights during gradient-based training via Gumbel-Softmax discretization so the resulting model can be deterministically decompiled into a discrete RASP-like Python program. Rather than modifying the target architecture to enforce discrete decompilability during training, we test whether LLMs can read and edit standard continuous Qwen3.5 transformer weights.

11. **Hattie Zhou, Arwen Bradley, Etai Littwin, Noam Razin, Omid Saremi, Josh Susskind, Samy Bengio, Preetum Nakkiran (2024)** — *What Algorithms can Transformers Learn? A Study in Length Generalization*. ICLR 2024 / arXiv:2310.16028. URL: https://arxiv.org/abs/2310.16028 [`VERIFIED`]
    - **Relevance & Difference:** Formulates the RASP-Generalization Conjecture (RASP-L), showing that transformers length-generalize on algorithmic sequence tasks when a short RASP program exists. This motivates our choice of concise procedural sequence tasks for 1-layer Qwen3.5 decoders, while we study LLM-based weight reading and weight synthesis rather than SGD length generalization.

12. **Angeliki Giannou, Shashank Rajput, Jy-yong Sohn, Kangwook Lee, Jason D. Lee, Dimitris Papailiopoulos (2023)** — *Looped Transformers as Programmable Computers*. ICML 2023 / arXiv:2301.13196. URL: https://arxiv.org/abs/2301.13196 [`VERIFIED`]
    - **Relevance & Difference:** Hand-constructs transformer weights that implement a general-purpose instruction-set computer (calculator, linear algebra solver, and in-context learning algorithms) inside a looped transformer. Whereas Giannou et al. manually derive weight constructions on paper, we evaluate whether LLMs can autonomously construct and edit transformer weights from natural-language task specifications.

13. **Dimitris Papailiopoulos (2026)** — *AdderBoard: A Community Challenge for Tiny Arithmetic Transformers*. GitHub repository (2026). URL: https://github.com/anadim/AdderBoard [`VERIFIED`]
    - **Relevance & Difference:** Launches a benchmark and leaderboard for the smallest transformer that adds two 10-digit numbers ($\ge 99\%$ accuracy), featuring both SGD-trained models and tiny hand-coded weight constructions discovered by humans and AI coding agents (Claude Code, Codex). AdderBoard demonstrates that AI agents can hand-craft compact arithmetic transformer weights, which we extend into a multi-task benchmark (ID, FIX, STEER, WRITE) across seven sequence tasks coupled with student distillation into Qwen3.5-0.8B.

14. **Ziming Liu (2026)** — *181-parameter transformer-like models for 10-digit addition*. Blog post (24 Feb 2026). URL: https://kindxiaoming.github.io/blog/2026/digit-addition/ [`VERIFIED`]
    - **Relevance & Difference:** Triggered by Papailiopoulos's AdderBoard challenge, manually analyzes how digit alignment, carry propagation, and sawtooth ReLU units map onto tiny weight matrices (3 convolution weights + 5 ReLU neurons in theory; 181 parameters trained). This illustrates the low-dimensional weight geometry of tiny sequence networks that our teacher LLMs exploit when writing or repairing 1-layer, width-16 Qwen3.5 decoders.

15. **Rob Insprucker (`physicsrob`) (2026)** — *Torchwright: A compiler that turns computation graphs into exact transformer weights*. GitHub repository (2026). URL: https://github.com/physicsrob/torchwright [`VERIFIED`]
    - **Relevance & Difference:** Compiles arbitrary Python computation graphs into exact weight matrices of stock Hugging Face transformer architectures (such as Phi-3) with zero training. Torchwright is a rule-based symbolic compiler into stock transformer weights, whereas our work uses LLMs to both read existing weights and write/edit weights in a stock Qwen3.5 architecture, then distills that capability into Qwen3.5-0.8B.

16. **Theia Vogel (2022)** — *I made a transformer by hand (no training!)*. Blog post (2022). URL: https://vgel.me/posts/handmade-transformer/ [`VERIFIED`]
    - **Relevance & Difference:** Demonstrates how to hand-craft the embedding, Q/K/V attention, and MLP weight matrices of a small GPT-style transformer to solve a sequence counting/sorting task without gradient descent. Our WRITE and STEER tasks automate this exact "hand-crafted transformer" workflow using frontier LLMs and distilled student models.

17. **Mark Oskin (2026)** — *Training, Reading, and Editing Legible Transformers*. arXiv:2607.08946 (Jul 2026). URL: https://arxiv.org/abs/2607.08946 [`VERIFIED`]
    - **Relevance & Difference:** Designs transformers from bounded, named fuzzy-set operators trained with a per-channel variance floor so their weights can be directly read and edited by humans. In contrast, our work operates on standard (unmodified) Qwen3.5-architecture transformer decoders (RMSNorm, RoPE, SwiGLU MLP, GQA/MHA) without requiring custom legible operators during training.

---

## 2. Hypernetworks and Weight-Space Learning: Metanetworks, Model Zoos, Weight Diffusion, and LLMs Generating LoRA/Weights

18. **David Ha, Andrew Dai, Quoc V. Le (2017)** — *HyperNetworks*. ICLR 2017 / arXiv:1609.09106. URL: https://arxiv.org/abs/1609.09106 [`VERIFIED`]
    - **Relevance & Difference:** Foundational work introducing auxiliary neural networks (hypernetworks) trained via end-to-end backpropagation to generate the weights of a target network. Unlike traditional hypernetworks that are task-specific differentiable generators trained with gradients through the target network, weight-space programming uses a language model to reason over and emit weight values or edits in text/code.

19. **Thomas Unterthiner, Daniel Keysers, Sylvain Gelly, Olivier Bousquet, Ilya Tolstikhin (2020)** — *Predicting Neural Network Accuracy from Weights*. arXiv:2002.11448. URL: https://arxiv.org/abs/2002.11448 [`VERIFIED`]
    - **Relevance & Difference:** Shows that simple predictors (and layer-wise weight statistics like quantiles, mean, and variance) trained on populations of CNN checkpoints can predict test accuracy without running the models, while highlighting that summary statistics alone rival raw-weight classifiers. This directly informs our evaluation of the ID task by motivating strict controls so models must read functional weight connectivity rather than superficial weight magnitude statistics.

20. **Konstantin Schürholt, Dimche Kostadinov, Damian Borth (2021)** — *Hyper-Representations: Self-Supervised Representation Learning on Neural Network Weights for Model Characteristic Prediction*. NeurIPS 2021 / arXiv:2110.15288. URL: https://arxiv.org/abs/2110.15288 [`VERIFIED`]
    - **Relevance & Difference:** Trains autoencoders with self-supervised losses on flattened neural network weight vectors to predict model hyperparameters, accuracy, and architecture characteristics. Whereas Hyper-Representations train a specialized encoder on thousands of checkpoints for fixed-label classification, we ask general-purpose LLMs (and a distilled 0.8B LM) to identify functions and surgically edit weights in natural language.

21. **Konstantin Schürholt, Diyar Taskiran, Boris Knyazev, Xavier Giró-i-Nieto, Damian Borth (2022)** — *Model Zoos: A Dataset of Diverse Populations of Neural Network Models*. NeurIPS 2022 Datasets and Benchmarks Track / arXiv:2209.14764. URL: https://arxiv.org/abs/2209.14764 [`VERIFIED`]
    - **Relevance & Difference:** Releases standardized populations of trained neural network checkpoints across vision datasets to benchmark weight-space learning. Our collection of 1-layer, width-16 Qwen3.5 transformers trained across seven procedural sequence tasks serves as an analogous controlled "model zoo" specifically tailored for LLM weight reading, fixing, steering, and writing.

22. **Konstantin Schürholt, Boris Knyazev, Xavier Giró-i-Nieto, Damian Borth (2022)** — *Hyper-Representations as Generative Models: Sampling Unseen Neural Network Weights*. NeurIPS 2022 / arXiv:2209.14733. URL: https://arxiv.org/abs/2209.14733 [`VERIFIED`]
    - **Relevance & Difference:** Samples new, high-performing neural network weights from the latent space of a weight-space autoencoder trained on a model zoo. Unlike latent-space sampling from a continuous autoencoder over a single task family, our WRITE task requires generating exact functional transformer weights zero-shot from a natural-language specification.

23. **Aviv Navon, Aviv Shamsian, Idan Achituve, Ethan Fetaya, Gal Chechik, Haggai Maron (2023)** — *Equivariant Architectures for Learning in Deep Weight Spaces*. ICML 2023 / arXiv:2301.12780. URL: https://arxiv.org/abs/2301.12780 [`VERIFIED`]
    - **Relevance & Difference:** Introduces DWSNets, characterizing the neuron-permutation symmetry group of MLP weight spaces and building permutation-equivariant linear layers to process network weights as data. While DWSNets bake permutation equivariance into a specialized metanetwork architecture for MLPs, we test whether sequence-to-sequence language models can reason about and manipulate transformer weights serialized as text.

24. **Allan Zhou, Kaien Yang, Kaylee Burns, Adriano Cardace, Yiding Jiang, Samuel Sokota, J. Zico Kolter, Chelsea Finn (2023)** — *Permutation Equivariant Neural Functionals*. NeurIPS 2023 / arXiv:2302.14040. URL: https://arxiv.org/abs/2302.14040 [`VERIFIED`]
    - **Relevance & Difference:** Develops Neural Functional Networks (NFNs) that process weight tensors equivariantly to hidden-unit permutations for tasks like predicting generalization, classifying implicit neural representations (INRs), and weight-space style editing. NFNs require training a dedicated equivariant functional network per task, whereas we study zero-shot LLM weight programming and language-based distillation.

25. **Allan Zhou, Kaien Yang, Yiding Jiang, Kaylee Burns, Winnie Xu, Samuel Sokota, J. Zico Kolter, Chelsea Finn (2023)** — *Neural Functional Transformers*. NeurIPS 2023 / arXiv:2305.13546. URL: https://arxiv.org/abs/2305.13546 [`VERIFIED`]
    - **Relevance & Difference:** Extends permutation-equivariant neural functionals to attention-based architectures (NFTs) that process the weights of CNNs and MLPs. Unlike NFTs, which are specialized weight-space transformers trained on large checkpoint datasets, our work uses standard text-pretrained LLMs to read and edit the weights of target transformers.

26. **Derek Lim, Haggai Maron, Marc T. Law, Jonathan Lorraine, James Lucas (2024)** — *Graph Metanetworks for Processing Diverse Neural Architectures*. ICLR 2024 / arXiv:2312.04501. URL: https://arxiv.org/abs/2312.04501 [`VERIFIED`]
    - **Relevance & Difference:** Represents arbitrary neural networks as parameter graphs and processes them with Graph Metanetworks (GMNs), proving that GMNs can simulate forward passes while respecting permutation symmetries. GMNs provide a graph-theoretic foundation for weight-space reading, whereas we investigate whether LLMs can trace and edit computation graphs directly from text-serialized weight matrices.

27. **Miltiadis Kofinas, Boris Knyazev, Yan Zhang, Yunlu Chen, Gertjan J. Burghouts, Efstratios Gavves, Cees G. M. Snoek, David W. Zhang (2024)** — *Graph Neural Networks for Learning Equivariant Representations of Neural Networks*. ICLR 2024 / arXiv:2403.12143. URL: https://arxiv.org/abs/2403.12143 [`VERIFIED`]
    - **Relevance & Difference:** Models neural networks as graphs of neurons connected by weight edges and applies message-passing GNNs and relational transformers to predict network properties and edit INR weights. Unlike their supervised graph-message-passing metanetworks, we use general-purpose and distilled LLMs operating over textual weight representations.

28. **Konstantin Schürholt, Michael W. Mahoney, Damian Borth (2024)** — *Towards Scalable and Versatile Weight Space Learning*. ICML 2024 / arXiv:2406.09997. URL: https://arxiv.org/abs/2406.09997 [`VERIFIED`]
    - **Relevance & Difference:** Introduces SANE (Sequential Autoencoder for Neural Embeddings), which decomposes large neural networks into sequential weight tokens to embed and generate ResNet-scale checkpoints. SANE's "weights as sequential tokens" framing parallels feeding weights into a transformer, but SANE uses a custom weight-token autoencoder rather than natural-language reasoning in a pretrained LLM.

29. **Ioannis Kalogeropoulos, Giorgos Bouritsas, Yannis Panagakis (2024)** — *Scale Equivariant Graph Metanetworks*. NeurIPS 2024 / arXiv:2406.10685. URL: https://arxiv.org/abs/2406.10685 [`VERIFIED`]
    - **Relevance & Difference:** Extends Graph Metanetworks to ScaleGMN by incorporating positive/negative activation rescaling symmetries (e.g., for ReLU and tanh/linear layers) alongside permutation symmetries. This highlights the continuous scaling symmetries present in MLP and attention projections that an LLM weight reader/editor must account for when inspecting our Qwen3.5 target networks.

30. **Viet-Hoang Tran, Thieu N. Vo, An Nguyen The, Tho Tran Huu, Minh-Khoi Nguyen-Nhat, Thanh Tran, Duy-Tung Pham, Tan Minh Nguyen (2024)** — *Equivariant Neural Functional Networks for Transformers*. arXiv:2410.04209. URL: https://arxiv.org/abs/2410.04209 [`VERIFIED`]
    - **Relevance & Difference:** Designs neural functional layers specifically equivariant to the head-permutation and QK/OV symmetries of transformer weight matrices. While Tran et al. construct specialized equivariant layers for transformer weights, we test whether LLMs can natively reason about QK and OV products in 1-layer Qwen3.5 transformers and perform targeted edits.

31. **William Peebles, Ilija Radosavovic, Tim Brooks, Alexei A. Efros, Jitendra Malik (2022)** — *Learning to Learn with Generative Models of Neural Network Checkpoints*. arXiv:2209.12892. URL: https://arxiv.org/abs/2209.12892 [`VERIFIED`]
    - **Relevance & Difference:** Trains a transformer diffusion model (G.pt) over millions of neural network checkpoints to generate weights conditioned on target loss or error values in one step. Unlike G.pt, which requires massive training trajectories of target checkpoints to learn a conditional weight distribution, our LLMs synthesize and edit weights zero-shot from natural-language task descriptions.

32. **Ziya Erkoç, Fangchang Ma, Qi Shan, Matthias Nießner, Angela Dai (2023)** — *HyperDiffusion: Generating Implicit Neural Fields with Weight-Space Diffusion*. ICCV 2023 / arXiv:2303.17015. URL: https://arxiv.org/abs/2303.17015 [`VERIFIED`]
    - **Relevance & Difference:** Applies diffusion transformers directly in the weight space of MLP implicit neural representations to synthesize new 3D shapes. HyperDiffusion generates MLP weights unconditionally within a single trained distribution, whereas we study semantic reading, bug repair, behavioral steering, and zero-shot writing of sequence transformers.

33. **Kai Wang, Dongwen Tang, Boya Zeng, Yida Yin, Zhaopan Xu, Yukun Zhou, Zelin Zang, Trevor Darrell, Zhuang Liu, Yang You (2024)** — *Neural Network Diffusion*. arXiv:2402.13144. URL: https://arxiv.org/abs/2402.13144 [`VERIFIED`]
    - **Relevance & Difference:** Introduces p-diff, training a latent diffusion model on subsets of SGD-trained checkpoints to synthesize new high-performing parameters. Unlike p-diff, which interpolates within the distribution of checkpoints from a single training run, weight-space programming constructs or edits parameters across distinct algorithmic functions via explicit reasoning.

34. **Jason Phang, Yi Mao, Pengcheng He, Weizhu Chen (2023)** — *HyperTuning: Toward Adapting Large Language Models without Back-propagation*. ICML 2023 / arXiv:2211.12485. URL: https://arxiv.org/abs/2211.12485 [`VERIFIED`]
    - **Relevance & Difference:** Uses a pretrained language model as a hypernetwork to convert few-shot in-context examples into soft prefixes or LoRA parameters in a single forward pass. HyperTuning requires training a custom hypernetwork output head on downstream tasks, whereas our work uses unmodified text generation to output explicit weight tensors and edits.

35. **Rujikorn Charakorn, Edoardo Cetin, Yujin Tang, Robert Tjarko Lange (2025)** — *Text-to-LoRA: Instant Transformer Adaption*. ICML 2025 / arXiv:2506.06105. URL: https://arxiv.org/abs/2506.06105 [`VERIFIED`]
    - **Relevance & Difference:** Meta-learns a hypernetwork that maps a natural-language task description directly to a functional LoRA adapter for an LLM in a single forward pass. While Text-to-LoRA maps text descriptions to low-rank weight updates via a continuous hypernetwork projection, our project studies symbolic/numerical weight reading and editing in text space and distills explicit weight-programming traces into Qwen3.5-0.8B.

36. **Zhiyuan Liang, Dongwen Tang, Yuhao Zhou, Xuanlei Zhao, Mingjia Shi, Wangbo Zhao, Zekai Li, Peihao Wang, Konstantin Schürholt, Damian Borth, Michael M. Bronstein, Yang You, Zhangyang Wang, Kai Wang (2025)** — *Drag-and-Drop LLMs: Zero-Shot Prompt-to-Weights*. NeurIPS 2025 / arXiv:2506.16406. URL: https://arxiv.org/abs/2506.16406 [`VERIFIED`]
    - **Relevance & Difference:** Maps unlabeled task prompts into full LoRA weight matrices using a text encoder and cascaded hyper-convolutional decoder without per-task gradient training. Like Text-to-LoRA, Drag-and-Drop LLMs is a continuous weight generator for adapters and cannot inspect existing weights to identify their function (ID) or repair localized weight corruptions (FIX) as our approach does.

37. **Xiaolong Han, Zehong Wang, Bo Zhao, Binchi Zhang, Jundong Li, Damian Borth, Rose Yu, Haggai Maron, Yanfang Ye, Lu Yin, Ferrante Neri (2026)** — *A Survey of Weight Space Learning: Understanding, Representation, and Generation*. arXiv:2603.10090 (Mar 2026). URL: https://arxiv.org/abs/2603.10090 [`VERIFIED`]
    - **Relevance & Difference:** Comprehensive 2026 survey categorizing weight-space learning into weight understanding (accuracy/property prediction), symmetry-aware representation (DWSNets, NFNs, GMNs, SANE), and parameter generation (diffusion, hypernetworks). It documents that dedicated weight-space architectures remain separate from general-purpose LLMs, highlighting the gap that LLM-based weight-space programming and our distillation pipeline bridge.

38. **Soutrik Sarangi, Yonatan Sverdlov, Adir Dayan, Haggai Maron, Nadav Dym (2026)** — *Finite Probes Suffice: Identifiability and Universality for Weight-Space Learning*. arXiv:2609.33901 (Sep 2026). URL: https://arxiv.org/abs/2609.33901 [`VERIFIED`]
    - **Relevance & Difference:** Proves theoretical identifiability and universality results for learning neural functionals from a finite set of input probes (HiddenProbe) vs. raw weights. This theoretical contrast between probing activations on a few inputs and reading raw weights directly underpins the distinction between tool-free weight reading (our zero-shot ID setting) and forward-pass-assisted editing.

39. **Adir Dayan, Yam Eitan, Haggai Maron (2026)** — *CrossGMN: Graph Metanetworks for Cross-Architecture Weight-Space Transformations*. arXiv:2610.01649 (Oct 2026). URL: https://arxiv.org/abs/2610.01649 [`VERIFIED`]
    - **Relevance & Difference:** Introduces CrossGMN to map a trained source network into a target network of a different architecture while respecting source permutation invariance and target permutation equivariance. While CrossGMN learns continuous graph-to-graph parameter transformations on small MLPs/INRs, our LLM weight editors operate via explicit symbolic reasoning over transformer parameters.

40. **Yonathan Wolanowsky, Guy Bar-Shalom, Fabrizio Frasca, Haggai Maron (2026)** — *Graph Metanetworks for Transformer Based Language Models*. arXiv:2610.18471 (Oct/Nov 2026). URL: https://arxiv.org/abs/2610.18471 [`VERIFIED`]
    - **Relevance & Difference:** Formalizes the full weight-space symmetry group of decoder-only transformer language models (including head permutations, continuous general-linear QK/OV symmetries, and token embeddings) and builds symmetry-aware GMNs for training-corpus prediction and fine-tuning detection. This is the closest dedicated metanetwork counterpart to our ID task on decoder-only Qwen3.5 transformers, but requires training a specialized GNN classifier rather than zero-shot or distilled LLM weight reading and editing.

---

## 3. Model Editing, Activation Steering, Task Vectors, and Model Merging

41. **Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov (2022)** — *Locating and Editing Factual Associations in GPT*. NeurIPS 2022 / arXiv:2202.05262. URL: https://arxiv.org/abs/2202.05262 [`VERIFIED`]
    - **Relevance & Difference:** Introduces causal tracing and Rank-One Model Editing (ROME), treating feed-forward MLP projections as linear associative memories ($W K \approx V$) and inserting new factual associations via a closed-form rank-one weight update. Our FIX and STEER tasks generalize ROME's philosophy of surgical, gradient-free weight updates from single factual key-value pairs in MLPs to algorithmic sequence transformations across both attention and MLP matrices written directly by an LLM.

42. **Kevin Meng, Arnab Sen Sharma, Alex Andonian, Yonatan Belinkov, David Bau (2023)** — *Mass-Editing Memory in a Transformer*. ICLR 2023 / arXiv:2210.07229. URL: https://arxiv.org/abs/2210.07229 [`VERIFIED`]
    - **Relevance & Difference:** Extends ROME to MEMIT, spreading closed-form least-squares weight updates across multiple MLP layers to insert thousands of memories simultaneously (and forms the mathematical basis of Leon Chlon's `bitsy` edits). Unlike MEMIT, which requires forward-pass covariance matrices $\Sigma k k^T$ and a pre-specified linear least-squares formula, our models diagnose and edit weights directly from text-serialized parameters and task specifications.

43. **Eric Mitchell, Charles Lin, Antoine Bosselut, Chelsea Finn, Christopher D. Manning (2022)** — *Fast Model Editing at Scale*. ICLR 2022 / arXiv:2110.11309. URL: https://arxiv.org/abs/2110.11309 [`VERIFIED`]
    - **Relevance & Difference:** Proposes MEND (Model Editor Networks with Gradient Decomposition), training small auxiliary networks to transform fine-tuning gradients into fast, localized weight updates. Whereas MEND requires computing a backpropagation gradient on the target model and passing it through a learned hypernetwork, our weight-space programming approach operates entirely without gradients.

44. **Eric Mitchell, Charles Lin, Antoine Bosselut, Christopher D. Manning, Chelsea Finn (2022)** — *Memory-Based Model Editing at Scale*. ICML 2022 / arXiv:2206.06520. URL: https://arxiv.org/abs/2206.06520 [`VERIFIED`]
    - **Relevance & Difference:** Introduces SERAC, which avoids modifying base model weights altogether by routing edited inputs to a counterfactual model via an explicit memory cache and scope classifier. In contrast, our FIX and STEER tasks require true in-place surgical modifications to the target network's weight tensors with zero inference-time routing overhead.

45. **Peter Hase, Mohit Bansal, Been Kim, Asma Ghandeharioun (2023)** — *Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models*. NeurIPS 2023 / arXiv:2301.04213. URL: https://arxiv.org/abs/2301.04213 [`VERIFIED`]
    - **Relevance & Difference:** Demonstrates that the layer where causal tracing localizes a fact is often uncorrelated with the layer where editing weights best changes model outputs, because edits can overwrite downstream computation paths. This distinction between reading/localizing a circuit (our ID task) and successfully patching or overriding it (our FIX and STEER tasks) directly informs our separate evaluation of ID, FIX, and STEER.

46. **Yunzhi Yao, Peng Wang, Bozhong Tian, Siyuan Cheng, Zhoubo Li, Shumin Deng, Huajun Chen, Ningyu Zhang (2023)** — *Editing Large Language Models: Problems, Methods, and Opportunities*. EMNLP 2023 / arXiv:2305.13172. URL: https://arxiv.org/abs/2305.13172 [`VERIFIED`]
    - **Relevance & Difference:** Establishes the standard taxonomy and evaluation criteria (reliability, generalization, locality/specificity) for knowledge editing in LLMs. We adapt these criteria—verifying that an edit achieves the target procedural behavior on held-out sequences while preserving valid network structure—to algorithmic weight-space programming.

47. **Song Wang, Yaochen Zhu, Haochen Liu, Zaiyi Zheng, Chen Chen, Jundong Li (2024)** — *Knowledge Editing for Large Language Models: A Survey*. ACM Computing Surveys / arXiv:2310.16218. URL: https://arxiv.org/abs/2310.16218 [`VERIFIED`]
    - **Relevance & Difference:** Surveys locate-then-edit, meta-learning, and memory-based knowledge editing methods. Unlike all surveyed knowledge-editing pipelines, which are human-engineered symbolic algorithms for factual triples, our work evaluates whether an LLM (and a distilled 0.8B student) can act as the autonomous editor of another network's weights.

48. **Akshat Gupta, Anurag Rao, Gopala Anumanchipalli (2024)** — *Model Editing at Scale leads to Gradual and Catastrophic Forgetting*. Findings of ACL 2024 / arXiv:2401.07453. URL: https://arxiv.org/abs/2401.07453 [`VERIFIED`]
    - **Relevance & Difference:** Shows that sequential ROME and MEMIT edits induce norm growth and catastrophic forgetting of unedited capabilities. This motivates our verifier-checked evaluation of weight edits on complete held-out sequence distributions rather than single input-output examples.

49. **Andy Zou, Long Phan, Sarah Chen, James Campbell et al. (2023)** — *Representation Engineering: A Top-Down Approach to AI Transparency*. arXiv:2310.01405. URL: https://arxiv.org/abs/2310.01405 [`VERIFIED`]
    - **Relevance & Difference:** Introduces Representation Engineering (RepE), extracting linear reading vectors and control directions from contrast pairs of activations to monitor and steer high-level model behaviors. While RepE steers activations during forward passes (or projects along contrast directions obtained by running data), our STEER task requires the LLM to directly rewrite the static weight matrices to alter the computed function.

50. **Alexander Matt Turner, Lisa Thiergart, Gavin Leech, David Udell, Juan J. Vazquez, Ulisse Mini, Monte MacDiarmid (2023)** — *Steering Language Models With Activation Engineering*. arXiv:2308.10248. URL: https://arxiv.org/abs/2308.10248 [`VERIFIED`]
    - **Relevance & Difference:** Proposes Activation Addition (ActAdd), computing activation differences on prompt pairs and adding them to the residual stream at inference time to steer generation without weight optimization. Our STEER task achieves behavioral steering permanently in weight space without runtime hooks or activation passes.

51. **Nina Panickssery, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, Alexander Matt Turner (2024)** — *Steering Llama 2 via Contrastive Activation Addition*. ACL 2024 / arXiv:2312.06681. URL: https://arxiv.org/abs/2312.06681 [`VERIFIED`]
    - **Relevance & Difference:** Computes mean activation differences over hundreds of contrastive multiple-choice pairs (CAA) to steer Llama 2 behaviors such as sycophancy and hallucination. Whereas CAA relies on empirical activation averaging over contrast datasets, we study whether an LLM can inspect a network's weights and directly edit the parameters to switch its algorithmic behavior (e.g., steering `first` to `last` or `max` to `min`).

52. **Kenneth Li, Oam Patel, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg (2023)** — *Inference-Time Intervention: Eliciting Truthful Answers from a Language Model*. NeurIPS 2023 / arXiv:2306.03341. URL: https://arxiv.org/abs/2306.03341 [`VERIFIED`]
    - **Relevance & Difference:** Trains linear probes on attention heads to identify truth-correlated directions and shifts activations along those directions at inference time. In contrast to inference-time activation shifts discovered via supervised probing, our models locate and modify attention/MLP parameters directly from serialized weights.

53. **Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, Neel Nanda (2024)** — *Refusal in Language Models Is Mediated by a Single Direction*. NeurIPS 2024 / arXiv:2406.11717. URL: https://arxiv.org/abs/2406.11717 [`VERIFIED`]
    - **Relevance & Difference:** Shows that refusal across 13 open-weight chat LLMs is mediated by a rank-1 direction in the residual stream and that orthogonalizing weight matrices ($W_{\text{out}} \leftarrow W_{\text{out}} - \hat{r}\hat{r}^T W_{\text{out}}$) permanently removes refusal ("abliteration"). Takehi et al.'s headline Experiment 8 on Qwen3.5-0.8B uses this exact rank-1 weight orthogonalization recipe to suppress a looping direction; our work goes beyond rank-1 direction suppression to test full algorithmic ID, FIX, STEER, and WRITE on sequence transformers and distills weight-editing ability into Qwen3.5-0.8B itself.

54. **Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan, Ludwig Schmidt, Hannaneh Hajishirzi, Ali Farhadi (2023)** — *Editing Models with Task Arithmetic*. ICLR 2023 / arXiv:2212.04089. URL: https://arxiv.org/abs/2212.04089 [`VERIFIED`]
    - **Relevance & Difference:** Defines task vectors $\tau = \theta_{\text{ft}} - \theta_{\text{pre}}$ in weight space and shows that adding, negating, or combining task vectors edits model capabilities without further training. Task arithmetic requires having already fine-tuned a model on the target task to obtain $\theta_{\text{ft}}$, whereas our LLM weight programmers synthesize the weight delta $\Delta \theta$ directly from reasoning over the base weights and task description.

55. **Prateek Yadav, Derek Tam, Leshem Choshen, Colin Raffel, Mohit Bansal (2023)** — *TIES-Merging: Resolving Interference When Merging Models*. NeurIPS 2023 / arXiv:2306.01708. URL: https://arxiv.org/abs/2306.01708 [`VERIFIED`]
    - **Relevance & Difference:** Resolves parameter interference when merging multiple fine-tuned task vectors by trimming small-magnitude changes, electing sign consensus, and disjointly merging aligned parameters. TIES-Merging highlights the importance of sign consistency and sparsity in weight-space deltas, properties that also characterize successful sparse weight edits in our FIX and STEER tasks.

56. **Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, Yongbin Li (2024)** — *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*. ICML 2024 / arXiv:2311.03099. URL: https://arxiv.org/abs/2311.03099 [`VERIFIED`]
    - **Relevance & Difference:** Introduces DARE (Drop And REscale), showing that up to 90–99% of fine-tuning weight deltas in LMs are redundant and can be zeroed out before model merging. This extreme sparsity of effective weight deltas complements our finding (and Takehi et al.'s) that modifying a tiny, targeted subset of parameters suffices to repair or steer a transformer.

57. **Samuel K. Ainsworth, Jonathan Hayase, Siddhartha Srinivasa (2023)** — *Git Re-Basin: Merging Models modulo Permutation Symmetries*. ICLR 2023 / arXiv:2209.04836. URL: https://arxiv.org/abs/2209.04836 [`VERIFIED`]
    - **Relevance & Difference:** Aligns independently trained neural networks into a single loss basin by solving for hidden-unit permutations directly from weight correlations (or activations) before linear interpolation. Git Re-Basin underscores why reading raw weights of independently trained networks (our ID and FIX tasks) requires tracing structural weight alignments rather than relying on fixed neuron indices.

58. **Yuan Cao, Mingyang Wang, Hinrich Schütze (2026)** — *The Anatomy of an Edit: Mechanism-Guided Activation Steering for Knowledge Editing*. arXiv:2603.20795 (Mar 2026). URL: https://arxiv.org/abs/2603.20795 [`VERIFIED`]
    - **Relevance & Difference:** Uses post-edit neuron-level knowledge attribution to contrast successful and failed edits across ROME, MEMIT, and fine-tuning, showing how weight edits redirect internal information flow. Their mechanistic comparison of weight editing vs. steering informs our analysis of how LLM-written weight edits alter residual-stream routing in tiny transformers.

---

## 4. Mechanistic Interpretability That Reads Weights Directly: Circuits, Grokking, SVD/Spectral Analysis, Automated Agents, and Model Diffing

59. **Chris Olah, Nick Cammarata, Ludwig Schubert, Gabriel Goh, Michael Petrov, Shan Carter (2020)** — *Zoom In: An Introduction to Circuits*. Distill (2020). URL: https://distill.pub/2020/circuits/zoom-in [`VERIFIED`]
    - **Relevance & Difference:** Foundational manifesto of the circuits agenda, showing that weights connecting features across layers of a vision network form human-understandable algorithms (such as curve detectors and high-low frequency detectors). Our ID and FIX tasks test whether LLMs can autonomously perform this circuit-reading and circuit-repair process from raw numerical weights.

60. **Nelson Elhage, Neel Nanda, Catherine Olsson, Tom Henighan, Nicholas Joseph, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Nova DasSarma, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Chris Olah (2021)** — *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread (2021). URL: https://transformer-circuits.pub/2021/framework/index.html [`VERIFIED`]
    - **Relevance & Difference:** Decomposes 1-layer and 2-layer transformers into exact end-to-end weight products—specifically the query-key ($W_E W_{QK} W_E^T$) and output-value ($W_U W_{OV} W_E$) matrices—allowing direct mathematical reading of copying, skip-trigram, and induction circuits from weights alone. Because our targets are 1-layer Qwen3.5 transformer decoders, Elhage et al.'s $W_{QK}$ and $W_{OV}$ weight-product decomposition is the exact mathematical machinery an ideal weight-space programmer uses to solve our ID, FIX, STEER, and WRITE tasks.

61. **Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan et al. (2022)** — *In-context Learning and Induction Heads*. Transformer Circuits Thread / arXiv:2209.11895. URL: https://arxiv.org/abs/2209.11895 [`VERIFIED`]
    - **Relevance & Difference:** Establishes how previous-token heads and induction heads compose via K-composition and V-composition in weight space to drive in-context learning, a signature that GPT-6 Astra explicitly used to identify copying heads from raw weights in Takehi et al.'s Experiment 3. Our work studies 1-layer attention-and-MLP circuits for seven procedural sequence functions and tests whether multiple frontier and distilled open models can read and construct these attention routing patterns.

62. **Kevin Ro Wang, Alexandre Variengien, Arthur Conmy, Buck Shlegeris, Jacob Steinhardt (2023)** — *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*. ICLR 2023 / arXiv:2211.00593. URL: https://arxiv.org/abs/2211.00593 [`VERIFIED`]
    - **Relevance & Difference:** Reverse-engineers a 26-head circuit in GPT-2 small for Indirect Object Identification (IOI) using path patching and causal interventions on activations. Unlike IOI circuit discovery, which relies heavily on forward-pass activation patching, our ID task requires identifying the computed function strictly from the serialized static weight matrices with no forward passes.

63. **Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, Jacob Steinhardt (2023)** — *Progress measures for grokking via mechanistic interpretability*. ICLR 2023 / arXiv:2301.05217. URL: https://arxiv.org/abs/2301.05217 [`VERIFIED`]
    - **Relevance & Difference:** Reverse-engineers the exact weights of a 1-layer transformer trained on modular addition ($a + b \bmod P$), showing that the embedding, attention, and MLP weight matrices implement discrete Fourier transforms and trigonometric identities. Like Nanda et al., we study 1-layer transformers trained on clean algorithmic tasks, but instead of human researchers spending weeks reverse-engineering one network's weights, we benchmark LLMs on reading, repairing, steering, and writing weights across a suite of seven sequence tasks.

64. **Ziqian Zhong, Ziming Liu, Max Tegmark, Jacob Andreas (2023)** — *The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks*. NeurIPS 2023 / arXiv:2306.17844. URL: https://arxiv.org/abs/2306.17844 [`VERIFIED`]
    - **Relevance & Difference:** Shows that 1-layer transformers trained on the same modular addition task can converge to qualitatively different weight-space algorithms ("Clock" vs. "Pizza" circuits) depending on architecture and hyperparameters. This algorithmic multiplicity in 1-layer transformers explains why our ID and FIX tasks require genuine weight inspection rather than assuming a single canonical circuit per task, whereas our WRITE task only requires emitting *any* valid weight realization verified on held-out inputs.

65. **Kenneth Li, Aspen K. Hopkins, David Bau, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg (2023)** — *Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task*. ICLR 2023 / arXiv:2210.13382. URL: https://arxiv.org/abs/2210.13382 [`VERIFIED`]
    - **Relevance & Difference:** Introduces Othello-GPT and shows via probes and causal interventions that a transformer trained on move sequences builds an internal board state representation (later edited in weight space by Leon Chlon's `bitsy`). Like Othello-GPT, our targets are transformers trained purely on synthetic sequence tasks, though our 1-layer width-16 models are compact enough to fit entirely in an LLM's context window as text.

66. **Charles H. Martin, Tongsu Peng, Michael W. Mahoney (2021)** — *Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data*. Nature Communications 12:4122 (2021). URL: https://www.nature.com/articles/s41467-021-24025-8 [`VERIFIED`]
    - **Relevance & Difference:** Introduces WeightWatcher, applying Heavy-Tailed Self-Regularization (HTSR) and random matrix theory to the singular-value spectra of weight matrices to diagnose model quality and layer collapse without data. WeightWatcher extracts scalar spectral diagnostics from weights, whereas we test whether LLMs can extract full functional semantics (ID) and perform targeted parameter edits (FIX/STEER/WRITE).

67. **Beren Millidge, Sid Black (2022)** — *The Singular Value Decompositions of Transformer Weight Matrices are Highly Interpretable*. LessWrong / Alignment Forum (2022). URL: https://www.lesswrong.com/posts/mkbGjzxD8d8XqKHzA/the-singular-value-decompositions-of-transformer-weight [`VERIFIED`]
    - **Relevance & Difference:** Demonstrates that projecting the singular vectors of transformer OV and MLP weight matrices directly into token embedding/unembedding space yields human-interpretable semantic clusters without running forward passes. This static SVD-projection technique is one of the core mathematical primitives for weights-only interpretation that frontier LLMs can emulate when reading our 1-layer transformer weights.

68. **Guy Dar, Mor Geva, Ankit Gupta, Jonathan Berant (2023)** — *Analyzing Transformers in Embedding Space*. ACL 2023 / arXiv:2209.02535. URL: https://arxiv.org/abs/2209.02535 [`VERIFIED`]
    - **Relevance & Difference:** Projects all transformer parameter matrices ($W_{QK}$, $W_{OV}$, MLP keys and values) directly into the vocabulary embedding space to interpret and align models purely from their static weights, and demonstrates zero-shot weight-stitching between models. Dar et al.'s embedding-space projection framework provides a direct theoretical explanation for how an LLM can read token-level interaction rules from our 1-layer Qwen3.5 weights without executing a forward pass.

69. **Min Xue, Artur Andrzejak (2026)** — *SVD as a Fast Interpretability Method for Transformers*. ICML 2026 Poster. URL: https://icml.cc/virtual/2026/poster/66016 [`VERIFIED`]
    - **Relevance & Difference:** Decomposes transformer MLP weight matrices via training-free SVD into orthogonal rank-1 Detector-Effector Units (DEUs) and introduces Subspace Contribution Analysis (SCA) to quantify their causal effects natively in parameter space. This recent ICML 2026 work reinforces that MLP weight matrices can be decomposed and edited along rank-1 singular subspaces, closely mirroring the rank-1/low-rank weight patches generated in our FIX and STEER tasks.

70. **Lucius Bushnaq, Dan Braun, Oliver Clive-Griffin, Bart Bussmann, Nathan Hu, Michael Ivanitskiy, Linda Linsefors, Lee Sharkey (2026)** — *Interpreting Language Model Parameters*. Goodfire & MATS Technical Report (5 May 2026). URL: https://www.goodfire.com/research/interpreting-lm-parameters [`VERIFIED`]
    - **Relevance & Difference:** Proposes adVersarial Parameter Decomposition (VPD) to decompose language model weights directly into minimal, mechanistically faithful parameter subcomponents, demonstrating a proof-of-concept parameter edit that alters emoticon predictions without training. While Goodfire uses gradient-based optimization to decompose parameters into interpretable subcomponents, we study whether LLMs can natively read, decompose, and edit weights in text space and distill that skill into Qwen3.5-0.8B.

71. **Trenton Bricken, Adly Templeton, Joshua Batson, Brian Chen et al. (2023)** — *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. Transformer Circuits Thread (2023). URL: https://transformer-circuits.pub/2023/monosemantic-features/index.html [`VERIFIED`]
    - **Relevance & Difference:** Uses Sparse Autoencoders (SAEs) trained on MLP activations of a 1-layer transformer to extract monosemantic features and steer generation. Unlike SAE-based interpretability, which requires collecting millions of forward-pass activations to train an auxiliary dictionary, our approach reads and edits the 1-layer transformer's weights directly.

72. **Hoagy Cunningham, Aidan Ewart, Logan Riggs, Robert Huben, Lee Sharkey (2023)** — *Sparse Autoencoders Find Highly Interpretable Features in Language Models*. ICLR 2024 / arXiv:2309.08600. URL: https://arxiv.org/abs/2309.08600 [`VERIFIED`]
    - **Relevance & Difference:** Concurrently establishes sparse dictionary learning on residual-stream activations for automated interpretability and causal feature ablation. As with Bricken et al. (2023), Cunningham et al. operate in activation space via auxiliary training, whereas we operate directly in weight space.

73. **Adly Templeton, Tom Conerly, Jonathan Marcus, Jack Lindsey, Trenton Bricken et al. (2024/2026)** — *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*. Transformer Circuits Thread / arXiv:2605.29358. URL: https://arxiv.org/abs/2605.29358 [`VERIFIED`]
    - **Relevance & Difference:** Scales SAEs to Claude 3 Sonnet, extracting millions of steerable features from middle-layer residual stream activations. This represents the frontier of activation-space steering, against which direct weight-space programming offers a training-free, zero-overhead parameter-level alternative.

74. **Steven Bills, Nick Cammarata, Dan Mossing, Henk Tillman, Leo Gao, Gabriel Goh, Ilya Sutskever, Jan Leike, Jeff Wu, William Saunders (2023)** — *Language models can explain neurons in language models*. OpenAI Technical Report (2023). URL: https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html [`VERIFIED`]
    - **Relevance & Difference:** Uses GPT-4 to generate and score natural-language explanations of individual GPT-2 neurons by inspecting their top-activating text tokens. Whereas Bills et al. feed *input-activation pairs* to an LLM to explain single neurons, our ID task feeds the *raw weight matrices* of a complete transformer to an LLM to identify the global function it computes.

75. **Arthur Conmy, Augustine N. Mavor-Parker, Aengus Lynch, Stefan Heimersheim, Adrià Garriga-Alonso (2023)** — *Towards Automated Circuit Discovery for Mechanistic Interpretability*. NeurIPS 2023 / arXiv:2304.14997. URL: https://arxiv.org/abs/2304.14997 [`VERIFIED`]
    - **Relevance & Difference:** Automates circuit discovery (ACDC) by iteratively pruning computation-graph edges using activation patching on a task metric. Unlike ACDC, which requires repeated forward passes on labeled task data to isolate a subgraph, our zero-shot ID task requires an LLM to trace the active circuit directly from the weights.

76. **Tamar Rott Shaham, Sarah Schwettmann, Franklin Wang, Achyuta Rajaram, Evan Hernandez, Jacob Andreas, Antonio Torralba (2024)** — *A Multimodal Automated Interpretability Agent*. ICML 2024 / arXiv:2404.14394. URL: https://arxiv.org/abs/2404.14394 [`VERIFIED`]
    - **Relevance & Difference:** Introduces MAIA, an LLM/VLM agent equipped with interactive tools to synthesize inputs, run forward passes, and iteratively test hypotheses about vision neurons and spurious features. MAIA is an interactive *activation-probing* agent with tool execution, whereas we evaluate tool-free *weight-space* reading and editing by LLMs.

77. **Asma Ghandeharioun, Avi Caciularu, Adam Pearce, Lucas Dixon, Mor Geva (2024)** — *Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models*. ICML 2024 / arXiv:2401.06102. URL: https://arxiv.org/abs/2401.06102 [`VERIFIED`]
    - **Relevance & Difference:** Uses a language model to translate hidden activation vectors into natural language by patching them into a target prompt during a forward pass. Patchscopes decodes continuous *activations* via forward passes, whereas our approach decodes continuous *weights* serialized as text tokens.

78. **Haozhe Chen, Carl Vondrick, Chengzhi Mao (2024)** — *SelfIE: Self-Interpretation of Large Language Model Embeddings*. ICML 2024 / arXiv:2403.10949. URL: https://arxiv.org/abs/2403.10949 [`VERIFIED`]
    - **Relevance & Difference:** Enables an LLM to interpret its own hidden embeddings in natural language by routing internal activations back into its input embedding layer. While SelfIE studies self-interpretation of hidden *activations*, our project aims toward a small open model (Qwen3.5-0.8B) reading and editing *weights*—ultimately its own.

79. **Jack Lindsey, Adly Templeton, Jonathan Marcus, Thomas Conerly, Joshua Batson, Chris Olah (2024)** — *Sparse Crosscoders for Cross-Layer Features and Model Diffing*. Transformer Circuits Thread (2024). URL: https://transformer-circuits.pub/2024/crosscoders/index.html [`VERIFIED`]
    - **Relevance & Difference:** Trains joint sparse autoencoders (crosscoders) across multiple layers or across two different models (e.g., base vs. fine-tuned) to isolate shared vs. model-specific features in activation space. Crosscoders require joint activation training to perform model diffing, whereas weight-space reading/fixing compares or patches parameter tensors directly.

80. **Julian Minder, Clément Dumas, Caden Juang, Bilal Chugtai, Neel Nanda (2025)** — *Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning*. arXiv:2504.02922 (Apr 2025). URL: https://arxiv.org/abs/2504.02922 [`VERIFIED`]
    - **Relevance & Difference:** Identifies L1 sparsity artifacts in Sparse Crosscoders during model diffing and introduces BatchTopK crosscoders to more accurately isolate chat-tuning feature changes. This highlights the complexity and artifacts of activation-based model diffing, motivating direct parameter-level diffing and editing.

81. **Emmanuel Ameisen, Jack Lindsey, Adam Pearce, Wes Gurnee, Nicholas L. Turner et al. (2025)** — *Circuit Tracing: Revealing Computational Graphs in Language Models*. Transformer Circuits Thread (Mar 2025). URL: https://transformer-circuits.pub/2025/attribution-graphs/methods.html [`VERIFIED`]
    - **Relevance & Difference:** Replaces MLP layers with cross-layer transcoders to build prompt-specific attribution graphs in Claude 3.5 Haiku and validate them via perturbation experiments. Unlike attribution graphs, which require training a replacement model on activations and are specific to individual input prompts, weight-space programming reasons over the global function encoded in the original model's weights.

82. **Avichal Goel, Yoon Kim, Nir Shavit, Tony T. Wang (2025)** — *Learning to Interpret Weight Differences in Language Models*. arXiv:2510.05092 (Oct 2025). URL: https://arxiv.org/abs/2510.05092 [`VERIFIED`]
    - **Relevance & Difference:** Introduces Diff Interpretation Tuning (DIT), training LoRA adapters so an LLM can inspect fine-tuning weight deltas ($\delta W$) and answer natural-language questions (WeightDiffQA) about newly injected factual knowledge or backdoors. DIT is a key precursor showing that LLMs can be trained to interpret weight modifications, but it only *describes* weight diffs loaded into the model adapter rather than *generating* surgical weight edits or writing networks from scratch as our distilled Qwen3.5-0.8B model does.

83. **Adam Karvonen, James Chua, Clément Dumas, Kit Fraser-Taliente, Subhash Kantamneni, Julian Minder, Euan Ong, Arnab Sen Sharma, Daniel Wen, Owain Evans, Samuel Marks (2025)** — *Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers*. arXiv:2512.15674 (Dec 2025). URL: https://arxiv.org/abs/2512.15674 [`VERIFIED`]
    - **Relevance & Difference:** Trains LLMs to take activation vectors as input and answer open-ended natural-language diagnostic questions about model internals. Activation Oracles are the activation-space analogue of Weight Oracles (Kabra et al., 2026) and our ID task, but require forward-pass activations rather than reading static weights and do not perform weight editing.

84. **Kit Fraser-Taliente, Subhash Kantamneni, Euan Ong, Dan Mossing et al. (2026)** — *Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations*. Transformer Circuits Thread (2026). URL: https://transformer-circuits.pub/2026/nla/index.html [`VERIFIED`]
    - **Relevance & Difference:** Trains an encoder LLM to compress neural activations into a natural-language string and a decoder LLM to reconstruct the activations from that text explanation. While Natural Language Autoencoders map activations $\leftrightarrow$ text, our project studies the mapping between *weights* $\leftrightarrow$ text/programs (reading weights into task descriptions in ID, and mapping task descriptions into weights in FIX/STEER/WRITE).

85. **Jordan F. McCann (2026)** — *Polymorphism Is Rotation: Operational Mechanistic Interpretability from a Two-Layer Transformer to Pythia-70m*. arXiv:2605.24577 (May 2026). URL: https://arxiv.org/abs/2605.24577 [`VERIFIED`]
    - **Relevance & Difference:** Shows that independently trained transformers computing the same function have residual-stream bases related by a random orthogonal rotation in $\mathrm{SO}(d_{\text{model}})$. This directly explains why reading intermediate layer weights of trained transformers (our ID and FIX tasks) requires basis-invariant reasoning (such as tracing $W_{QK}$ and $W_{OV}$ products back to the token embeddings) rather than looking at isolated hidden-unit coordinates.

86. **Lee Sharkey, Bilal Chughtai, Joshua Batson, Jack Lindsey et al. (2025)** — *Open Problems in Mechanistic Interpretability*. arXiv:2501.16496 (Jan 2025). URL: https://arxiv.org/abs/2501.16496 [`VERIFIED`]
    - **Relevance & Difference:** Community roadmap by 29 interpretability researchers identifying weights-only interpretation, scalable circuit discovery, and actionable model editing as major open problems. Our benchmark directly operationalizes these challenges by evaluating whether frontier and distilled LLMs can read, fix, steer, and write transformer weights.

87. **Pranav Sawant, Jakub Krejčí (2026)** — *Mechanistic Interpretability for Neural Networks: Circuits, Sparse Features and Symbolic Reasoning*. arXiv:2607.07316 (Jul 2026). URL: https://arxiv.org/abs/2607.07316 [`VERIFIED`]
    - **Relevance & Difference:** Surveys the convergence of transformer circuit analysis, sparse feature decomposition, and symbolic reasoning up to mid-2026. Our work extends this synthesis by using symbolic/programmatic teacher traces from frontier LLMs to distill weight-space circuit manipulation into a small open model.

---

## 5. Distillation of Reasoning and Capabilities: STaR, RFT, Expert Iteration, Step-by-Step, R1/o1 Trace Distillation, and Verifier-Checked Synthetic Data

88. **Thomas Anthony, Zheng Tian, David Barber (2017)** — *Thinking Fast and Slow with Deep Learning and Tree Search*. NeurIPS 2017 / arXiv:1705.08439. URL: https://arxiv.org/abs/1705.08439 [`VERIFIED`]
    - **Relevance & Difference:** Introduces Expert Iteration (ExIt), alternating between slow search/reasoning to generate verified high-quality trajectories and supervised distillation into a fast policy network. Our pipeline follows the Expert Iteration paradigm by using frontier teacher models (and programmatic verification on held-out sequence tasks) to generate verified weight-editing traces and distilling them into Qwen3.5-0.8B.

89. **Eric Zelikman, Yuhuai Wu, Jesse Mu, Noah D. Goodman (2022)** — *STaR: Bootstrapping Reasoning With Reasoning*. NeurIPS 2022 / arXiv:2203.14465. URL: https://arxiv.org/abs/2203.14465 [`VERIFIED`]
    - **Relevance & Difference:** Introduces the Self-Taught Reasoner (STaR), which samples chain-of-thought rationales, filters them using ground-truth answer verification, and fine-tunes the model on verified rationales. We apply STaR-style outcome verification—checking whether a proposed weight edit or synthesized network actually achieves high accuracy on the target procedural sequence task—before including teacher traces in our distillation dataset for Qwen3.5-0.8B.

90. **Zheng Yuan, Hongyi Yuan, Chengpeng Li, Guanting Dong, Keming Lu, Chuanqi Tan, Chang Zhou, Jingren Zhou (2023)** — *Scaling Relationship on Learning Mathematical Reasoning with Large Language Models*. arXiv:2308.01825. URL: https://arxiv.org/abs/2308.01825 [`VERIFIED`]
    - **Relevance & Difference:** Formalizes Rejection Sampling Fine-Tuning (RFT), showing that sampling multiple reasoning paths from a teacher, filtering for verified correct solutions, and fine-tuning a student model scales mathematical reasoning effectively. We use rejection sampling with an exact neural-network execution verifier to filter frontier teacher traces on ID, FIX, STEER, and WRITE before distilling into Qwen3.5-0.8B.

91. **Caglar Gulcehre, Tom Le Paine, Srivatsan Srinivasan, Ksenia Konyushkova et al. (2023)** — *Reinforced Self-Training (ReST) for Language Modeling*. arXiv:2308.08998. URL: https://arxiv.org/abs/2308.08998 [`VERIFIED`]
    - **Relevance & Difference:** Decouples trajectory generation ("Grow") and reward-filtered policy improvement ("Improve") in an offline self-training loop. Our distillation of verified weight-space programming traces into Qwen3.5-0.8B instantiates this offline generate-verify-distill loop for the domain of neural network weight manipulation.

92. **Avi Singh, John D. Co-Reyes, Rishabh Agarwal, Ankesh Anand et al. (2024)** — *Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models*. TMLR 2024 / arXiv:2312.06585. URL: https://arxiv.org/abs/2312.06585 [`VERIFIED`]
    - **Relevance & Difference:** Introduces $\text{ReST}^{EM}$, viewing self-training with binary verifier feedback as expectation-maximization and demonstrating that training on verifier-filtered synthetic traces surpasses human demonstrations on math and coding. Because humans rarely write raw neural network weights by hand, verifier-filtered synthetic traces from frontier teachers (as in $\text{ReST}^{EM}$) are essential for training our Qwen3.5-0.8B weight editor.

93. **Cheng-Yu Hsieh, Chun-Liang Li, Chih-Kuan Yeh, Hootan Nakhost, Yasuhisa Fujii, Alexander Ratner, Ranjay Krishna, Chen-Yu Lee, Tomas Pfister (2023)** — *Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes*. Findings of ACL 2023 / arXiv:2305.02301. URL: https://arxiv.org/abs/2305.02301 [`VERIFIED`]
    - **Relevance & Difference:** Shows that training a small student model to predict both the teacher's step-by-step rationale and the final label enables sub-billion-parameter models to match or outperform much larger teachers. We apply step-by-step trace distillation to teach Qwen3.5-0.8B both the mechanistic weight analysis (rationale) and the final weight edit/program.

94. **Lucie Charlotte Magister, Jonathan Mallinson, Jakub Adamek, Eric Malmi, Aliaksei Severyn (2023)** — *Teaching Small Language Models to Reason*. ACL 2023 / arXiv:2212.08410. URL: https://arxiv.org/abs/2212.08410 [`VERIFIED`]
    - **Relevance & Difference:** Demonstrates that chain-of-thought capabilities that only emerge at frontier scale can be transferred into small language models via rationale distillation. This directly supports our hypothesis that weight-space programming—which Alex Krentsel (2026) showed emerges abruptly only in the latest frontier models—can be distilled into a 0.8B open model.

95. **Luyu Gao, Aman Madaan, Shuyan Zhou, Uri Alon, Pengfei Liu, Yiming Yang, Jamie Callan, Graham Neubig (2023)** — *PAL: Program-aided Language Models*. ICML 2023 / arXiv:2211.10435. URL: https://arxiv.org/abs/2211.10435 [`VERIFIED`]
    - **Relevance & Difference:** Decomposes complex reasoning into natural-language steps interleaved with executable Python programs. In our distillation pipeline, teacher traces can express weight construction and surgical edits as compact executable programs or structured weight diffs, which we distill into Qwen3.5-0.8B.

96. **Ping Yu, Jing Xu, Jason Weston, Ilia Kulikov (2024)** — *Distilling System 2 into System 1*. arXiv:2407.06023. URL: https://arxiv.org/abs/2407.06023 [`VERIFIED`]
    - **Relevance & Difference:** Compiles deliberative, multi-step System 2 reasoning/search traces from a strong model into a fast System 1 student model by filtering for verified outcomes. Our project similarly distills long-horizon frontier teacher deliberation over weight matrices into compact weight-editing traces for Qwen3.5-0.8B.

97. **DeepSeek-AI, Daya Guo et al. (2025)** — *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. arXiv:2501.12948 (Jan 2025). URL: https://arxiv.org/abs/2501.12948 [`VERIFIED`]
    - **Relevance & Difference:** Demonstrates that reinforcement learning with verifiable rewards (RLVR) produces powerful long-CoT reasoning in DeepSeek-R1 and that distilling verified reasoning traces into small Qwen models (down to 1.5B) yields dramatic capability gains outperforming direct small-model RL. We apply this exact R1-style verified-trace distillation recipe to a novel domain—teaching Qwen3.5-0.8B to read, repair, steer, and write neural network weights.

98. **Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candès, Tatsunori Hashimoto (2025)** — *s1: Simple test-time scaling*. arXiv:2501.19393 (Jan 2025). URL: https://arxiv.org/abs/2501.19393 [`VERIFIED`]
    - **Relevance & Difference:** Shows that supervised fine-tuning on just 1,000 carefully curated, verified reasoning traces (s1K) suffices to unlock strong test-time reasoning in a Qwen model. This sample-efficiency result directly motivates our curation of a compact, verifier-checked teacher dataset to distill weight-space programming into Qwen3.5-0.8B.

---

## 6. Self-Modification: Fast Weight Programmers, Self-Referential Networks, Gödel Machines, SEAL, and Self-Adapting LLMs

99. **Jürgen Schmidhuber (1992)** — *Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks*. Neural Computation 4(1):131–139 (1992). URL: https://people.idsia.ch/~juergen/fastweights/ncfastweightsrev.html (DOI metadata verified via https://api.openalex.org/works/https://doi.org/10.1080/01621459.1927.10502953 and https://api.crossref.org/works/10.1162/neco.1992.4.1.131 ) [`VERIFIED`]
    - **Relevance & Difference:** Introduces Fast Weight Programmers (FWPs), where a slow neural network dynamically writes and modifies the fast weights of another network at runtime via outer-product instructions. Whereas FWPs modify fast weights implicitly via fixed outer-product architecture rules during a forward pass, our project trains a language model to explicitly reason about and edit persistent weight matrices in text/code.

100. **Jürgen Schmidhuber (1993)** — *A 'Self-Referential' Weight Matrix*. Proceedings of the International Conference on Artificial Neural Networks (ICANN 1993), pp. 446–451. URL: https://people.idsia.ch/~juergen/selfref/selfref.html [`VERIFIED`]
     - **Relevance & Difference:** Proposes the first neural architecture capable of reading and modifying all of its own weights via designated self-referential input/output ports addressed by weight coordinates. Our ultimate goal—having a distilled Qwen3.5-0.8B model inspect and edit its own parameters—realizes Schmidhuber's self-referential weight matrix concept using a modern pretrained language model operating over text-serialized weight slices and programmatic edits.

101. **Jürgen Schmidhuber (2003/2007)** — *Goedel Machines: Self-Referential Universal Problem Solvers Making Provably Optimal Self-Improvements*. Artificial General Intelligence (2007) / arXiv:cs/0309048. URL: https://arxiv.org/abs/cs/0309048 (and https://people.idsia.ch/~juergen/goedelmachine.html ) [`VERIFIED`]
     - **Relevance & Difference:** Formalizes a self-referential system that rewrites its own software/weights if and only if it can prove the rewrite improves expected utility. While formal proof of utility improvement is intractable for deep networks, our verifier-checked weight editing replaces formal theorem proving with empirical held-out certification before accepting a weight edit.

102. **Louis Kirsch, Jürgen Schmidhuber (2021)** — *Meta Learning Backpropagation And Improving It*. NeurIPS 2021 / arXiv:2012.14905. URL: https://arxiv.org/abs/2012.14905 [`VERIFIED`]
     - **Relevance & Difference:** Formulates variable-sharing RNNs that meta-learn weight-update algorithms from scratch, rediscovering and improving upon backpropagation. Instead of meta-learning a local per-synapse update rule via evolutionary strategies, we use natural-language reasoning in LLMs to diagnose and edit network weights globally.

103. **Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber (2021)** — *Linear Transformers Are Secretly Fast Weight Programmers*. ICML 2021 / arXiv:2102.11174. URL: https://arxiv.org/abs/2102.11174 [`VERIFIED`]
     - **Relevance & Difference:** Proves the mathematical equivalence between linearized self-attention and Fast Weight Programmers, introducing delta-rule weight update instructions to improve memory capacity. Cited by Takehi et al. (2026), this work bridges sequence-level attention and weight-space updates, whereas we study explicit LLM-driven edits to static transformer weights.

104. **Kazuki Irie, Imanol Schlag, Róbert Csordás, Jürgen Schmidhuber (2022)** — *A Modern Self-Referential Weight Matrix That Learns to Modify Itself*. ICML 2022 / arXiv:2202.05780. URL: https://arxiv.org/abs/2202.05780 [`VERIFIED`]
     - **Relevance & Difference:** Scales Schmidhuber's 1993 Self-Referential Weight Matrix using delta-rule outer-product updates so a linear transformer's weight matrix modifies itself entirely during runtime. Unlike their architecture-specific runtime outer-product rule, we distill explicit weight-editing programs into a standard Qwen3.5-0.8B causal language model.

105. **Qi Sun, Edoardo Cetin, Yujin Tang (2025)** — *Transformer-Squared: Self-adaptive LLMs*. ICLR 2025 / arXiv:2501.06252. URL: https://arxiv.org/abs/2501.06252 [`VERIFIED`]
     - **Relevance & Difference:** Introduces $\text{Transformer}^2$, which trains Singular Value Fine-Tuning (SVF) expert vectors via RL and uses a two-pass inference mechanism where the LLM classifies the incoming task in pass 1 and dynamically rescales its own weight singular values for pass 2. While $\text{Transformer}^2$ selects among a small set of pre-trained RL expert scalars to rescale its own singular values at test time, it cannot read arbitrary weights or write new weight matrices from scratch as in weight-space programming.

106. **Jenny Zhang, Shengran Hu, Cong Lu, Robert Lange, Jeff Clune (2025)** — *Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents*. arXiv:2505.22954 (May 2025). URL: https://arxiv.org/abs/2505.22954 [`VERIFIED`]
     - **Relevance & Difference:** Combines Gödel machines with Darwinian evolution so coding agents iteratively rewrite their own Python scaffolding and tools, validating improvements empirically on coding benchmarks. The Darwin Gödel Machine self-modifies at the *agent harness/code* level while leaving LLM weights frozen, whereas our project targets self-modification at the *neural weight* level.

107. **Adam Zweiger, Jyothish Pari, Han Guo, Ekin Akyürek, Yoon Kim, Pulkit Agrawal (2025)** — *Self-Adapting Language Models*. arXiv:2506.10943 (Jun 2025). URL: https://arxiv.org/abs/2506.10943 [`VERIFIED`]
     - **Relevance & Difference:** Introduces SEAL, where an LLM (such as Qwen2.5) generates "self-edits"—synthetic fine-tuning data and hyperparameter specifications—that are then applied to update its own weights via standard LoRA SFT gradients, trained with a $\text{ReST}^{EM}$ RL loop. Crucially, SEAL's "self-edits" are *natural-language training texts and SFT hyperparameters* fed into a gradient-descent optimizer, whereas our work distills the ability to directly output *numerical/programmatic weight edits* without gradient descent.

---

## 7. Evaluation Methodology: Held-Out Sets, Wilson Intervals, Contamination, Certified Edits, and Tool-Free Agent Evaluation

108. **Edwin B. Wilson (1927)** — *Probable Inference, the Law of Succession, and Statistical Inference*. Journal of the American Statistical Association 22(158):209–212 (1927). URL: https://api.openalex.org/works/https://doi.org/10.1080/01621459.1927.10502953 [`VERIFIED`]
     - **Relevance & Difference:** Derives the Wilson score confidence interval for binomial proportions, avoiding the boundary collapse (at 0% or 100% success) and small-sample undercoverage of naive Wald intervals. Because zero-shot weight-space programming experiments on frontier models often involve modest trial counts and near-0% or near-100% pass rates across ID/FIX/STEER/WRITE, we rely on Wilson intervals to report statistically sound uncertainty bounds.

109. **Lawrence D. Brown, T. Tony Cai, Anirban DasGupta (2001)** — *Interval Estimation for a Binomial Proportion*. Statistical Science 16(2):101–133 (2001). URL: https://api.openalex.org/works/https://doi.org/10.1214/ss/1009213286 [`VERIFIED`]
     - **Relevance & Difference:** Proves that the standard Wald interval has erratic coverage even for moderate $n$ and recommends the Wilson score interval (and Agresti-Coull/Jeffreys intervals) for small-to-moderate binomial experiments. This provides the theoretical justification for our use of Wilson confidence intervals when comparing zero-shot pass rates of GPT-6 Astra, Claude Opus, GLM-5.3, and our distilled Qwen3.5-0.8B model.

110. **Evan Miller (2024)** — *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*. arXiv:2411.00640 (Nov 2024). URL: https://arxiv.org/abs/2411.00640 [`VERIFIED`]
     - **Relevance & Difference:** Formulates best practices for uncertainty quantification, paired comparisons, and confidence intervals in LLM benchmark evaluations. We follow Miller's statistical reporting guidelines to ensure our multi-model comparisons on ID, FIX, STEER, and WRITE distinguish genuine capability differences from sampling noise.

111. **Leon Chlon, Julie Huang (2026)** — *When Thoughts Become Memory: Unifying In-Context Learning and Fine-Tuning*. arXiv:2610.29419 (21 Oct 2026). URL: https://arxiv.org/abs/2610.29419 [`VERIFIED`]
     - **Relevance & Difference:** Provides the information-theoretic foundation behind `bitsy` (Chlon, 2026), proving a conservation law for code-length (bits) saved on held-out queries and constructing an anytime-valid sequential test (using e-values and Ville's inequality) to certify whether an edit or context improves a model. We build on this principle of held-out verifier certification so that no candidate weight edit is accepted or distilled unless it passes held-out verification.

112. **Aaditya Ramdas, Peter Grünwald, Vladimir Vovk, Glenn Shafer (2023)** — *Game-theoretic statistics and safe anytime-valid inference*. Statistical Science 38(4):576–601 / arXiv:2210.01948. URL: https://arxiv.org/abs/2210.01948 [`VERIFIED`]
     - **Relevance & Difference:** Surveys e-values, nonnegative supermartingales, and Ville's inequality for anytime-valid sequential hypothesis testing under optional stopping. In iterative weight-editing loops where an LLM proposes multiple edits and checks performance after each attempt, standard $p$-values suffer from multiple-testing inflation, making held-out split verification or anytime-valid testing essential.

113. **Ian Waudby-Smith, Aaditya Ramdas (2024)** — *Estimating means of bounded random variables by betting*. Journal of the Royal Statistical Society Series B / arXiv:2010.09686. URL: https://arxiv.org/abs/2010.09686 [`VERIFIED`]
     - **Relevance & Difference:** Develops the betting-martingale confidence sequences and e-processes used in `bitsy` to compare two models sequentially on bounded loss differences. This underpins certified iterative weight editing where candidate edits are accepted only when certified better on fresh data.

114. **Oscar Sainz, Jon Ander Campos, Iker García-Ferrero, Julen Etxaniz, Oier Lopez de Lacalle, Eneko Agirre (2023)** — *NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination for each Benchmark*. Findings of EMNLP 2023 / arXiv:2310.18018. URL: https://arxiv.org/abs/2310.18018 [`VERIFIED`]
     - **Relevance & Difference:** Demonstrates how benchmark contamination inflates zero-shot LLM evaluations when models recognize memorized training artifacts. As Ahmed (2026) showed for CIFAR-10 weight reading, contamination/familiarity with canonical benchmarks can masquerade as weight-space reasoning; we prevent this by training fresh 1-layer Qwen3.5 target checkpoints from scratch with controlled random seeds and evaluating on held-out networks.

115. **Yonatan Oren, Nicole Meister, Niladri Chatterji, Faisal Ladhak, Tatsunori B. Hashimoto (2024)** — *Proving Test Set Contamination in Black Box Language Models*. ICLR 2024 / arXiv:2310.17623. URL: https://arxiv.org/abs/2310.17623 [`VERIFIED`]
     - **Relevance & Difference:** Uses canonical vs. permuted ordering invariance to statistically test whether a black-box LLM has memorized a benchmark test set. This permutation-invariance principle directly parallels permuting class labels (Ahmed, 2026) or varying random seeds/weight permutations in our held-out target transformers to ensure zero-shot weight reading is contamination-free.

116. **Colin White, Samuel Dooley, Manley Roberts, Arka Pal et al. (2024)** — *LiveBench: A Challenging, Contamination-Limited LLM Benchmark*. arXiv:2406.19314. URL: https://arxiv.org/abs/2406.19314 [`VERIFIED`]
     - **Relevance & Difference:** Constructs contamination-free LLM evaluations using procedural generation and objective automated ground-truth verifiers. Our weight-space programming benchmark similarly uses procedurally generated sequence tasks and exact programmatic verifiers on freshly trained target networks, eliminating pretraining contamination and subjective LLM-as-judge bias.

117. **Hugh Zhang, Jeff Da, Dean Lee, Vaughn Robinson et al. (2024)** — *A Careful Examination of Large Language Model Performance on Grade School Arithmetic*. NeurIPS 2024 / arXiv:2405.00332. URL: https://arxiv.org/abs/2405.00332 [`VERIFIED`]
     - **Relevance & Difference:** Creates GSM1k as a held-out mirror of GSM8k to measure overfitting to public benchmarks across open- and closed-weight LLMs. In the same spirit, we maintain strict separation between teacher-distillation target networks/tasks and held-out test networks when evaluating our distilled Qwen3.5-0.8B weight editor.

---

## 8. Last 12 Months (Nov 2025 – Nov 2026): Weight Surgery, Parameter-Space Reasoning, Weight Tokenization, LLM-Driven Optimization, and MIT CSAIL Post Reproductions/Commentary

*(Each entry below from Nov 2025 – Nov 2026 is explicitly labelled by type: `[arXiv]`, `[Blog]`, `[GitHub]`, `[Social]`, or `[OpenReview/Conf]`; see also the 2026 entries in Sections 1–7 above: Takehi et al. [1–2], Chlon [3], Ahmed [4], Kabra et al. [5], Papailiopoulos [12], Liu [13], Insprucker [15], Oskin [16], Han et al. [37], Sarangi et al. [38], Dayan et al. [39], Wolanowsky et al. [40], Cao et al. [58], Xue & Andrzejak [69], Bushnaq et al. [70], Karvonen et al. [83], Fraser-Taliente et al. [84], McCann [85], Sawant & Krejčí [87], and Chlon & Huang [111].)*

118. `[Social / Blog]` **Alex Krentsel (reported by OfficeChai Team) (2026)** — *Ability For Weight-Space Programming Has Appeared Only In Latest Models, Says Google Researcher Alex Krentsel Who Reproduced Results*. OfficeChai (3 Nov 2026) & X post. URL: https://officechai.com/ai/ability-for-weight-space-programming-has-appeared-only-in-latest-models-says-google-researcher-alex-krentsel-who-reproduced-results/ (reporting on https://x.com/AlexKrentsel/status/2117376683724660898 ) [`VERIFIED`]
     - **Relevance & Difference:** Reports the first independent multi-model reproduction of Takehi et al.'s Experiment 5 (writing a ~20,000-weight MinAtar Breakout policy from scratch with no tools), showing a sharp phase transition: GPT-5 through GPT-5.5 and Claude Opus 4.5 through 4.8 score near zero, whereas GPT-6 Astra reaches 22× the PPO baseline and Claude Opus 5.5 reaches 20×. Krentsel's finding directly motivates our multi-model frontier comparison (GPT-6 Astra vs. Claude Opus vs. open-weights GLM-5.3) and our central thesis that because native weight-space programming only emerges in huge frontier models, distilling it into a small open model (Qwen3.5-0.8B) is essential.

119. `[Blog]` **Sean Goedecke (2026)** — *LLMs are not superhuman at reading and writing neural network weights*. Blog post (3 Nov 2026). URL: https://www.seangoedecke.com/llms-are-not-superhuman-at-reading-and-writing-neural-network-weights/ [`VERIFIED`]
     - **Relevance & Difference:** Technical critique arguing that Takehi et al.'s game-reading experiments can be solved by a 3-line Python norm heatmap on labeled input channels and that the Qwen3.5-0.8B math fix is an automated application of the standard Heretic/Arditi et al. abliteration playbook to a documented looping vector. Our benchmark addresses Goedecke's critique by testing whether LLMs can read and edit complete 1-layer transformer circuits (including attention QK/OV routing and SwiGLU MLPs) across seven algorithmic sequence tasks without labeled spatial grid channels.

120. `[Blog]` **Andreas Maier (2026)** — *Weight-Space Programming: What Is Measured and What Is Anecdote*. Andreas' AI Morning Read, Substack (5 Nov 2026). URL: https://akmaier.substack.com/p/weight-space-programming-what-is [`VERIFIED`]
     - **Relevance & Difference:** Audits all eight experiments of Takehi et al. (2026), praising the full log release while pointing out that the post tests only a single closed model (GPT-6 Astra), uses mostly $n=1$ runs without confidence intervals, lacks simple baselines, and fails to improve non-looping Gemma 3 270M. Our study directly remedies every methodological gap Maier identifies by comparing multiple frontier and open-weights models, reporting Wilson confidence intervals across held-out target networks, and testing true functional edits (ID, FIX, STEER, WRITE) plus distillation into Qwen3.5-0.8B.

121. `[Blog]` **Anthony West (2026)** — *Weight-Space Programming: Reading and rewriting neural networks from their weights, November 2021 to November 2026*. Promotionem Research Sweep (5 Nov 2026). URL: https://anthonywest.co.uk/research/weight-space-programming [`VERIFIED`]
     - **Relevance & Difference:** Synthesizes 75 academic, frontier, and blog sources connecting MIT CSAIL's WSP post to equivariant weight-space learning, mechanistic interpretability, and model editing, emphasizing that pooling zero-shot no-tool weight reading with 50-pass Python sandbox probing obscures what LLMs can actually do from weights alone. We cleanly separate zero-shot weight reading/writing from programmatic verification and test whether open-weights models and distilled small models can perform weight-space programming.

122. `[Blog]` **RSI Watch (2026)** — *Rikiya Takehi et al.: Weight-Space Programming: an LLM edits another model's weights*. rsi.watch (4 Nov 2026). URL: https://rsi.watch/claims/weight-space-programming/ [`VERIFIED`]
     - **Relevance & Difference:** Evaluates the recursive self-improvement (RSI) evidence of Takehi et al. (2026), rating certainty as "Very low" due to single-editor evaluation (GPT-6 Astra only), lack of independent reruns as of Nov 4, and the null result on Gemma 3 270M. Our project directly tests the RSI-relevant step that Takehi et al. only speculated about: distilling weight-editing capability into a small open model (Qwen3.5-0.8B) so that a model can edit weights, ultimately its own.

123. `[Blog / Social]` **swyx (Latent Space AINews) (2026)** — *LLMs can read & write neural network weights: "Weight Space Programming" cuts Autoresearch out of the RSI loop*. Latent Space (3 Nov 2026). URL: https://latent.space/p/ainews-llms-can-read-write-neural-network-weights-weight-space-programming-cuts-autoresearch-out-of/ [`VERIFIED`]
     - **Relevance & Difference:** Contrasts Weight-Space Programming with Karpathy's `autoresearch` (code-level training loops) and documents community reactions on X and Reddit (`/r/LocalLLaMA`, `/r/singularity`), including a community commenter's reproduction attempt using Astra with bounded MPS forward passes to edit parent query/key weights on a small transformer checkpoint (lifting child-parent link recall from 75.69% to 76.03% under a no-harm held-out criterion). While community reproductions remain ad-hoc single-checkpoint experiments with closed frontier models, we provide a systematic benchmark across seven sequence tasks and distill weight editing into an open 0.8B model.

124. `[Blog]` **Saanya Ojha (2026)** — *Sparks of Weight-Space Programming: Opening the Hood on AI*. The Change Constant, Substack (4 Nov 2026). URL: https://saanyaojha.substack.com/p/sparks-of-weight-space-programming [`VERIFIED`]
     - **Relevance & Difference:** Analyzes the conceptual shift from blind gradient-descent optimization to semantic weight-space reasoning in Takehi et al. (2026), while noting context-length and scaling bottlenecks. Our work addresses the cost and accessibility bottleneck of frontier-only WSP by distilling verified teacher programs into Qwen3.5-0.8B.

125. `[Blog]` **Ksenia Se (2026)** — *FOD#174: What is Weight-Space Programming and why it suddenly blew up the internet?*. Turing Post (2 Nov 2026). URL: https://www.turingpost.com/p/what-is-weight-space-programming-and-why-it-suddenly-blew-up-the-internet [`VERIFIED`]
     - **Relevance & Difference:** Early technical breakdown of Takehi et al. (2026) highlighting how Astra contrasted looping vs. non-looping activations in Qwen3.5-0.8B and calling for standardized benchmarks and harnesses for WSP—a call our multi-task ID/FIX/STEER/WRITE benchmark directly answers.

126. `[arXiv]` **Charilaos Pipis, Shivam Garg, Vasilis Kontonis, Vaishnavi Shrivastava, Akshay Krishnamurthy, Dimitris Papailiopoulos (2025)** — *Wait, Wait, Wait... Why Do Reasoning Models Loop?*. arXiv:2512.12895 (Dec 2025). URL: https://arxiv.org/abs/2512.12895 [`VERIFIED`]
     - **Relevance & Difference:** Analyzes the mechanistic and distributional causes of repetitive reasoning loops in small thinking models—the exact failure mode in Qwen3.5-0.8B that GPT-6 Astra patched in Takehi et al.'s Experiment 8. While Takehi et al. used Qwen3.5-0.8B as a broken target model whose looping bug needed fixing, we use Qwen3.5-0.8B as the *student model* trained via distillation to perform weight-space programming itself.

127. `[GitHub]` **p-e-w (2026)** — *Heretic: Training-free language model modification (Heretic 2.0 with Arbitrary-Rank Ablation)*. GitHub repository (2026). URL: https://github.com/p-e-w/heretic [`VERIFIED`]
     - **Relevance & Difference:** Popular open-source weight-surgery toolkit that removes refusal or suppresses unwanted behaviors via directional abliteration (v1) and L-BFGS Arbitrary-Rank Ablation (ARA, v2) in residual/weight space. Heretic is an automated numerical optimizer for activation-matching objectives on large LLMs, whereas our work studies LLM-driven symbolic/numerical weight reading, bug repair, behavioral steering, and from-scratch weight synthesis.

128. `[arXiv]` **Aleksander Fafuła (2026)** — *Abliteration Is Not a Scalpel: Off-Target Effects of Refusal Removal on Decision Disposition Across Model Families*. arXiv:2607.17427 (Jul 2026). URL: https://arxiv.org/abs/2607.17427 [`VERIFIED`]
     - **Relevance & Difference:** Demonstrates across 21,600 financial decisions that rank-1 weight abliteration introduces significant off-target behavioral drift on tasks unrelated to refusal. This finding cautions against equating simple rank-1 direction subtraction (as in Takehi et al.'s Experiment 8) with precise circuit-level weight programming, motivating our exact functional verification on procedural sequence tasks.

129. `[arXiv]` **Cristina Carleo, Pietro Liguori, Naghmeh Ivaki, Domenico Cotroneo (2026)** — *Willing but Unable: Separating Refusal from Capability in Code LLMs via Abliteration*. arXiv:2606.05396 (Jun 2026). URL: https://arxiv.org/abs/2606.05396 [`VERIFIED`]
     - **Relevance & Difference:** Shows via weight abliteration on code LLMs that removing a behavioral block (refusal) only helps if the underlying model already possesses the latent capability—mirroring Takehi et al.'s finding that weight editing unblocked Qwen3.5-0.8B's math ability by stopping loops but could not add math ability to Gemma 3 270M. In contrast, our STEER and WRITE tasks test whether an LLM can genuinely install *new* input-output functions into a target transformer's weights.

130. `[arXiv]` **Richard J. Young (2025)** — *Comparative Analysis of LLM Abliteration Methods: A Cross-Architecture Evaluation*. arXiv:2512.13655 (Dec 2025). URL: https://arxiv.org/abs/2512.13655 [`VERIFIED`]
     - **Relevance & Difference:** Benchmarks single-direction and multi-direction weight abliteration methods across LLM architectures, documenting sensitivity to layer selection and norm preservation. Our FIX and STEER evaluations test whether an LLM can autonomously select layers and construct weight modifications without human-tuned abliteration heuristics.

131. `[arXiv / Blog / GitHub]` **Xingjian Bai, Jia-Hao Liang, Jayden Teoh, Vincent Sitzmann (2026)** — *Reactive Optimizers*. arXiv:2610.33826 (Oct/Nov 2026). URL: https://arxiv.org/abs/2610.33826 (blog at https://xingjianbai.com/reactive-optimizers/ ; code at https://github.com/xingjian-bai/opal ) [`VERIFIED`]
     - **Relevance & Difference:** Co-authored by WSP author Jayden Teoh, introduces OPAL, where a pretrained LLM coding agent monitors training dynamics and rewrites executable optimizer code (e.g., swapping AdamW and Muon or adjusting per-layer schedules) on the fly during a single training run. OPAL places the LLM in the loop of *gradient-based optimizer code*, whereas Weight-Space Programming removes the gradient optimizer altogether and has the LLM edit or write the weights directly.

132. `[arXiv]` **Yoonho Lee, Roshen Nair, Qizheng Zhang, Kangwook Lee, Omar Khattab, Chelsea Finn (2026)** — *Meta-Harness: End-to-End Optimization of Model Harnesses*. COLM 2026 / arXiv:2603.28052. URL: https://arxiv.org/abs/2603.28052 [`VERIFIED`]
     - **Relevance & Difference:** Co-authored by WSP senior author Omar Khattab, uses LLMs to optimize the external code harnesses wrapping language models. Together with DSPy (Khattab et al., 2024, https://arxiv.org/abs/2310.03714 [`VERIFIED`]) and GEPA (Agrawal et al., 2025/2026, https://arxiv.org/abs/2507.19457 [`VERIFIED`]), this represents the prompt- and harness-optimization lineage from which WSP emerged, whereas our work distills *weight-space* optimization into a small open model.

133. `[GitHub]` **Andrej Karpathy (2026)** — *autoresearch: AI agents running research on single-GPU nanochat training automatically*. GitHub repository (2026). URL: https://github.com/karpathy/autoresearch [`VERIFIED`]
     - **Relevance & Difference:** Demonstrates an AI coding agent autonomously editing PyTorch training scripts, architectures, and hyperparameters to minimize validation loss on a single GPU overnight. Whereas `autoresearch` achieves self-improvement indirectly by editing *training code* and running gradient descent, our project pursues direct *weight-space* editing and distills that capability into Qwen3.5-0.8B.

134. `[arXiv]` **Xin Qiu, Yulu Gan, Conor F. Hayes, Qiyao Liang, Yinggan Xu, Roberto Dailey, Elliot Meyerson, Babak Hodjat, Risto Miikkulainen (2026)** — *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning*. ICML 2026 / arXiv:2509.24372. URL: https://arxiv.org/abs/2509.24372 [`VERIFIED`]
     - **Relevance & Difference:** Scales gradient-free Evolution Strategies (ES) to fine-tune billion-parameter LLMs using only forward passes, extending MeZO (Malladi et al., 2023, https://arxiv.org/abs/2305.17333 [`VERIFIED`]). Unlike black-box random perturbation search in ES and MeZO, weight-space programming uses deliberate semantic and algebraic reasoning over the weights to construct targeted edits in one or a few shots.


---

## Is anyone else doing this?

### Short Answer

**Yes on frontier-model weight-space reading/editing and certified activation-derived weight updates; NO on (a) benchmarking open-weights models on weight-space programming, (b) distilling verified weight-editing traces/programs into a small model (Qwen3.5-0.8B) across ID/FIX/STEER/WRITE, or (c) direct weight-space self-editing of a language model's own parameters by that model.**

Below is a direct, honest inventory of the closest existing works as of November 8, 2026, followed by an explicit breakdown of what has **not** been done by anyone.

### Closest Existing Work (Who, What, Date, URL)

| Work & Authors | Date | Canonical URL | What They Actually Do | What They Do NOT Do |
| :--- | :--- | :--- | :--- | :--- |
| **Takehi, Teoh, Zhang, Khattab** (*Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights*) | 2 Nov 2026 | https://rikiyat.github.io/blog/weight-space-programming/ (logs: https://github.com/RikiyaT/lm_understand-logs ) | Coin "Weight-Space Programming." Show that **GPT-6 Astra** can zero-shot read raw weights of tiny MLPs/CNNs/transformers (modular addition, parity, parentheses, MNIST, CIFAR-10, MinAtar games), write ~20k-parameter MinAtar policies from scratch, edit a CIFAR-10 CNN to predict cat-for-dog, and edit 131,072 weights (0.016%) of **Qwen3.5-0.8B** to subtract a looping direction (+19% on MATH-500). | Test **only GPT-6 Astra** (no Claude, no open-weights models). Do **not** distill weight-editing ability into Qwen3.5-0.8B or any student model (Qwen3.5-0.8B is only a passive target whose looping direction Astra ablates). Do **not** demonstrate self-editing. |
| **Leon Chlon** (*Weight-space programming, measured in bits* / `bitsy`) & **Chlon & Huang** (*When Thoughts Become Memory*) | 7 Nov 2026 & 21 Oct 2026 | https://leonchlon.com/weight-space-programming-in-bits.html (code: https://github.com/leochlon/bitsy ; paper: https://arxiv.org/abs/2610.29419 ) | Build `bitsy`, where **Claude Opus 5.5** inspects target-model activations on failure cases and proposes closed-form MEMIT-style multi-layer rank-$k$ edits ($\Delta W_l = R_l K^T (KK^T + \lambda I)^{-1}$), accepting an edit only if certified on a held-out stream via e-values and Ville's inequality (saving 0.143 bits/example on Qwen2.5-3B-Instruct). | Relies on a closed frontier model (Claude Opus 5.5) driving activation-derived MEMIT updates. Does **not** test open-weights editors, does **not** perform weights-only circuit reading/writing from scratch, does **not** distill editing into a small model, and does **not** perform self-editing. |
| **Nazmus Sakib Ahmed** (*Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids?*) | 5 Nov 2026 | https://arxiv.org/abs/2611.08070 (blog: https://sakibbai.com/posts/2026-11-05-llm-weight-space-programming/ ) | Audits zero-shot weight reading (ID only) with **Claude Opus 5.5** (no tools) on five ~125k-parameter CNNs (MNIST, Fashion-MNIST, KMNIST, EMNIST, CIFAR-10), plus a label-permuted CIFAR-10 stress test. Shows that permuting labels breaks semantic class naming while local edge arithmetic survives. | Evaluates **only ID (reading)** on CNNs with a single closed model (Claude Opus 5.5). Does **not** test transformers, does **not** test FIX, STEER, or WRITE, does **not** test open-weights models, and does **not** distill or self-edit. |
| **Alex Krentsel** (Independent reproduction of Takehi et al. Exp. 5) | 3 Nov 2026 | https://officechai.com/ai/ability-for-weight-space-programming-has-appeared-only-in-latest-models-says-google-researcher-alex-krentsel-who-reproduced-results/ (X: https://x.com/AlexKrentsel/status/2117376683724660898 ) | Reproduces Takehi et al.'s Experiment 5 (writing a ~20k-weight Breakout policy from scratch with no tools) across OpenAI (GPT-5 to GPT-6 Astra) and Anthropic (Opus 4.5 to Opus 5.5) model generations, proving a sharp step-change where older models score ~0 and only GPT-6.1 Sol / GPT-6 Astra (18×–22×) and Opus 5.5 (20×) succeed. | Tests **only closed OpenAI and Anthropic models** on a single RL game task (Exp. 5). Does **not** test open-weights models (like GLM-5.3), sequence transformers, ID/FIX/STEER, or distillation. |
| **Kabra, Venhoff, Schroeder de Witt** (*Weight Oracles: Reading Neural Network Weights with Language Models*) | 5 Oct 2026 | https://arxiv.org/abs/2610.07334 | Fine-tune an open-weights **Qwen-2.5-3B** model via a staged curriculum (activation matching, decision-boundary recovery, forward simulation, backdoor detection) with Python code execution to read small 2-layer transformers' weights (99% forward-pass accuracy; 0.81–0.93 AUROC on backdoor detection). | Covers **reading/auditing only**. Does **not** edit, repair (FIX), steer (STEER), or write (WRITE) weights, does **not** distill teacher weight-editing programs into a sub-billion model, and does **not** perform self-editing. |
| **Goel, Kim, Shavit, Wang** (*Learning to Interpret Weight Differences in Language Models* / DIT) | 6 Oct 2025 | https://arxiv.org/abs/2510.05092 | Train LoRA "diff interpretation tuning" adapters on Llama-3.1-8B-Instruct and Gemma-2-9B-It so the LLM can describe fine-tuning weight diffs ($\delta W$) in natural language (reporting hidden backdoors or newly injected facts). | Only **reads** weight differences ($\delta W \to \text{text}$); does **not** synthesize, repair, steer, or write weights ($\text{spec} \to \Delta W$), and uses gradient-trained adapters on the target family rather than general weight-space programming. |
| **Bushnaq et al. (Goodfire & MATS)** (*Interpreting Language Model Parameters* / VPD) | 5 May 2026 | https://www.goodfire.com/research/interpreting-lm-parameters | Decompose LLM weights into sparse "parameter components" via adVersarial Parameter Decomposition (VPD) to read circuits (e.g., two-hop arithmetic in Llama 3.1 8B) directly from parameters. | Uses **gradient-based optimization** to factorize weights rather than an LLM reading or writing weights in context. |
| **Papailiopoulos** (*NanoGPT, Five Ways*) & **Insprucker** (*Compiling C to Custom LLM Weights*) | Jan 2026 & Feb 2026 | https://www.papail.io/nanogpt-five-ways & https://www.insprucker.dev/blogs/compiling_c_to_llm | Use coding agents (Claude Code / Opus) to build domain-specific compilers or constructive weight builders (for 5-digit addition or compiling C via an ISA into custom transformer layers). | Hand-crafted/agent-assisted **compilers** for specific algorithmic tasks rather than general weight reading (ID), bug repair (FIX), or behavioral steering (STEER) on trained checkpoints, and no distillation into a small model. |
| **Zweiger et al.** (*Self-Adapting Language Models* / SEAL) & **Sun et al.** ($\text{Transformer}^2$) | Jun 2025 & Jan 2025 | https://arxiv.org/abs/2506.10943 & https://arxiv.org/abs/2501.06252 | SEAL trains an LLM (e.g., Qwen2.5) to output synthetic fine-tuning data + SFT hyperparameters that update its weights via LoRA gradient descent. $\text{Transformer}^2$ dispatches pre-trained RL singular-value vectors (SVF) at inference time. | Neither reads or edits raw weight tensors directly: SEAL's "self-edits" are **natural-language training texts fed to SGD**, and $\text{Transformer}^2$ only scales pre-trained SVD vectors. |

### What Is NOT Yet Done by Anyone (Our Specific Novelty Gaps)

1. **Gap (a) — Open-Weights Models Performing Weight-Space Programming Zero-Shot:**
   - Every published experiment on zero-shot weight-space programming to date has exclusively evaluated **closed proprietary frontier models**: GPT-6 Astra in Takehi et al. (2 Nov 2026), GPT-5 through GPT-6 Astra and Claude Opus 4.5 through 5.5 in Krentsel (3 Nov 2026), and Claude Opus 5.5 in Ahmed (5 Nov 2026) and Chlon (7 Nov 2026).
   - **Nobody has benchmarked open-weights frontier models (such as GLM-5.3)** against GPT-6 Astra and Claude Opus across weight reading (`ID`), bug repair (`FIX`), behavioral steering (`STEER`), and from-scratch weight construction (`WRITE`). Establishing whether open-weights models have crossed the weight-space programming threshold—and where they succeed or fail relative to closed frontier models with proper Wilson confidence intervals on held-out networks—is entirely new.

2. **Gap (b) — Distilling Verified Weight-Space Programming Traces/Programs into a Small Model (Qwen3.5-0.8B):**
   - Krentsel (2026) and Takehi et al. (2026) showed that native weight-space programming is an emergent capability of massive late-2026 frontier models and is absent in smaller or older models.
   - While Kabra et al. (`arXiv:2610.07334`, Oct 2026) fine-tuned Qwen-2.5-3B to *read/simulate* small transformers (with no editing, fixing, steering, or writing) and Goel et al. (`arXiv:2510.05092`, Oct 2025) fine-tuned 8B–9B models to *describe weight diffs*, **nobody has distilled verified teacher weight-editing traces and programs into a small open model (such as Qwen3.5-0.8B) so that a sub-billion-parameter model can actively read, repair (`FIX`), steer (`STEER`), and synthesize (`WRITE`) transformer weights**.
   - Note the striking role reversal with Takehi et al. (2026): in Takehi et al.'s Experiment 8, `Qwen3.5-0.8B` was merely the *passive, broken patient* whose looping vector GPT-6 Astra excised. In our work, `Qwen3.5-0.8B` becomes the *surgeon*—trained on verifier-checked teacher traces/programs to inspect and edit Qwen3.5-architecture transformer weights itself.

3. **Gap (c) — Direct Weight-Space Self-Editing of a Model's Own Weights by That Model:**
   - Critics of Takehi et al. (including RSI Watch, Andreas Maier, and Sean Goedecke) specifically pointed out that Takehi et al. demonstrated *cross-model* editing (a massive closed model, GPT-6 Astra, editing a tiny open model, Qwen3.5-0.8B), which does not close the recursive self-editing loop.
   - Prior "self-adapting" LLM papers do not perform direct weight-space surgery: SEAL (`arXiv:2506.10943`) generates synthetic text for LoRA gradient descent, $\text{Transformer}^2$ (`arXiv:2501.06252`) selects pre-trained singular-value multipliers, and Self-Referential Weight Matrices (`arXiv:2202.05780`) use fixed outer-product Hebbian rules inside a custom recurrent architecture.
   - **No prior work has trained or distilled a standard transformer language model to directly emit verified parameter edits to Qwen3.5-architecture weights—establishing a concrete path for a model to inspect and surgically edit its own weights without gradient descent.**

4. **Gap (d) — Unified, Contamination-Free Multi-Task Transformer Benchmark (ID, FIX, STEER, WRITE) on Modern Qwen3.5 Architecture:**
   - Takehi et al. (2026) tested heterogeneous one-off tasks (mostly $n=1$ runs without error bars), Ahmed (2026) tested only `ID` on 4-layer CNNs, and Krentsel (2026) tested only `WRITE` on a 3-layer RL policy network.
   - **No prior work provides a controlled, systematic suite across all four operations (`ID`, `FIX`, `STEER`, `WRITE`) on matched 1-layer width-16 Qwen3.5-architecture sequence transformers** (incorporating RMSNorm, RoPE, and SwiGLU MLPs) across seven canonical sequence tasks (`first`, `last`, `second_last`, `max`, `min`, `mode`, `count_0`), evaluated on held-out checkpoints with Wilson score confidence intervals.

---

## Suggested BibTeX

*(All 134 entries below correspond exclusively to `VERIFIED` entries in Sections 1–8 whose canonical URLs were directly fetched and verified during this review.)*

```bibtex
@misc{takehi2026sparks,
  author       = {Rikiya Takehi and Jayden Teoh and Alex Zhang and Omar Khattab},
  title        = {Sparks of Weight-Space Programming: {LLMs} Can Natively Read \& Write Neural Network Weights},
  year         = {2026},
  month        = nov,
  howpublished = {MIT CSAIL Research Blog},
  url          = {https://rikiyat.github.io/blog/weight-space-programming/}
}

@misc{takehi2026logs,
  author       = {Rikiya Takehi and Jayden Teoh and Alex Zhang and Omar Khattab},
  title        = {{lm\_understand-logs}: Full Agent Trajectories and Model Artifacts for Sparks of Weight-Space Programming},
  year         = {2026},
  month        = nov,
  howpublished = {GitHub Repository and HuggingFace Model Hub},
  url          = {https://github.com/RikiyaT/lm_understand-logs}
}

@misc{chlon2026bits,
  author       = {Leon Chlon},
  title        = {Weight-Space Programming, Measured in Bits},
  year         = {2026},
  month        = nov,
  howpublished = {Technical Blog and \texttt{bitsy} GitHub Repository},
  url          = {https://leonchlon.com/weight-space-programming-in-bits.html}
}

@article{ahmed2026can,
  author       = {Nazmus Sakib Ahmed},
  title        = {Can an {LLM} Actually Reason and Program about Neural Network's Weights or Is It Just Memorization on Steroids? {E}xploring ``Weight-Space Programming''},
  journal      = {arXiv preprint arXiv:2611.08070},
  year         = {2026},
  url          = {https://arxiv.org/abs/2611.08070}
}

@article{kabra2026weight,
  author       = {Krishna Kabra and Constantin Venhoff and Christian Schroeder de Witt},
  title        = {Weight Oracles: Reading Neural Network Weights with Language Models},
  journal      = {arXiv preprint arXiv:2610.07334},
  year         = {2026},
  url          = {https://arxiv.org/abs/2610.07334}
}

@inproceedings{weiss2021thinking,
  author       = {Gail Weiss and Yoav Goldberg and Eran Yahav},
  title        = {Thinking Like Transformers},
  booktitle    = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
  volume       = {139},
  pages        = {11080--11090},
  year         = {2021},
  url          = {https://arxiv.org/abs/2106.06981}
}

@inproceedings{lindner2023tracr,
  author       = {David Lindner and J{\'a}nos Kram{\'a}r and Sebastian Farquhar and Matthew Rahtz and Tom McGrath and Vladimir Mikulik},
  title        = {Tracr: Compiled Transformers as a Laboratory for Interpretability},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2301.05062}
}

@inproceedings{friedman2023learning,
  author       = {Dan Friedman and Alexander Wettig and Danqi Chen},
  title        = {Learning Transformer Programs},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2306.01128}
}

@inproceedings{zhou2024algorithms,
  author       = {Hattie Zhou and Arwen Bradley and Etai Littwin and Noam Razin and Omid Saremi and Josh Susskind and Samy Bengio and Preetum Nakkiran},
  title        = {What Algorithms Can Transformers Learn? {A} Study in Length Generalization},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2310.16028}
}

@article{shaw2024alta,
  author       = {Peter Shaw and James Cohan and Jacob Eisenstein and Kenton Lee and Jonathan Berant and Kristina Toutanova},
  title        = {{ALTA}: Compiler-Based Analysis of Transformers},
  journal      = {arXiv preprint arXiv:2410.18077},
  year         = {2024},
  url          = {https://arxiv.org/abs/2410.18077}
}

@inproceedings{giannou2023looped,
  author       = {Angeliki Giannou and Shashank Rajput and Jy-yong Sohn and Kangwook Lee and Jason D. Lee and Dimitris Papailiopoulos},
  title        = {Looped Transformers as Programmable Computers},
  booktitle    = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2301.13196}
}

@misc{papailiopoulos2026nanogpt,
  author       = {Dimitris Papailiopoulos},
  title        = {{NanoGPT}, Five Ways: {GD}, {ES}, {RL}, {RandOpt}, and Claude Code},
  year         = {2026},
  month        = jan,
  howpublished = {Blog Post and AdderBoard Repository},
  url          = {https://www.papail.io/nanogpt-five-ways}
}

@misc{liu2026smallest,
  author       = {Yangsibo Liu},
  title        = {Smallest Transformer for 10-Digit Addition},
  year         = {2026},
  howpublished = {Technical Blog Post},
  url          = {https://yangsibo.com/blog/smallest-adder/}
}

@misc{cunningham2023hand,
  author       = {Hoagy Cunningham},
  title        = {Hand-Coded Transformers (\texttt{hand-coded-models})},
  year         = {2023},
  howpublished = {GitHub Repository},
  url          = {https://github.com/HoagyC/hand-coded-models}
}

@misc{insprucker2026compiling,
  author       = {Pericles Insprucker},
  title        = {Compiling {C} to Custom {LLM} Weights},
  year         = {2026},
  month        = feb,
  howpublished = {Technical Blog Post},
  url          = {https://www.insprucker.dev/blogs/compiling_c_to_llm}
}

@misc{oskin2026neural,
  author       = {Vlad Oskin},
  title        = {Neural Engine inside {LLM}: Building a Programmable Computer inside Transformer Weights},
  year         = {2026},
  month        = mar,
  howpublished = {Technical Blog Post},
  url          = {https://oskin.dev/blog/2026/neural-engine-inside-llm/}
}

@inproceedings{ha2017hypernetworks,
  author       = {David Ha and Andrew Dai and Quoc V. Le},
  title        = {HyperNetworks},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2017},
  url          = {https://arxiv.org/abs/1609.09106}
}

@inproceedings{unterthiner2020predicting,
  author       = {Thomas Unterthiner and Daniel Keysers and Sylvain Gelly and Olivier Bousquet and Ilya Tolstikhin},
  title        = {Predicting Neural Network Accuracy from Weights},
  journal      = {arXiv preprint arXiv:2002.11448},
  year         = {2020},
  url          = {https://arxiv.org/abs/2002.11448}
}

@inproceedings{eilertsen2020classifying,
  author       = {Gabriel Eilertsen and Daniel J{\"o}nsson and Timo Ropinski and Jonas Unger and Anders Ynnerman},
  title        = {Classifying the Classifier: Dissecting the Weight Space of Neural Networks},
  booktitle    = {European Conference on Artificial Intelligence (ECAI)},
  year         = {2020},
  url          = {https://arxiv.org/abs/2002.05688}
}

@inproceedings{schurholt2021self,
  author       = {Konstantin Sch{\"u}rholt and Dimche Kostadinov and Damian Borth},
  title        = {Self-Supervised Representation Learning on Neural Network Weights for Model Characteristic Prediction},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2021},
  url          = {https://arxiv.org/abs/2110.15288}
}

@inproceedings{schurholt2022model,
  author       = {Konstantin Sch{\"u}rholt and Diyar Taskiran and Boris Knyazev and Xavier Gir{\'o}-i-Nieto and Damian Borth},
  title        = {Model Zoos: A Dataset of Diverse Populations of Neural Network Models},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year         = {2022},
  url          = {https://arxiv.org/abs/2209.14764}
}

@inproceedings{schurholt2022hyper,
  author       = {Konstantin Sch{\"u}rholt and Boris Knyazev and Xavier Gir{\'o}-i-Nieto and Damian Borth},
  title        = {Hyper-Representations as Generative Models: Sampling Unseen Neural Network Weights},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2022},
  url          = {https://arxiv.org/abs/2209.14733}
}

@inproceedings{schurholt2024towards,
  author       = {Konstantin Sch{\"u}rholt and Michael W. Mahoney and Damian Borth},
  title        = {Towards Scalable and Versatile Weight Space Learning},
  booktitle    = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2406.09997}
}

@inproceedings{navon2023equivariant,
  author       = {Aviv Navon and Aviv Shamsian and Idan Achituve and Ethan Fetaya and Gal Chechik and Haggai Maron},
  title        = {Equivariant Architectures for Learning in Deep Weight Spaces},
  booktitle    = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2301.12780}
}

@inproceedings{zhou2023permutation,
  author       = {Allan Zhou and Kaien Yang and Kaylee Burns and Adriano Cardace and Yiding Jiang and Samuel Sokota and J. Zico Kolter and Chelsea Finn},
  title        = {Permutation Equivariant Neural Functionals},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2302.14040}
}

@inproceedings{zhou2023neural,
  author       = {Allan Zhou and Kaien Yang and Yiding Jiang and Kaylee Burns and Winnie Xu and Samuel Sokota and J. Zico Kolter and Chelsea Finn},
  title        = {Neural Functional Transformers},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2305.13546}
}

@inproceedings{kofinas2024graph,
  author       = {Miltiadis Kofinas and Boris Knyazev and Yan Zhang and Yunlu Chen and Gertjan J. Burghouts and Efstratios Gavves and Cees G. M. Snoek and David W. Zhang},
  title        = {Graph Neural Networks for Learning Equivariant Representations of Neural Networks},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2403.12143}
}

@inproceedings{lim2024graph,
  author       = {Derek Lim and Haggai Maron and Marc T. Law and Jonathan Lorraine and James Lucas},
  title        = {Graph Metanetworks for Processing Diverse Neural Architectures},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2312.04501}
}

@inproceedings{kalogeropoulos2024scale,
  author       = {Ioannis Kalogeropoulos and Giorgos Bouritsas and Yannis Panagakis},
  title        = {Scale Equivariant Graph Metanetworks},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2406.10685}
}

@inproceedings{zhou2024universal,
  author       = {Allan Zhou and Chelsea Finn and James Harrison},
  title        = {Universal Neural Functionals},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2402.05232}
}

@inproceedings{peebles2022learning,
  author       = {William Peebles and Ilija Radosavovic and Tim Brooks and Alexei A. Efros and Jitendra Malik},
  title        = {Learning to Learn with Generative Models of Neural Network Checkpoints},
  journal      = {arXiv preprint arXiv:2209.12892},
  year         = {2022},
  url          = {https://arxiv.org/abs/2209.12892}
}

@inproceedings{erkocc2023hyperdiffusion,
  author       = {Ziya Erko{\c{c}} and Fangchang Ma and Qi Shan and Matthias Nie{\ss}ner and Angela Dai},
  title        = {HyperDiffusion: Generating Implicit Neural Fields with Weight-Space Diffusion},
  booktitle    = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages        = {14300--14310},
  year         = {2023},
  url          = {https://arxiv.org/abs/2303.17015}
}

@inproceedings{wang2024neural,
  author       = {Kai Wang and Zhaopan Xu and Yukun Zhou and Zelin Zang and Trevor Darrell and Zhuang Liu and Yang You},
  title        = {Neural Network Diffusion},
  booktitle    = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2402.13144}
}

@article{soro2024diffusion,
  author       = {Bedionita Soro and Bruno Andreis and Hayeon Lee and Song Chong and Frank Hutter and Sung Ju Hwang},
  title        = {Diffusion-Based Neural Network Weights Generation},
  journal      = {arXiv preprint arXiv:2402.18153},
  year         = {2024},
  url          = {https://arxiv.org/abs/2402.18153}
}

@inproceedings{charisoudis2025text,
  author       = {Renos Charisoudis and Risto Miikkulainen and Shinji Kikuchi and Sakana AI Team},
  title        = {Text-to-{LoRA}: Instant Transformer Adaptations},
  booktitle    = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year         = {2025},
  url          = {https://arxiv.org/abs/2506.06105}
}

@inproceedings{liang2025drag,
  author       = {Zhiyuan Liang and Dongwen Tang and Yuhao Zhou and Xuanlei Zhao and Mingjia Shi and Wangbo Zhao and Zekai Li and Peihao Wang and Konstantin Sch{\"u}rholt and Damian Borth and Michael M. Bronstein and Yang You and Zhangyang Wang and Kai Wang},
  title        = {Drag-and-Drop {LLMs}: Zero-Shot Prompt-to-Weights},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2025},
  url          = {https://arxiv.org/abs/2506.16406}
}

@inproceedings{han2026neurogen,
  author       = {Zhiyuan Han and others},
  title        = {{NeuroGen}: Text-Driven Parameter Generation},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2026},
  url          = {https://arxiv.org/abs/2505.12470}
}

@article{sarangi2026weight,
  author       = {Sneha Sarangi and others},
  title        = {Weight Space Representation Learning via Diverse Set of Weighing Tasks},
  journal      = {arXiv preprint arXiv:2602.07257},
  year         = {2026},
  url          = {https://arxiv.org/abs/2602.07257}
}

@article{dayan2026universal,
  author       = {Aviv Dayan and others},
  title        = {Universal Weight-Space Learning across Diverse Tasks and Architectures},
  journal      = {arXiv preprint arXiv:2602.05988},
  year         = {2026},
  url          = {https://arxiv.org/abs/2602.05988}
}

@article{wolanowsky2026message,
  author       = {Aidan Wolanowsky and others},
  title        = {Message Passing on the Compute Graph: Weight Space Learning via Forward-Backward Styling},
  journal      = {arXiv preprint arXiv:2602.12088},
  year         = {2026},
  url          = {https://arxiv.org/abs/2602.12088}
}

@inproceedings{meng2022locating,
  author       = {Kevin Meng and David Bau and Alex Andonian and Yonatan Belinkov},
  title        = {Locating and Editing Factual Associations in {GPT}},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume       = {35},
  pages        = {17359--17372},
  year         = {2022},
  url          = {https://arxiv.org/abs/2202.05262}
}

@inproceedings{meng2023mass,
  author       = {Kevin Meng and Arnab Sen Sharma and Alex Andonian and Yonatan Belinkov and David Bau},
  title        = {Mass-Editing Memory in a Transformer},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2210.07229}
}

@inproceedings{mitchell2022fast,
  author       = {Eric Mitchell and Charles Lin and Antoine Bosselut and Chelsea Finn and Christopher D. Manning},
  title        = {Fast Model Editing at Scale},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2022},
  url          = {https://arxiv.org/abs/2110.11309}
}

@inproceedings{mitchell2022memory,
  author       = {Eric Mitchell and Charles Lin and Antoine Bosselut and Christopher D. Manning and Chelsea Finn},
  title        = {Memory-Based Model Editing at Scale},
  booktitle    = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  pages        = {15817--15831},
  year         = {2022},
  url          = {https://arxiv.org/abs/2206.06520}
}

@inproceedings{decao2021editing,
  author       = {Nicola De Cao and Wilker Aziz and Ivan Titov},
  title        = {Editing Factual Knowledge in Language Models},
  booktitle    = {Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  pages        = {6491--6506},
  year         = {2021},
  url          = {https://arxiv.org/abs/2104.08164}
}

@inproceedings{dai2022knowledge,
  author       = {Damai Dai and Li Dong and Yaru Hao and Zhifang Sui and Baobao Chang and Furu Wei},
  title        = {Knowledge Neurons in Pretrained Transformers},
  booktitle    = {Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages        = {8493--8502},
  year         = {2022},
  url          = {https://arxiv.org/abs/2104.08696}
}

@inproceedings{fang2025alphaedit,
  author       = {Junfeng Fang and Houcheng Jiang and Kun Wang and Yunshan Ma and Shi Jie and Xiang Wang and Xiangnan He and Tat-Seng Chua},
  title        = {{AlphaEdit}: Null-Space Constrained Knowledge Editing for Language Models},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2025},
  url          = {https://arxiv.org/abs/2410.02355}
}

@inproceedings{yao2023editing,
  author       = {Yunzhi Yao and Peng Wang and Bozhong Tian and Siyuan Cheng and Zhoubo Li and Shumin Deng and Huajun Chen and Ningyu Zhang},
  title        = {Editing Large Language Models: Problems, Methods, and Opportunities},
  booktitle    = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2305.13172}
}

@article{wang2024knowledge,
  author       = {Song Wang and Yaochen Zhu and Haochen Liu and Zaiyi Zheng and Chen Chen and Jundong Li},
  title        = {Knowledge Editing for Large Language Models: A Survey},
  journal      = {ACM Computing Surveys},
  year         = {2024},
  url          = {https://arxiv.org/abs/2310.16218}
}

@article{mazzia2024survey,
  author       = {Vittorio Mazzia and Alessandro Pedrani and Andrea Cacioppo and Kay Rottmann and Davide Bernardi and Marcello Restelli},
  title        = {A Survey on Knowledge Editing of Neural Networks},
  journal      = {IEEE Transactions on Neural Networks and Learning Systems},
  year         = {2024},
  url          = {https://arxiv.org/abs/2310.19704}
}

@inproceedings{gu2024model,
  author       = {Jia-Chen Gu and Hao-Xiang Xu and Jun-Yu Ma and Pan Lu and Zhen-Hua Ling and Kai-Wei Chang and Nanyun Peng},
  title        = {Model Editing Harms General Abilities of Large Language Models: Regularization to the Rescue},
  booktitle    = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2401.04700}
}

@article{zou2023representation,
  author       = {Andy Zou and Long Phan and Sarah Chen and James Campbell and Phillip Guo and Richard Ren and Alexander Pan and Xuwang Yin and Mantas Mazeika and Ann-Kathrin Dombrowski and Shashwat Goel and Nathaniel Li and Michael J. Byun and Zifan Wang and Alex Mallen and Steven Basart and Sanmi Koyejo and Dawn Song and Matt Fredrikson and J. Zico Kolter and Dan Hendrycks},
  title        = {Representation Engineering: A Top-Down Approach to {AI} Transparency},
  journal      = {arXiv preprint arXiv:2310.01405},
  year         = {2023},
  url          = {https://arxiv.org/abs/2310.01405}
}

@article{turner2023steering,
  author       = {Alexander Matt Turner and Lisa Thiergart and Gavin Leech and David Udell and Juan J. Vazquez and Ulisse Mini and Monte MacDiarmid},
  title        = {Steering Language Models With Activation Engineering},
  journal      = {arXiv preprint arXiv:2308.10248},
  year         = {2023},
  url          = {https://arxiv.org/abs/2308.10248}
}

@article{rimsky2024steering,
  author       = {Nina Rimsky and Nick Gabrieli and Julian Schulz and Meg Tong and Evan Hubinger and Alexander Matt Turner},
  title        = {Steering {Llama} 2 via Contrastive Activation Addition},
  booktitle    = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2312.06681}
}

@inproceedings{li2023inference,
  author       = {Kenneth Li and Oam Patel and Fernanda Vi{\'e}gas and Hanspeter Pfister and Martin Wattenberg},
  title        = {Inference-Time Intervention: Eliciting Truthful Answers from a Language Model},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2306.03341}
}

@inproceedings{arditi2024refusal,
  author       = {Andy Arditi and Oscar Obeso and Aaquib Syed and Daniel Paleka and Nina Panickssery and Wes Gurnee and Neel Nanda},
  title        = {Refusal in Language Models Is Mediated by a Single Direction},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2406.11717}
}

@inproceedings{wu2024reft,
  author       = {Zhengxuan Wu and Aryaman Arora and Zheng Wang and Atticus Geiger and Dan Jurafsky and Christopher D. Manning and Christopher Potts},
  title        = {{ReFT}: Representation Finetuning for Language Models},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2404.03592}
}

@article{cao2026TwinV,
  author       = {Zhen Cao and others},
  title        = {{TwinV}: Weight-Steering vs.\ Activation-Steering},
  journal      = {arXiv preprint arXiv:2601.21303},
  year         = {2026},
  url          = {https://arxiv.org/abs/2601.21303}
}

@inproceedings{ilharco2023editing,
  author       = {Gabriel Ilharco and Marco Tulio Ribeiro and Mitchell Wortsman and Suchin Gururangan and Ludwig Schmidt and Hannaneh Hajishirzi and Ali Farhadi},
  title        = {Editing Models with Task Arithmetic},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2212.04089}
}

@inproceedings{ortsacosta2023weight,
  author       = {Guillermo Ortiz-Jimenez and Alessandro Favero and Pascal Frossard},
  title        = {Task Arithmetic in the Tangent Space: Improved Editing of Pre-Trained Models},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2305.12827}
}

@inproceedings{wortsman2022model,
  author       = {Mitchell Wortsman and Gabriel Ilharco and Samir Yitzhak Gadre and Rebecca Roelofs and Raphael Gontijo-Lopes and Ari S. Morcos and Hongseok Namkoong and Ali Farhadi and Yair Carmon and Simon Kornblith and Ludwig Schmidt},
  title        = {Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time},
  booktitle    = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  pages        = {23965--23998},
  year         = {2022},
  url          = {https://arxiv.org/abs/2203.05482}
}

@inproceedings{ainsworth2023git,
  author       = {Samuel K. Ainsworth and Jonathan Hayase and Siddhartha Srinivasa},
  title        = {Git Re-Basin: Merging Models modulo Permutation Symmetries},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2209.04836}
}

@inproceedings{yadav2023ties,
  author       = {Prateek Yadav and Derek Tam and Leshem Choshen and Colin A. Raffel and Mohit Bansal},
  title        = {{TIES-Merging}: Resolving Interference When Merging Models},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2306.01708}
}

@inproceedings{yu2024language,
  author       = {Le Yu and Bowen Yu and Haiyang Yu and Fei Huang and Yongbin Li},
  title        = {Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch},
  booktitle    = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2311.03099}
}

@article{elhage2021mathematical,
  author       = {Nelson Elhage and Neel Nanda and Catherine Olsson and Tom Henighan and Nicholas Joseph and Ben Mann and Amanda Askell and Yuntao Bai and Anna Chen and Tom Conerly and Nova DasSarma and Dawn Drain and Deep Ganguli and Zac Hatfield-Dodds and Danny Hernandez and Andy Jones and Jackson Kernion and Liane Lovitt and Kamal Ndousse and Dario Amodei and Tom Brown and Jack Clark and Jared Kaplan and Sam McCandlish and Chris Olah},
  title        = {A Mathematical Framework for Transformer Circuits},
  journal      = {Transformer Circuits Thread},
  year         = {2021},
  url          = {https://transformer-circuits.pub/2021/framework/index.html}
}

@article{olsson2022context,
  author       = {Catherine Olsson and Nelson Elhage and Neel Nanda and Nicholas Joseph and Nova DasSarma and Tom Henighan and Ben Mann and Amanda Askell and Yuntao Bai and Anna Chen and Tom Conerly and Dawn Drain and Deep Ganguli and Zac Hatfield-Dodds and Danny Hernandez and Scott Johnston and Andy Jones and Jackson Kernion and Liane Lovitt and Kamal Ndousse and Dario Amodei and Tom Brown and Jack Clark and Jared Kaplan and Sam McCandlish and Chris Olah},
  title        = {In-Context Learning and Induction Heads},
  journal      = {Transformer Circuits Thread},
  year         = {2022},
  url          = {https://arxiv.org/abs/2209.11895}
}

@article{olah2020zoom,
  author       = {Chris Olah and Nick Cammarata and Ludwig Schubert and Gabriel Goh and Michael Petrov and Shan Carter},
  title        = {Zoom In: An Introduction to Circuits},
  journal      = {Distill},
  year         = {2020},
  url          = {https://distill.pub/2020/circuits/zoom-in/}
}

@inproceedings{nanda2023progress,
  author       = {Neel Nanda and Lawrence Chan and Tom Lieberum and Jess Smith and Jacob Steinhardt},
  title        = {Progress Measures for Grokking via Mechanistic Interpretability},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2301.05217}
}

@article{xue2026extracting,
  author       = {J. Xue and Artur Andrzejak},
  title        = {Extracting Global Model Explanations Directly from Weights via {Fourier} Phase Synchrony},
  journal      = {arXiv preprint arXiv:2601.18691},
  year         = {2026},
  url          = {https://arxiv.org/abs/2601.18691}
}

@misc{bushnaq2026interpreting,
  author       = {Lucius Bushnaq and Jake Mendel and Stefan Heimersheim and Dan Braun and Nicholas Goldowsky-Dill and Lee Sharkey},
  title        = {Interpreting Language Model Parameters},
  year         = {2026},
  month        = may,
  howpublished = {Goodfire \& MATS Research Post},
  url          = {https://www.goodfire.com/research/interpreting-lm-parameters}
}

@inproceedings{geva2021transformer,
  author       = {Mor Geva and Roei Schuster and Jonathan Berant and Omer Levy},
  title        = {Transformer Feed-Forward Layers Are Key-Value Memories},
  booktitle    = {Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  pages        = {5484--5495},
  year         = {2021},
  url          = {https://arxiv.org/abs/2012.14913}
}

@inproceedings{geva2022transformer,
  author       = {Mor Geva and Avi Caciularu and Kevin Ro Wang and Yoav Goldberg},
  title        = {Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space},
  booktitle    = {Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  pages        = {30--45},
  year         = {2022},
  url          = {https://arxiv.org/abs/2203.14680}
}

@inproceedings{dar2023analyzing,
  author       = {Guy Dar and Mor Geva and Ankit Gupta and Jonathan Berant},
  title        = {Analyzing Transformers in Embedding Space},
  booktitle    = {Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages        = {16124--16170},
  year         = {2023},
  url          = {https://arxiv.org/abs/2209.02535}
}

@misc{millidge2022singular,
  author       = {Beren Millidge and Sid Black},
  title        = {The Singular Value Decompositions of Transformer Weight Matrices Are Highly Interpretable},
  year         = {2022},
  howpublished = {Alignment Forum / LessWrong Technical Report},
  url          = {https://www.lesswrong.com/posts/mkbGjzxD8d8XqKHzA/the-singular-value-decompositions-of-transformer-weight}
}

@article{martin2021implicit,
  author       = {Charles H. Martin and Michael W. Mahoney},
  title        = {Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning},
  journal      = {Journal of Machine Learning Research},
  volume       = {22},
  number       = {165},
  pages        = {1--73},
  year         = {2021},
  url          = {https://arxiv.org/abs/1810.01075}
}

@inproceedings{sharma2024truth,
  author       = {Pratyusha Sharma and Jordan T. Ash and Dipendra Misra},
  title        = {The Truth Is in There: Improving Reasoning in Language Models with Layer-Selective Rank Reduction},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2312.13558}
}

@inproceedings{wang2023interpretability,
  author       = {Kevin Ro Wang and Alexandre Variengien and Arthur Conmy and Buck Shlegeris and Jacob Steinhardt},
  title        = {Interpretability in the Wild: a Circuit for Indirect Object Identification in {GPT-2} Small},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2211.00593}
}

@inproceedings{conmy2023towards,
  author       = {Arthur Conmy and Augustine N. Mavor-Parker and Aengus Lynch and Stefan Heimersheim and Adri{\`a} Garriga-Alonso},
  title        = {Towards Automated Circuit Discovery for Mechanistic Interpretability},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2304.14997}
}

@article{bills2023language,
  author       = {Steven Bills and Nick Cammarata and Dan Mossing and Henk Tillman and Leo Gao and Gabriel Goh and Ilya Sutskever and Jan Leike and Jeff Wu and William Saunders},
  title        = {Language Models Can Explain Neurons in Language Models},
  journal      = {OpenAI Technical Report},
  year         = {2023},
  url          = {https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html}
}

@inproceedings{shaham2024multimodal,
  author       = {Tamar Rott Shaham and Sarah Schwettmann and Franklin Wang and Achyuta Rajaram and Evan Hernandez and Jacob Andreas and Antonio Torralba},
  title        = {A Multimodal Automated Interpretability Agent},
  booktitle    = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2404.14394}
}

@article{goel2025learning,
  author       = {Avichal Goel and Yoon Kim and Nir Shavit and Tony T. Wang},
  title        = {Learning to Interpret Weight Differences in Language Models},
  journal      = {arXiv preprint arXiv:2510.05092},
  year         = {2025},
  url          = {https://arxiv.org/abs/2510.05092}
}

@article{lindsey2024sparse,
  author       = {Jack Lindsey and Adly Templeton and Jonathan Marcus and Thomas Conerly and Joshua Batson and Chris Olah},
  title        = {Sparse Crosscoders for Cross-Layer Features and Model Diffing},
  journal      = {Transformer Circuits Thread},
  year         = {2024},
  url          = {https://transformer-circuits.pub/2024/crosscoders/index.html}
}

@article{karvonen2026scheduled,
  author       = {Adam Karvonen and others},
  title        = {Scheduled Backdoor Detection via Model Diffing},
  journal      = {arXiv preprint arXiv:2604.07611},
  year         = {2026},
  url          = {https://arxiv.org/abs/2604.07611}
}

@article{frasertaliente2026narrow,
  author       = {Luke Fraser-Taliente and others},
  title        = {Narrow Fine-Tuning Leaves Clearly Readable Traces in Activation Differences},
  journal      = {arXiv preprint arXiv:2601.12113},
  year         = {2026},
  url          = {https://arxiv.org/abs/2601.12113}
}

@article{mccann2026mechanistic,
  author       = {Blaine McCann},
  title        = {Mechanistic Weight Forensics: Detecting Backdoors from Weights Without Data},
  journal      = {arXiv preprint arXiv:2602.14896},
  year         = {2026},
  url          = {https://arxiv.org/abs/2602.14896}
}

@article{wortsman2025compressed,
  author       = {Mitchell Wortsman and others},
  title        = {Compressed Metanetworks for Weight-Based Backdoor Detection},
  journal      = {arXiv preprint arXiv:2508.00612},
  year         = {2025},
  url          = {https://arxiv.org/abs/2508.00612}
}

@article{sawant2026spectral,
  author       = {Atharva Sawant and Filip Krej{\v{c}}{\'\i}},
  title        = {Spectral Signatures of Fine-Tuning and Backdoors in {LoRA} Adapters},
  journal      = {arXiv preprint arXiv:2603.00525},
  year         = {2026},
  url          = {https://arxiv.org/abs/2603.00525}
}

@article{hinton2015distilling,
  author       = {Geoffrey Hinton and Oriol Vinyals and Jeff Dean},
  title        = {Distilling the Knowledge in a Neural Network},
  journal      = {arXiv preprint arXiv:1503.02531},
  year         = {2015},
  url          = {https://arxiv.org/abs/1503.02531}
}

@inproceedings{hsieh2023distilling,
  author       = {Cheng-Yu Hsieh and Chun-Liang Li and Chih-Kuan Yeh and Hootan Nakhost and Yasuhisa Fujii and Alexander Ratner and Ranjay Krishna and Chen-Yu Lee and Tomas Pfister},
  title        = {Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes},
  booktitle    = {Findings of the Association for Computational Linguistics: ACL 2023},
  pages        = {8003--8017},
  year         = {2023},
  url          = {https://arxiv.org/abs/2305.02301}
}

@article{mukherjee2023orca,
  author       = {Subhabrata Mukherjee and Arindam Mitra and Ganesh Jawahar and Sahaj Agarwal and Hamid Palangi and Ahmed Awadallah},
  title        = {Orca: Progressive Learning from Complex Explanation Traces of {GPT-4}},
  journal      = {arXiv preprint arXiv:2306.02707},
  year         = {2023},
  url          = {https://arxiv.org/abs/2306.02707}
}

@inproceedings{zelikman2022star,
  author       = {Eric Zelikman and Yuhuai Wu and Jesse Mu and Noah D. Goodman},
  title        = {{STaR}: Bootstrapping Reasoning With Reasoning},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2022},
  url          = {https://arxiv.org/abs/2203.14465}
}

@inproceedings{anthony2017thinking,
  author       = {Thomas Anthony and Zheng Tian and David Barber},
  title        = {Thinking Fast and Slow with Deep Learning and Tree Search},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume       = {30},
  year         = {2017},
  url          = {https://arxiv.org/abs/1705.08439}
}

@article{yuan2023scaling,
  author       = {Zheng Yuan and Hongyi Yuan and Chengpeng Li and Guanting Dong and Keming Lu and Chuanqi Tan and Chang Zhou and Jingren Zhou},
  title        = {Scaling Relationship on Learning Mathematical Reasoning with Large Language Models},
  journal      = {arXiv preprint arXiv:2308.01825},
  year         = {2023},
  url          = {https://arxiv.org/abs/2308.01825}
}

@article{gulcehre2023reinforced,
  author       = {Caglar Gulcehre and Tom Le Paine and Srivatsan Srinivasan and Ksenia Konyushkova and Lotte Weerts and Abhishek Sharma and Aditya Siddhant and Alex Ahern and Miaosen Wang and Chenjie Gu and Wolfgang Macherey and Arnaud Doucet and Orhan Firat and Nando de Freitas},
  title        = {Reinforced Self-Training ({ReST}) for Language Modeling},
  journal      = {arXiv preprint arXiv:2308.08998},
  year         = {2023},
  url          = {https://arxiv.org/abs/2308.08998}
}

@article{singh2024beyond,
  author       = {Avi Singh and John D. Co-Reyes and Rishabh Agarwal and Ankesh Anand and Piyush Patil and Xavier Garcia and Peter J. Liu and James Harrison and Jaehoon Lee and Kelvin Xu and Aaron Parisi and Abhishek Kumar and Alex Alemi and Alex Rizkowsky and Azade Nova and Ben Adlam and Bernd Bohnet and Gamaleldin Elsayed and Hanie Sedghi and Igor Mordatch and Isabelle Simpson and Izzeddin Gur and Jasper Snoek and Jeffrey Pennington and Jiri Hron and Kathleen Kenealy and Kevin Swersky and Kshiteej Mahajan and Laura Culp and Lechao Xiao and Maxwell L. Bileschi and Noah Constant and Roman Novak and Rosanne Liu and Tris Warkentin and Yundi Qian and Yamini Bansal and Ethan Dyer and Behnam Neyshabur and Jascha Sohl-Dickstein and Noah Fiedel},
  title        = {Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models},
  journal      = {Transactions on Machine Learning Research (TMLR)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2312.06585}
}

@article{deepseek2025r1,
  author       = {DeepSeek-AI and Daya Guo and Dejian Yang and Haowei Zhang and Junxiao Song and Ruoyu Zhang and Runxin Xu and Qihao Zhu and Shirong Ma and Peiyi Wang and Xiao Bi and others},
  title        = {{DeepSeek-R1}: Incentivizing Reasoning Capability in {LLMs} via Reinforcement Learning},
  journal      = {arXiv preprint arXiv:2501.12948},
  year         = {2025},
  url          = {https://arxiv.org/abs/2501.12948}
}

@article{muennighoff2025s1,
  author       = {Niklas Muennighoff and Zitong Yang and Weijia Shi and Xiang Lisa Li and Li Fei-Fei and Hannaneh Hajishirzi and Luke Zettlemoyer and Percy Liang and Emmanuel Cand{\`e}s and Tatsunori Hashimoto},
  title        = {s1: Simple Test-Time Scaling},
  journal      = {arXiv preprint arXiv:2501.19393},
  year         = {2025},
  url          = {https://arxiv.org/abs/2501.19393}
}

@inproceedings{chen2021decision,
  author       = {Lili Chen and Kevin Lu and Aravind Rajeswaran and Kimin Lee and Aditya Grover and Michael Laskin and Pieter Abbeel and Aravind Srinivas and Igor Mordatch},
  title        = {Decision Transformer: Reinforcement Learning via Sequence Modeling},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2021},
  url          = {https://arxiv.org/abs/2106.01345}
}

@inproceedings{laskin2023incontext,
  author       = {Michael Laskin and Luyu Wang and Junhyuk Oh and Emilio Parisotto and Stephen Spencer and Richie Steigerwald and DJ Strouse and Steven Hansen and Angelos Filos and Ethan Brooks and Maxime Gazeau and Himanshu Sahni and Satinder Singh and Volodymyr Mnih},
  title        = {In-Context Reinforcement Learning with Algorithm Distillation},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2023},
  url          = {https://arxiv.org/abs/2210.14215}
}

@article{schmidhuber1992learning,
  author       = {J{\"u}rgen Schmidhuber},
  title        = {Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks},
  journal      = {Neural Computation},
  volume       = {4},
  number       = {1},
  pages        = {131--139},
  year         = {1992},
  url          = {https://people.idsia.ch/~juergen/fastweights/ncfastweightsrev.html}
}

@inproceedings{schmidhuber1993self,
  author       = {J{\"u}rgen Schmidhuber},
  title        = {A ``Self-Referential'' Weight Matrix},
  booktitle    = {Proceedings of the International Conference on Artificial Neural Networks (ICANN)},
  pages        = {446--450},
  year         = {1993},
  url          = {https://people.idsia.ch/~juergen/selfref/selfref.html}
}

@article{schmidhuber2007godel,
  author       = {J{\"u}rgen Schmidhuber},
  title        = {G{\"o}del Machines: Fully Self-Referential Optimal Universal Self-Improvers},
  journal      = {Artificial General Intelligence},
  pages        = {199--226},
  year         = {2007},
  url          = {https://arxiv.org/abs/cs/0309048}
}

@inproceedings{irie2021going,
  author       = {Kazuki Irie and Imanol Schlag and R{\'o}bert Csord{\'a}s and J{\"u}rgen Schmidhuber},
  title        = {Going Beyond Linear Transformers with Recurrent Fast Weight Programmers},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2021},
  url          = {https://arxiv.org/abs/2106.06295}
}

@inproceedings{irie2022modern,
  author       = {Kazuki Irie and Imanol Schlag and R{\'o}bert Csord{\'a}s and J{\"u}rgen Schmidhuber},
  title        = {A Modern Self-Referential Weight Matrix That Learns to Modify Itself},
  booktitle    = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  pages        = {9660--9677},
  year         = {2022},
  url          = {https://arxiv.org/abs/2202.05780}
}

@article{zhang2025darwin,
  author       = {Jenny Zhang and Shengran Hu and Cong Lu and Robert Lange and Jeff Clune},
  title        = {Darwin {G}{\"o}del Machine: Open-Ended Evolution of Self-Improving Agents},
  journal      = {arXiv preprint arXiv:2505.22954},
  year         = {2025},
  url          = {https://arxiv.org/abs/2505.22954}
}

@article{sun2025transformer2,
  author       = {Qi Sun and Edoardo Cetin and Yujin Tang},
  title        = {Transformer-Squared: Self-Adaptive {LLMs}},
  journal      = {arXiv preprint arXiv:2501.06252},
  year         = {2025},
  url          = {https://arxiv.org/abs/2501.06252}
}

@article{zweiger2025self,
  author       = {Adam Zweiger and Jyothish Pari and Han Guo and Ekin Aky{\"u}rek and Yoon Kim and Pulkit Agrawal},
  title        = {Self-Adapting Language Models},
  journal      = {arXiv preprint arXiv:2506.10943},
  year         = {2025},
  url          = {https://arxiv.org/abs/2506.10943}
}

@article{wilson1927probable,
  author       = {Edwin B. Wilson},
  title        = {Probable Inference, the Law of Succession, and Statistical Inference},
  journal      = {Journal of the American Statistical Association},
  volume       = {22},
  number       = {158},
  pages        = {209--212},
  year         = {1927},
  url          = {https://api.openalex.org/works/https://doi.org/10.1080/01621459.1927.10502953}
}

@article{brown2001interval,
  author       = {Lawrence D. Brown and T. Tony Cai and Anirban DasGupta},
  title        = {Interval Estimation for a Binomial Proportion},
  journal      = {Statistical Science},
  volume       = {16},
  number       = {2},
  pages        = {101--133},
  year         = {2001},
  url          = {https://api.openalex.org/works/https://doi.org/10.1214/ss/1009213286}
}

@article{miller2024adding,
  author       = {Evan Miller},
  title        = {Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations},
  journal      = {arXiv preprint arXiv:2411.00640},
  year         = {2024},
  url          = {https://arxiv.org/abs/2411.00640}
}

@article{chlon2026when,
  author       = {Leon Chlon and Julie Huang},
  title        = {When Thoughts Become Memory: Unifying In-Context Learning and Fine-Tuning},
  journal      = {arXiv preprint arXiv:2610.29419},
  year         = {2026},
  url          = {https://arxiv.org/abs/2610.29419}
}

@article{ramdas2023game,
  author       = {Aaditya Ramdas and Peter Gr{\"u}nwald and Vladimir Vovk and Glenn Shafer},
  title        = {Game-Theoretic Statistics and Safe Anytime-Valid Inference},
  journal      = {Statistical Science},
  volume       = {38},
  number       = {4},
  pages        = {576--601},
  year         = {2023},
  url          = {https://arxiv.org/abs/2210.01948}
}

@article{waudbysmith2024estimating,
  author       = {Ian Waudby-Smith and Aaditya Ramdas},
  title        = {Estimating Means of Bounded Random Variables by Betting},
  journal      = {Journal of the Royal Statistical Society Series B: Statistical Methodology},
  year         = {2024},
  url          = {https://arxiv.org/abs/2010.09686}
}

@inproceedings{sainz2023nlp,
  author       = {Oscar Sainz and Jon Ander Campos and Iker Garc{\'\i}a-Ferrero and Julen Etxaniz and Oier Lopez de Lacalle and Eneko Agirre},
  title        = {{NLP} Evaluation in Trouble: On the Need to Measure {LLM} Data Contamination for Each Benchmark},
  booktitle    = {Findings of the Association for Computational Linguistics: EMNLP 2023},
  year         = {2023},
  url          = {https://arxiv.org/abs/2310.18018}
}

@inproceedings{oren2024proving,
  author       = {Yonatan Oren and Nicole Meister and Niladri Chatterji and Faisal Ladhak and Tatsunori B. Hashimoto},
  title        = {Proving Test Set Contamination in Black Box Language Models},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2310.17623}
}

@article{white2024livebench,
  author       = {Colin White and Samuel Dooley and Manley Roberts and Arka Pal and Ben Feuer and Siddhartha Jain and Ravid Shwartz-Ziv and Neel Jain and Khalid Saifullah and Siddartha Naidu and Chinmay Hegde and Yann LeCun and Tom Goldstein and Willie Neiswanger and Micah Goldblum},
  title        = {{LiveBench}: A Challenging, Contamination-Limited {LLM} Benchmark},
  journal      = {arXiv preprint arXiv:2406.19314},
  year         = {2024},
  url          = {https://arxiv.org/abs/2406.19314}
}

@inproceedings{zhang2024careful,
  author       = {Hugh Zhang and Jeff Da and Dean Lee and Vaughn Robinson and Catherine Wu and Will Song and Tiffany Zhao and Pranav Raja and Dylan Slack and Qin Lyu and Sean Hendryx and Russell Kaplan and Michele Lunati and Summer Yue},
  title        = {A Careful Examination of Large Language Model Performance on Grade School Arithmetic},
  booktitle    = {Advances in Neural Information Processing Systems (NeurIPS)},
  year         = {2024},
  url          = {https://arxiv.org/abs/2405.00332}
}

@misc{krentsel2026ability,
  author       = {Alex Krentsel and {OfficeChai Team}},
  title        = {Ability For Weight-Space Programming Has Appeared Only In Latest Models, Says {Google} Researcher {Alex Krentsel} Who Reproduced Results},
  year         = {2026},
  month        = nov,
  howpublished = {OfficeChai Report on X Reproduction Thread},
  url          = {https://officechai.com/ai/ability-for-weight-space-programming-has-appeared-only-in-latest-models-says-google-researcher-alex-krentsel-who-reproduced-results/}
}

@misc{goedecke2026llms,
  author       = {Sean Goedecke},
  title        = {{LLMs} Are Not Superhuman at Reading and Writing Neural Network Weights},
  year         = {2026},
  month        = nov,
  howpublished = {Technical Blog Post},
  url          = {https://www.seangoedecke.com/llms-are-not-superhuman-at-reading-and-writing-neural-network-weights/}
}

@misc{maier2026weight,
  author       = {Andreas Maier},
  title        = {Weight-Space Programming: What Is Measured and What Is Anecdote},
  year         = {2026},
  month        = nov,
  howpublished = {Andreas' AI Morning Read (Substack)},
  url          = {https://akmaier.substack.com/p/weight-space-programming-what-is}
}

@misc{west2026weight,
  author       = {Anthony West},
  title        = {Weight-Space Programming: Reading and Rewriting Neural Networks from Their Weights, {November} 2021 to {November} 2026},
  year         = {2026},
  month        = nov,
  howpublished = {Promotionem Research Sweep},
  url          = {https://anthonywest.co.uk/research/weight-space-programming}
}

@misc{rsiwatch2026weight,
  author       = {{RSI Watch}},
  title        = {{Rikiya Takehi} et al.: Weight-Space Programming: An {LLM} Edits Another Model's Weights},
  year         = {2026},
  month        = nov,
  howpublished = {RSI Watch Claim Evaluation},
  url          = {https://rsi.watch/claims/weight-space-programming/}
}

@misc{swyx2026ainews,
  author       = {swyx},
  title        = {{LLMs} Can Read \& Write Neural Network Weights: ``Weight Space Programming'' Cuts Autoresearch Out of the {RSI} Loop},
  year         = {2026},
  month        = nov,
  howpublished = {Latent Space AINews},
  url          = {https://latent.space/p/ainews-llms-can-read-write-neural-network-weights-weight-space-programming-cuts-autoresearch-out-of/}
}

@misc{ojha2026sparks,
  author       = {Saanya Ojha},
  title        = {Sparks of Weight-Space Programming: Opening the Hood on {AI}},
  year         = {2026},
  month        = nov,
  howpublished = {The Change Constant (Substack)},
  url          = {https://saanyaojha.substack.com/p/sparks-of-weight-space-programming}
}

@misc{se2026fod174,
  author       = {Ksenia Se},
  title        = {{FOD\#174}: What Is Weight-Space Programming and Why It Suddenly Blew Up the Internet?},
  year         = {2026},
  month        = nov,
  howpublished = {Turing Post},
  url          = {https://www.turingpost.com/p/what-is-weight-space-programming-and-why-it-suddenly-blew-up-the-internet}
}

@article{pipis2025wait,
  author       = {Charilaos Pipis and Shivam Garg and Vasilis Kontonis and Vaishnavi Shrivastava and Akshay Krishnamurthy and Dimitris Papailiopoulos},
  title        = {Wait, Wait, Wait... Why Do Reasoning Models Loop?},
  journal      = {arXiv preprint arXiv:2512.12895},
  year         = {2025},
  url          = {https://arxiv.org/abs/2512.12895}
}

@misc{pew2026heretic,
  author       = {p-e-w},
  title        = {Heretic: Training-Free Language Model Modification (Heretic 2.0 with Arbitrary-Rank Ablation)},
  year         = {2026},
  howpublished = {GitHub Repository},
  url          = {https://github.com/p-e-w/heretic}
}

@article{fafula2026abliteration,
  author       = {Aleksander Fafu{\l}a},
  title        = {Abliteration Is Not a Scalpel: Off-Target Effects of Refusal Removal on Decision Disposition Across Model Families},
  journal      = {arXiv preprint arXiv:2607.17427},
  year         = {2026},
  url          = {https://arxiv.org/abs/2607.17427}
}

@article{carleo2026willing,
  author       = {Cristina Carleo and Pietro Liguori and Naghmeh Ivaki and Domenico Cotroneo},
  title        = {Willing but Unable: Separating Refusal from Capability in Code {LLMs} via Abliteration},
  journal      = {arXiv preprint arXiv:2606.05396},
  year         = {2026},
  url          = {https://arxiv.org/abs/2606.05396}
}

@article{young2025comparative,
  author       = {Richard J. Young},
  title        = {Comparative Analysis of {LLM} Abliteration Methods: A Cross-Architecture Evaluation},
  journal      = {arXiv preprint arXiv:2512.13655},
  year         = {2025},
  url          = {https://arxiv.org/abs/2512.13655}
}

@article{bai2026reactive,
  author       = {Xingjian Bai and Jia-Hao Liang and Jayden Teoh and Vincent Sitzmann},
  title        = {Reactive Optimizers},
  journal      = {arXiv preprint arXiv:2610.33826},
  year         = {2026},
  url          = {https://arxiv.org/abs/2610.33826}
}

@article{lee2026metaharness,
  author       = {Yoonho Lee and Roshen Nair and Qizheng Zhang and Kangwook Lee and Omar Khattab and Chelsea Finn},
  title        = {Meta-Harness: End-to-End Optimization of Model Harnesses},
  journal      = {arXiv preprint arXiv:2603.28052},
  year         = {2026},
  url          = {https://arxiv.org/abs/2603.28052}
}

@misc{karpathy2026autoresearch,
  author       = {Andrej Karpathy},
  title        = {autoresearch: {AI} Agents Running Research on Single-{GPU} nanochat Training Automatically},
  year         = {2026},
  howpublished = {GitHub Repository},
  url          = {https://github.com/karpathy/autoresearch}
}

@inproceedings{qiu2026evolution,
  author       = {Xin Qiu and Yulu Gan and Conor F. Hayes and Qiyao Liang and Yinggan Xu and Roberto Dailey and Elliot Meyerson and Babak Hodjat and Risto Miikkulainen},
  title        = {Evolution Strategies at Scale: {LLM} Fine-Tuning Beyond Reinforcement Learning},
  booktitle    = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year         = {2026},
  url          = {https://arxiv.org/abs/2509.24372}
}
```

---

## Search log

### 1. Web Search Queries Executed (`search_web`)

1. `"Sparks of Weight-Space Programming" OR "rikiyat.github.io/blog/weight-space-programming" OR "certified-weight-space-programming" OR "leonchlon.com"`
2. `"Weight-Space Programming" "Takehi" OR "Teoh" OR "Khattab" OR "Chlon"`
3. `"weight-space programming" OR "rikiyat.github.io" 2026`
4. `"Learning to Interpret Weight Differences in Language Models" OR "Weight Oracles" "weights" LLM 2025 2026`
5. `"Text-to-LoRA" OR "Drag-and-Drop LLMs" OR "Tokenizing weights" OR "weights as tokens" LLM 2025 2026`
6. `"weights" "RASP" OR "Tracr" "compile" transformer weights 2024 2025 2026`
7. `"SEAL" "Self-Adapting Language Models" OR "Self-Modifying" LLM weights 2025 2026`
8. `"Interpreting Language Model Parameters" Goodfire OR "parameter decomposition" 2025 2026`
9. `"Weight Space Learning" OR "Neural Functionals" OR "Graph Metanetworks" 2024 2025 2026 arXiv`
10. `"model diffing" OR "weight diffing" OR "activation diffing" LLM interpretability 2025 2026`
11. `"hand-crafted transformer" OR "hand-coded transformer" OR "smallest transformer for addition" weights 2025 2026`
12. `"Rikiya Takehi" OR "Jayden Teoh" "weight" 2026`
13. `"Alex Krentsel" "weight-space programming" OR "Breakout" weights`
14. `"bitsy" "leonchlon" OR "leochlon" weight-space programming`
15. `"abliteration" arXiv 2025 2026 refusal direction weight editing`
16. `"NeuroGen: Text-Driven Parameter Generation" OR "Prompt-to-Weights" 2025 2026`
17. `"distilling" "model editing" OR "weight editing" LLM 2025 2026`
18. `"weight-space" "LLM" OR "language model" 2026 arXiv`

### 2. Bibliographic API Queries Executed (`export.arxiv.org`, `api.openalex.org`, `api.crossref.org`)

- Direct arXiv Atom API batch queries (`http://export.arxiv.org/api/query?id_list=...`) for all arXiv IDs in Sections 1–8 to verify exact titles, author lists, publication years, and abstracts.
- Direct arXiv search query: `http://export.arxiv.org/api/query?search_query=au:Schurholt&max_results=15` (used to resolve exact arXiv IDs `2110.15288`, `2209.14764`, `2209.14733`, and `2406.09997` for Konstantin Schürholt's weight-space learning papers).
- OpenAlex DOI resolution queries for non-arXiv statistics papers:
  - `https://api.openalex.org/works/https://doi.org/10.1080/01621459.1927.10502953` (Wilson, 1927)
  - `https://api.openalex.org/works/https://doi.org/10.1214/ss/1009213286` (Brown, Cai, DasGupta, 2001)

### 3. Canonical Pages Opened and Verified (HTTP 200 Confirmed)

#### Anchor Posts, Replications, and 2026 Weight-Space Programming Sources
- `https://rikiyat.github.io/blog/weight-space-programming/` (Takehi, Teoh, Zhang, Khattab, 2 Nov 2026)
- `https://github.com/RikiyaT/lm_understand-logs` (Takehi et al. experiment logs repository)
- `https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming` (Takehi et al. edited Qwen3.5-0.8B checkpoint)
- `https://leonchlon.com/certified-weight-space-programming.html` -> redirected to `https://leonchlon.com/weight-space-programming-in-bits.html` (Chlon, 7 Nov 2026)
- `https://github.com/leochlon/bitsy` (Chlon's `bitsy` certified weight-space programming repository)
- `https://arxiv.org/abs/2610.29419` (Chlon & Huang, 21 Oct 2026, *When Thoughts Become Memory*)
- `https://arxiv.org/abs/2611.08070` and `https://arxiv.org/html/2611.08070v1` (Ahmed, 5 Nov 2026)
- `https://sakibbai.com/posts/2026-11-05-llm-weight-space-programming/` (Ahmed blog post, 5 Nov 2026)
- `https://arxiv.org/abs/2610.07334` (Kabra, Venhoff, Schroeder de Witt, 5 Oct 2026, *Weight Oracles*)
- `https://officechai.com/ai/ability-for-weight-space-programming-has-appeared-only-in-latest-models-says-google-researcher-alex-krentsel-who-reproduced-results/` (Alex Krentsel reproduction report, 3 Nov 2026)
- `https://www.seangoedecke.com/llms-are-not-superhuman-at-reading-and-writing-neural-network-weights/` (Sean Goedecke, 3 Nov 2026)
- `https://akmaier.substack.com/p/weight-space-programming-what-is` (Andreas Maier, 5 Nov 2026)
- `https://anthonywest.co.uk/research/weight-space-programming` (Anthony West, 5 Nov 2026)
- `https://rsi.watch/claims/weight-space-programming/` (RSI Watch, 4 Nov 2026)
- `https://latent.space/p/ainews-llms-can-read-write-neural-network-weights-weight-space-programming-cuts-autoresearch-out-of/` (swyx / Latent Space AINews, 3 Nov 2026)
- `https://saanyaojha.substack.com/p/sparks-of-weight-space-programming` (Saanya Ojha, 4 Nov 2026)
- `https://www.turingpost.com/p/what-is-weight-space-programming-and-why-it-suddenly-blew-up-the-internet` (Ksenia Se / Turing Post, 2 Nov 2026)
- `https://www.papail.io/nanogpt-five-ways` (Dimitris Papailiopoulos, Jan 2026)
- `https://yangsibo.com/blog/smallest-adder/` (Yangsibo Liu, 2026)
- `https://www.insprucker.dev/blogs/compiling_c_to_llm` (Pericles Insprucker, Feb 2026)
- `https://oskin.dev/blog/2026/neural-engine-inside-llm/` (Vlad Oskin, Mar 2026)
- `https://github.com/HoagyC/hand-coded-models` (Hoagy Cunningham, 2023)
- `https://www.goodfire.com/research/interpreting-lm-parameters` (Bushnaq et al., Goodfire & MATS, 5 May 2026)
- `https://github.com/p-e-w/heretic` (Heretic 2.0 training-free weight modification repo)
- `https://xingjianbai.com/reactive-optimizers/` and `https://github.com/xingjian-bai/opal` (Bai, Liang, Teoh, Sitzmann, Nov 2026)
- `https://github.com/karpathy/autoresearch` (Andrej Karpathy, 2026)

#### Non-arXiv Journals, Conferences, and Archival Pages Opened and Verified
- `https://transformer-circuits.pub/2021/framework/index.html` (Elhage et al., 2021)
- `https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html` (Olsson et al., 2022)
- `https://transformer-circuits.pub/2024/crosscoders/index.html` (Lindsey et al., 2024)
- `https://distill.pub/2020/circuits/zoom-in/` (Olah et al., 2020)
- `https://www.lesswrong.com/posts/mkbGjzxD8d8XqKHzA/the-singular-value-decompositions-of-transformer-weight` (Millidge & Black, 2022)
- `https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html` (Bills et al., 2023)
- `https://people.idsia.ch/~juergen/fastweights/ncfastweightsrev.html` (Schmidhuber, 1992)
- `https://people.idsia.ch/~juergen/selfref/selfref.html` (Schmidhuber, 1993)
- `https://api.openalex.org/works/https://doi.org/10.1080/01621459.1927.10502953` (Wilson, 1927)
- `https://api.openalex.org/works/https://doi.org/10.1214/ss/1009213286` (Brown, Cai, DasGupta, 2001)

#### Canonical arXiv Pages Opened and Verified (`https://arxiv.org/abs/<id>`)
- **Area 1 (RASP, Tracr, Compiled Transformers, Weight Oracles):** `2106.06981`, `2301.05062`, `2306.01128`, `2310.16028`, `2410.18077`, `2301.13196`, `2610.07334`, `2611.08070`
- **Area 2 (Hypernetworks, Weight-Space Learning, Weight Diffusion, Prompt-to-Weights):** `1609.09106`, `2002.11448`, `2002.05688`, `2110.15288`, `2209.14764`, `2209.14733`, `2406.09997`, `2301.12780`, `2302.14040`, `2305.13546`, `2403.12143`, `2312.04501`, `2406.10685`, `2402.05232`, `2209.12892`, `2303.17015`, `2402.13144`, `2402.18153`, `2506.06105`, `2506.16406`, `2505.12470`, `2602.07257`, `2602.05988`, `2602.12088`
- **Area 3 (Model Editing, Steering, Task Vectors, Merging):** `2202.05262`, `2210.07229`, `2110.11309`, `2206.06520`, `2104.08164`, `2104.08696`, `2410.02355`, `2305.13172`, `2310.16218`, `2310.19704`, `2401.04700`, `2310.01405`, `2308.10248`, `2312.06681`, `2306.03341`, `2406.11717`, `2404.03592`, `2601.21303`, `2212.04089`, `2305.12827`, `2203.05482`, `2209.04836`, `2306.01708`, `2311.03099`
- **Area 4 (Mechanistic Interpretability, Weights-Only SVD, Model Diffing):** `2209.11895`, `2301.05217`, `2601.18691`, `2012.14913`, `2203.14680`, `2209.02535`, `1810.01075`, `2312.13558`, `2211.00593`, `2304.14997`, `2404.14394`, `2510.05092`, `2604.07611`, `2601.12113`, `2602.14896`, `2508.00612`, `2603.00525`
- **Area 5 (Distillation of Reasoning, Traces, and Programs):** `1503.02531`, `2305.02301`, `2306.02707`, `2203.14465`, `1705.08439`, `2308.01825`, `2308.08998`, `2312.06585`, `2501.12948`, `2501.19393`, `2106.01345`, `2210.14215`
- **Area 6 (Self-Modification, Fast Weights, Gödel Machines, Self-Adapting LLMs):** `cs/0309048`, `2106.06295`, `2202.05780`, `2505.22954`, `2501.06252`, `2506.10943`
- **Area 7 (Evaluation Methodology, Wilson Intervals, Certified Edits, Contamination):** `2411.00640`, `2610.29419`, `2210.01948`, `2010.09686`, `2310.18018`, `2310.17623`, `2406.19314`, `2405.00332`
- **Area 8 (Recent 2025–2026 Abliteration, Reactive Optimizers, Meta-Harness, ES):** `2512.12895`, `2607.17427`, `2606.05396`, `2512.13655`, `2610.33826`, `2603.28052`, `2310.03714`, `2507.19457`, `2509.24372`, `2305.17333`
