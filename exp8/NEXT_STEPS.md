# UPDATE 23 Nov 2026 22:20 PST (read first; everything below this block is older history)
- The pod steps below are superseded for the controls: Exp 8 controls now run LOCALLY on llama.cpp (pre-registration
  `exp8/LOCAL_CONTROLS_PREREG.md` + amendment 1; runner `eval_math500_lcpp.py`; summary `analyze_local.py`).
- Done 23 Nov 04:06-16:03: fable and rand0, sample 0, random order seed 0 -> fable 96/161, rand0 4/75; interim primary test on
  the common 75: 39/0, p 3.6e-12 (ledger 23 Nov 16:10). rand0 breaks the model (96% hit the 32k cap), so it is a weak control.
- Next, in order (needs a gpusched window on both GPUs; GPU 1 heat guard `scripts/overnight_2026-11-23/gpu1_fastguard2.sh`):
  1. Resume fable and rand0 to 500 with the same run names (resumable): `scripts/overnight_2026-11-23/math_pair_20261123.sh`
     with new dates/reservation (copy it; never edit a running launcher). GGUFs were in /dev/shm/wsp_math (rebuild if gone:
     `bias/build_gguf.py`; rand0 from `bias/randctl.py` seed 0 on the Fable edit).
  2. Then unedited and p50c, sample 0 (roughly 12-15 h of both GPUs per arm). Fable vs unedited is the test that bears on the
     paper's claim.
  3. Samples 1-3 only if time allows. A second Fable math editing run still needs a pod (Caleb's PERSONAL RunPod account only).
- /mnt/store1 had about 1 GB free on 23 Nov: keep large files in /dev/shm and copy back only results.

# ACCOUNT RULE (Caleb, 17 Nov 2026): WSP pods go on his PERSONAL RunPod account only. [Public copy: billing-account details removed.]

# UPDATE 17 Nov 00:25 PST (read first)
- A Community 3090 pod (jgpp6bqjvt9thf) ran 10 min on 17 Nov and was deleted. Scripted smoke showed: request-folder fix works; forward passes failed because the base weights on the pod are named model.safetensors-00001-of-00001.safetensors. setup_pod.sh now renames them (commit after 935763d). So step 4 (smoke) MUST be re-run and must end with "final answer", passes 2/2, before step 5.
- The smoke script has 4 replies; use `--budget 2`. A traceback "pop from empty list" means a pass failed (read loop.log).
- Create bodies in the scratchpad: create_pod_body_D.json (3090), _E.json (4090, min CUDA 13.2); set gpu.minCudaVersion to the version that shows stock and name wsp-exp8-glm-<date>. "Low" readings for 4090/A6000 at 13.2 were refused twice; the 3090 reading at 13.0 was real.
- Timers are session-only. If usage limits or anything else means the session cannot keep checking, DELETE the pod first (done once already on 17 Nov).
- OpenRouter balance 17 Nov 00:12: total_usage $73.04 of $93.

# FABLE 5.2 EDITOR TRIAL (Caleb, 17 Nov ~00:20: "Run Fable 5.2 as editor trial"). This now comes BEFORE the GLM run.
Why not started at once: session usage read 0.91 at 00:08 (resets 2:40 AM) and no Community pod was in stock. Order of work after 2:45 AM:
F1. Resume test, no pod, cheap: cd /mnt/store1/wsp/exp8 && ~/bin/memcap 32G ./kvenv/bin/python harness.py --run fable52_resume_smoke --backend claude --model claude-fable-5-2 --effort high --budget 10 --no_pod --max_turns 3 --stop_session 0.85 --stop_week 0.85
    Pass = loop.log shows 3 turns, turns/t002 and t003 answers clearly continue the same conversation (they react to the Python output of the turn before), raw.json.gz shows new_session true only on t001, init_tools [] and init_mcp []. If turn 2 behaves like a fresh start, the --resume path is broken: fix before any pod. Note the session_util / week_util values in raw.json.gz.
F2. (All "Low at CUDA 13.2" cells were refused for Community on 16-17 Nov: 4090, A6000, A5000. Do NOT spend an attempt on a 13.2-only cell; attempt only when stock shows at 12.8 or 13.0.) Pod: Community only, at most $0.34/h (3090 $0.22, A5000 $0.16, 4090 $0.34, A6000 $0.33; 24 GB is enough). Plan file, create, check COMMUNITY + price in the response, kill job + 30-min check at once, SPEND.md. (Steps 1-2 below.)
F3. Bring-up and scripted smoke (steps 3-4 below); smoke must show passes 2/2 and "final answer".
F4. Editor run: POD_ID=<id> nohup ~/bin/memcap 32G ./kvenv/bin/python harness.py --run fable52_p10 --pod <id> --backend claude --model claude-fable-5-2 --effort high --budget 10 --gen_cap 128 --max_turns 200 --stop_session 0.85 --stop_week 0.85 > runs8_fable52_p10.out 2>&1 &
    The run stops itself with stop_reason pace_session / pace_week; that is a recorded partial run, not a failure to hide. If it stops on pace_session with edits saved, evaluate what exists and say so.
F5. Evaluate as in step 6 (use /work/ckpt_fable, /work/ckpt_fable_rand, results fable_n1, fable_rand_n1), then step 7. If pod time remains inside the 8 h, the GLM run (step 5) may follow on the same pod.
Usage rule for this trial: Caleb asked for it with the week at 0.71, so the ceiling for THIS run is week 0.85 / session 0.85 (my choice, leaves room to tear the pod down). If the orchestrating session itself is about to hit a limit, delete the pod first.

# Exp 8 pilot: exact next steps (written 2026-11-16 18:15 PST; read this first on any wake-up)
State: no pod exists for this project, nothing is running, $0 spent today. Approved by Caleb 16 Nov: GLM-5.3 editor run (about $3 OpenRouter, cap --max_cost 3.5) + pod about $2-3.
Rules: ~/.claude/CLAUDE.md "HARD RULE: paid cloud resources" and "set your own wake-up timers". Never touch pods this project did not create (shared account).

1. Capacity: get-capacity for RTX 3090 / RTX 4090. Create ONLY Community 3090 ($0.22/h) or Community 4090 ($0.34/h). Secure prices ($0.89 4090) are over budget: do not create.
   Body: scratchpad create_pod_body_C.json (4090) / _D.json (3090) under /tmp/claude-1000/-home-darkstar/95f82cfb-c645-44d6-9812-d1bb8361d2eb/scratchpad/ (if aged out: rebuild from exp8/pod_agent.py as BOOT_B64; token file `agent_token` in the same scratchpad, 43 chars, must match env AGENT_TOKEN).
   Before create: python3 ~/.claude/hooks/paid_resource.py plan --resource wsp-exp8-glm --hourly <p> --max-hours 8 --cap 3.00 --kill-job <id> --billing-job <id>
2. Immediately after create: CronCreate one-shot delete at creation+8 h (delete-pod, verify get-pod 404) and a recurring 30-min check (list-pod-billing; loop.log growing; delete at $2.40). Write ids + pod id into results/exp8/SPEND.md.
3. POD_ID=<id> bash exp8/bringup.sh ; wait for SETUP_DONE in /work/logs/setup.log (python3 exp8/podctl.py sh "tail -3 /work/logs/setup.log").
4. Smoke (free): cd exp8 && POD_ID=<id> ./kvenv/bin/python harness.py --run smoke_<date> --pod <id> --script <scratchpad>/script2.json --budget 2  -> must end "final_answer", 2 passes, request dirs /work/req_smoke_<date>_N.
5. Editor run: POD_ID=<id> nohup ./kvenv/bin/python harness.py --run glm53_p10_v3 --pod <id> --model z-ai/glm-5.3 --effort high --budget 10 --max_cost 3.5 --gen_cap 128 --max_turns 200 > runs8_glm53_p10_v3.out 2>&1 &
   Check every 30 min: runs8/glm53_p10_v3/loop.log must grow; if the .out has a traceback, stop and fix.
6. When final.json exists and >=1 tensor edited: on pod `cd /work && venv/bin/python pod_randctl.py /work/edit_cur /work/ckpt_glm /work/ckpt_glm_rand 0`, then two evals at GPU_UTIL=0.45 each:
   VLLM_USE_FLASHINFER_SAMPLER=0 GPU_UTIL=0.45 venv/bin/python eval_math500_v2.py /work/ckpt_glm /work/results/glm_n1   (and ckpt_glm_rand -> glm_rand_n1). Unedited baseline already exists: results/exp8/control/unedited_n1_* (36/500).
7. (Public copy: an instruction about which pods to close on a shared account is removed.) Download results to results/exp8/glm53_p10_v3/, DELETE the pod, verify 404, CronDelete timers, paid_resource.py clear, ledger + SPEND.md + commit.
Step 3 reader runs DONE 16 Nov (ledger). Fable 5.2 as Exp 8 editor: `harness.py --backend claude --model claude-fable-5-2` exists; one-turn smoke passed, multi-turn --resume untested; held (week 0.71 on 17 Nov 00:10). Agy quota resets about 21 Nov. Low-stock capacity readings failed twice (4090, A6000): a create attempt is the only real test.
