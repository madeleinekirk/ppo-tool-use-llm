# SFT + REINFORCE-with-KL Fine-Tuning of a Small LLM, with Calculator Tool Use

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madeleinekirk/ppo-tool-use-llm/blob/main/ppo_tool_use_llm.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.1-ee4c2c)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-%E2%89%A54.46-yellow)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A from-scratch, end-to-end **LLM post-training pipeline** on `distilgpt2` (82M parameters): synthetic data generation, **supervised fine-tuning (SFT)**, a hand-written **RL fine-tuning loop** (plain REINFORCE with a KL penalty against a frozen reference model; this is **not** full PPO, see [Limitations](#limitations-and-next-steps)), checkpoint-by-checkpoint **evaluation**, and a **tool-use** experiment that routes word problems to a sandboxed calculator.

The RL loop is written directly in PyTorch (no TRL `PPOTrainer`; the repo and notebook file keep "ppo" in their names for historical reasons, but the algorithm is REINFORCE), so every piece is visible: sampling, per-token log-probabilities over generated tokens only, a rule-based reward, the KL term, and the update.

## Highlights

- **Synthetic dataset**: 1,200 seeded, validated multi-step arithmetic problems across 4 expression templates, split 800 / 200 / 100 / 100 (SFT train / SFT val / RL train / test).
- **Prompt-masked SFT**: prompt tokens are labelled `-100` so the loss only covers the response; a custom collator pads labels to match.
- **Custom RL fine-tuning**: sampled rollouts, a shaped reward (1.0 correct, 0.2 well-formed but wrong, 0.0 malformed), sequence log-probs on generated tokens only, a KL penalty (β = 0.1) to a frozen SFT reference, and gradient clipping.
- **Three-way evaluation** of base vs. SFT vs. RL checkpoints on a held-out set with greedy decoding.
- **Tool use**: 20 hand-written natural-language word problems, answered directly by the model vs. by a sandboxed `eval`-based calculator tool (the expression is supplied, so this measures the tool, not the model).

## Pipeline

```mermaid
flowchart LR
    A["Synthetic data<br/>1,200 templated problems"] --> B["SFT<br/>distilgpt2, prompt-masked LM loss"]
    B --> C["RL fine-tuning<br/>policy gradient + KL to frozen SFT ref"]
    R["Rule-based reward<br/>1.0 / 0.2 / 0.0"] --> C
    B -. frozen copy .-> REF["Reference model"]
    REF -. KL penalty .-> C
    C --> D["Evaluation<br/>base vs SFT vs RL"]
    C --> E["Tool use<br/>word problem -> expression -> calculator"]
```

![How the pipeline runs, stage by stage](assets/pipeline.gif)

Every example asks for a strict two-line format:

```text
Solve the arithmetic expression step by step. Use exactly two lines:
Reasoning: ...
Answer: <integer>
Expression: (2 + 10) - 9
Response:
Reasoning: 2 + 10 = 12. 12 - 9 = 3.
Answer: 3
```

## Results

All numbers below come from the saved notebook outputs (held-out test set, n = 100, greedy decoding).

| Checkpoint | Exact-answer accuracy | Format adherence | Average reward |
|---|---:|---:|---:|
| Base `distilgpt2` | 0.00 | 0.00 | 0.000 |
| After SFT | 0.00 | **1.00** | 0.200 |
| After RL (REINFORCE + KL) | **0.05** | **1.00** | **0.240** |

![Evaluation metrics across checkpoints](assets/eval_metrics.png)

![Outputs, metrics with confidence intervals, and the tool-use ceiling](assets/results.gif)

**What changed at each stage**

- **Base → SFT:** the biggest jump. The base model just echoes the prompt; after one epoch of SFT it follows the `Reasoning:` / `Answer:` format on 100% of test problems.
- **SFT → RL:** format adherence holds at 100% (malformed outputs get zero reward, so there is no pressure to drift). Exact accuracy goes from 0/100 to 5/100, which is a small, noisy difference from a single run and a single seed (95% Wilson intervals: roughly 0–3.7% vs. 2.2–11.2%, which nearly overlap), so treat it as suggestive at best, not as evidence that RL taught the model to compute. The SFT model collapses to predicting `0` for every intermediate step; after RL it produces varied numbers, but the intermediate steps are still wrong (see the example below).

Example on a test problem, `(17 - 13) + 3` (gold = 7), first lines of each output:

```text
BASE: <integer>  Expression: (17 - 13) + 3  Response: <integer> ...   (echoes the prompt)
SFT:  17 - 13 = 0. 0 + 3 = 0.  Answer: 0 ...                          (right format, collapsed to 0)
RL:   17 - 13 = 17. 17 + 3 = 2. Answer: 2 ...                         (right format, real numbers, still wrong)
```

**How one RL step works, and the real training log** (printed every 20 of 100 steps; each point is one batch of 4 prompts, so it is noisy):

![One REINFORCE step and the logged reward and KL](assets/rl_loop.gif)

![RL training log](assets/rl_training_log.png)

**Tool use.** The expression for each of the 20 word problems is *given* to the calculator tool, so its **20 / 20** is the ceiling for tool use, not a measure of the model's own skill: the model is never asked to turn language into an expression (checked by running `tool_calculator` on the notebook's `WORD_PROBLEMS`). For comparison, the RL model answering the same 20 problems directly scores **0 / 20** (Stage 5 of the notebook).

## Repository structure

```text
.
├── ppo_tool_use_llm.ipynb   # full pipeline: data → SFT → RL → eval → tool use → analysis
├── assets/                  # figures and animations used in this README
├── scripts/make_gifs.py     # regenerates the animations from the recorded run
├── requirements.txt
└── LICENSE
```

## Running it

**Colab (recommended):** click the badge above, choose *Runtime → Change runtime type → T4 GPU*, then *Run all*. The full notebook runs in a few minutes on a T4.

**Locally:**

```bash
git clone https://github.com/madeleinekirk/ppo-tool-use-llm.git
cd ppo-tool-use-llm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook ppo_tool_use_llm.ipynb
```

A CUDA GPU is strongly recommended. Checkpoints (`sft_checkpoint/`, `rl_checkpoint/`) and `results.json` are saved to `MyDrive/ppo-tool-use-llm` on Google Drive when run on Colab (the first cell asks to mount Drive), or next to the notebook when run locally, where they are git-ignored.

## Key implementation details

| Component | Choice |
|---|---|
| Base model | `distilgpt2` (pad token = EOS) |
| SFT | 1 epoch, lr 5e-5, batch 4 × grad-accum 4, fp16, max length 256 |
| RL optimiser | AdamW, lr 5e-6, grad-norm clip 1.0 |
| RL schedule | 100 steps, batch 4 prompts, β (KL weight) = 0.1 |
| Sampling | temperature 0.9, top-p 0.95, max 80 new tokens |
| Objective | `loss = -mean(reward · log π(y|x) − β · (log π(y|x) − log π_ref(y|x)))` |
| Reward | 1.0 exact answer, 0.2 parseable `Answer:` line but wrong, 0.0 otherwise |

## Limitations and next steps

Being upfront about what this small experiment does and doesn't show:

- **REINFORCE, not PPO.** The RL step is a REINFORCE policy gradient with a KL penalty to a frozen reference. It has no clipped probability ratio, no value head / advantage estimate, no reward baseline, and one gradient step per rollout batch. Calling it PPO would be wrong. Adding a reward baseline (or GRPO-style group normalisation) and the clipped objective would be the natural next step.
- **Tiny model, tiny budget.** `distilgpt2` with 1 epoch of SFT and 100 RL steps can't learn multi-digit arithmetic; the absolute accuracy (5%) is low and comes from 100 test items (5 correct), so the 0 → 5% SFT → RL gain is small and noisy.
- **One seed.** `Trainer` seeds all RNGs with 42 when SFT starts, so re-running the notebook reproduces the same numbers (confirmed on two Colab runs). That makes the result reproducible, not independently replicated: the 5/100 is still a single sample. Seeding the RL stage explicitly and running several seeds would show the real spread.
- **Unstable KL.** The sequence-level KL estimate reaches roughly 16–65 nats at the logged steps and batch reward settles at 0.2 (format-only). That much divergence from the reference means the policy drifts far more than it learns to compute. A larger β, a per-token KL, or more steps with a baseline would help.
- **Repetition.** Both fine-tuned models keep generating extra `Answer:` lines after the first; an EOS target at the end of SFT examples or a stop sequence would fix this.
- **Tool routing is given, not learned.** In the tool-use stage the expression for each word problem is supplied, so the 20 / 20 is the ceiling for tool use rather than a measure of the model's own ability to translate language into a tool call. Training the model to emit the call is the obvious extension.

## License

[MIT](LICENSE)
