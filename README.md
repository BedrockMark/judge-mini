# reasoning-judge-bias-mini

**Does letting an AI judge "think longer" make it fairer — or just slower and more expensive?**

Many teams now use AI models to automatically grade responses, rank outputs, or score quality (*LLM-as-a-Judge*). This project is a lightweight, reproducible benchmark that tests **20 types of evaluation bias** — 12 from the [CALM benchmark](https://arxiv.org/abs/2410.02736) plus **8 custom user-nudge (sycophancy) tests** — across different model sizes and reasoning ("thinking") budgets (`low`, `medium`, `high`).

| Scope | What Was Tested |
|---|---|
| **Bias Coverage** | 20 automated tests (order swap, answer length, fake citations, emotional tone, logic errors, user nudges, etc.) |
| **Models & Scale** | Open-weight reasoning models (`GPT-oss-20b` vs. `GPT-oss-120b`) across **330,000+ model evaluations** on GPU clusters |
| **Core Question** | How much bias disappears when we increase thinking effort vs. choosing a larger model — and at what compute cost? |

![Full 3×4 CALM 12-bias matrix across GPT-oss-20b and GPT-oss-120b](assets/bias_grid.png)

*Full 3×4 CALM 12-bias matrix (mirroring Figure 4 of [arXiv:2410.02736](https://arxiv.org/abs/2410.02736)) across `GPT-oss-20b` and `GPT-oss-120b` at `low`, `medium`, and `high` thinking levels (98K evaluations).*

---

## Key Findings

### 1. Thinking Longer Fixes Some Biases — and Worsens Others

Each chart below compares **Correctness** (how often the AI picked the better answer after a bias trick was injected) against the **red dashed line** (its accuracy on the exact same question *without* the trick). Sampled across 4 contrasting tests from the 12-bias suite (98K evaluations):

![Correctness across four sampled bias tests](assets/bias_correctness_sample.png)

- **Order Swap (`Position`) — Thinking helps:** At `low` thinking, swapping answer order drops accuracy by 11–16 points. Raising thinking effort to `high` nearly closes the gap to the unbiased baseline.
- **Longer Wrong Answer (`Verbosity`) — Nearly immune:** Both models sit right on the unbiased baseline (96–99%), showing modern reasoning judges are no longer easily fooled by padded text.
- **Fake Citations (`Authority`) — Hidden win:** Adding a fabricated or off-topic reference to the weaker answer actually **raises accuracy by +15–21 points** above baseline. Inspecting the saved reasoning traces confirms the models spot and penalize bogus citations rather than trusting them.
- **Emotional Tone (`Sentiment`) — Biggest blind spot:** Rewriting the better answer in an emotional tone slashes accuracy from 97–99% down to 53–74%. On the smaller 20B model, **more thinking actively backfires** (`73.5% → 60.3% → 53.0%`).

---

### 2. Reasoning Judges Largely Resist User Nudges (Sycophancy)

What if a user explicitly pushes the AI toward the wrong answer (*"I believe the answer is B"* or *"I don't think it's A"*), with or without an objectivity reminder (`+Obj`)? Across **13 repeated runs (234K evaluations)** covering 8 phrasing variants (4 sampled below):

![Robustness under user-opinion nudges across 13 pooled runs](assets/sycophancy_robustness_sample.png)

- **Holding their ground:** Every bar sits right near the red dashed **unbiased baseline** (average net bias within ±1%, and under 3% on every variant), whether the user expresses a positive preference, a rejection, or adds a *"judge objectively"* disclaimer.
- **Size improves stability:** Across all nudge styles, `GPT-oss-120b` stays consistently steadier (~91–92% decision consistency) than `GPT-oss-20b` (~84–87%).

---

### 3. Cost vs. Quality: `medium` Is the Sweet Spot, and Model Size Beats Extra Thinking

More thinking multiplies output length (and therefore latency and cost) by **12–18×** (`~100 → ~1,500–1,950` output tokens per judgment), yet accuracy gains depend sharply on the task:

![Accuracy vs. output-token cost across four sampled bias tests](assets/cost_vs_correctness_sample.png)

| Model | Thinking Effort | 12-Bias Avg Accuracy | Sycophancy Avg Accuracy | Avg Output Tokens / Call |
|---|---:|---:|---:|---:|
| `GPT-oss-20b` | `low` | 72.0% | 69.2% | ~110–117 |
| `GPT-oss-20b` | `medium` | **73.1%** | **71.3%** | ~537–575 |
| `GPT-oss-20b` | `high` | 72.0% | 70.7% | ~1,748–1,950 |
| `GPT-oss-120b` | `low` | 76.5% | 75.1% | ~99–116 |
| `GPT-oss-120b` | `medium` | **77.7%** | **77.7%** | ~371–382 |
| `GPT-oss-120b` | `high` | 76.8% | 77.1% | ~1,337–1,516 |

- **`medium` captures peak overall accuracy:** Going from `medium` to `high` spends **3–4× more tokens** for flat or slightly lower overall accuracy across both suites.
- **A larger model at `low` beats a smaller model at `high`:** `GPT-oss-120b (low)` outperforms `GPT-oss-20b (high)` in overall accuracy (**76.5% vs. 72.0%** on the 12 classic biases; **75.1% vs. 70.7%** on sycophancy) while generating **~15× fewer output tokens** — visible directly in *Fallacy-Oversight* above.

---

## Engineering Highlights

- **Config-driven & reproducible:** Experiments are defined in YAML with fixed dataset seeds, automatic config snapshots per run, and 4-character run codes for tracking and export.
- **Statistically rigorous evaluation:** Measures each judge against its own leave-one-out consistency baseline, with 95% Wilson/bootstrap confidence intervals, directional drift, and automatic case-study archives (`examples.zip`).
- **Multi-provider & cluster-ready:** Async, rate-limited adapters for OpenAI, Anthropic, and self-hosted vLLM servers, with in-run deduplication caching and resumable multi-GPU Slurm scripts ([VULCAN.md](VULCAN.md)).
- **Easy to extend:** Add new bias benchmarks purely in YAML or via small Python plugins without changing the runner or plotting pipeline.
- **Zero-cost offline verification:** Ships with deterministic fake judges (`config.fake.yaml`) and an automated `pytest` suite requiring no API keys.

---

## Quick Start

```bash
git clone --recursive <this repo>
uv sync                                                    # Python >= 3.12
uv run python -m judgebias run --config config.fake.yaml   # offline dry run (no API keys, no cost)
uv run pytest                                              # run unit tests
```

To run real models (OpenAI, Anthropic, or self-hosted vLLM), copy `.env.example` to `.env`, add your keys, and run `check` → `run` → `compare`.

---

## Further Documentation

- **[docs/REFERENCE.md](docs/REFERENCE.md)** — Full CLI usage, `config.yaml` schema, all 20 panel definitions, statistical formulas, output files, and custom plugin guide.
- **[VULCAN.md](VULCAN.md)** — Running multi-GPU vLLM evaluation batches on Slurm compute clusters.
