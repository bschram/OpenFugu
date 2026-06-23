# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

OpenFugu is an open, runnable reverse-engineering of Sakana AI's **Fugu** LLM
orchestrator — a *policy over models* (a tiny coordinator that routes each query
to a pool of frontier LLMs and returns one answer). The project spans four
stages, all working: **read → run → train → serve**. It is an independent
reimplementation built from the two papers + released artifacts; no third-party
code or weights are redistributed (see `NOTICE`).

Two variants are reconstructed:
- **Fugu / TRINITY** (`openfugu/mini.py`): a ~0.6B Qwen3 backbone produces one
  hidden state at the penultimate token; a bias-free linear head scores each
  worker/role; the top worker is dispatched and *its* reply returned. ~19.5K
  trainable numbers, optimized gradient-free (sep-CMA-ES).
- **Fugu-Ultra / Conductor** (`openfugu/ultra.py`): a 7B Conductor emits a whole
  workflow DAG instead of a per-turn pick.

Worker LLM weights are never touched — this is macro-level composition over
other people's models.

## Setup

```bash
pip install -r requirements.txt        # torch, transformers, trl, litellm, cma, ...
python scripts/fetch_artifacts.py      # pulls Qwen3-0.6B + model_iter_60.npy + 37-case fixture
```

Nothing under `artifacts/`, `*.npy`, `*.safetensors`, the fixture JSON, or
`models/`/`checkpoints/` is committed — they are fetched, never redistributed
(`.gitignore` enforces this). Credentials come from env vars only.

### Key env vars / inputs
- `FUGU_MODEL` — Qwen3-0.6B directory (default `Qwen/Qwen3-0.6B`)
- `FUGU_VECTOR` — `model_iter_60.npy`, the 19456-float trained router
- `FUGU_FIXTURE` — `qwen_router_prompt_eval_cases.json`, the 37-case routing fixture
- `FUGU_API_KEY` / `FUGU_BASE_URL` — live worker pool via litellm (`--live`)
- `FUGU_WORKER_MODEL` — default model for all worker slots

CLI flags (`--model` / `--vector` / `--fixture`) override the env vars.

## Common commands

This repo has **no pytest suite and no build/lint step.** "Tests" are
self-checking scripts run directly with `python`; each asserts and prints
`PASS`. The canonical faithfulness check is:

```bash
python openfugu/mini.py --self-test    # 37-case fixture -> 95% agent / 100% role, asserts PASS
python openfugu/mini.py --demo         # routing loop over an offline mock pool
python openfugu/mini.py --route "..."  # one routing decision
```

Other runnable entrypoints (each is a standalone script with `if __name__`):
- **train/** — `train_trinity.py` (sep-CMA-ES from scratch, mock, runs anywhere),
  `train_conductor.py` (GRPO on ToolScale, needs GPUs), plus `*_perstep`,
  `*_real`, `*_toolscale`, recursion, and adaptive-pool variants.
- **eval/** — `eval_orchestration.py` (does routing beat the best single model?),
  `serve_e2e.py` / `ultra_e2e.py` (boot server + assert a real answer comes back).
- **verify/** — `verify_37.py` (headline 95/100, needs GPU + Qwen3-0.6B),
  `probe_sep_cma.py` (numpy-only, runs locally).
- **pipeline/** — `e2e_train_serve.py`: train → serve → verify in one command
  (the head served is the head just trained).

Serving (OpenAI-compatible `/v1/chat/completions`):
```bash
python openfugu/serve.py --model <qwen dir> --slot-models "<csv>" --port 8088   # litellm worker pool
python openfugu/serve.py --model <qwen dir> --vector model_iter_60.npy \
  --head trinity_perstep.npy --local-models "<dir>,<dir>"           # trained head + local pool, no API
```

### What runs where
Anything labeled **mock** (e.g. `train_trinity.py`, `probe_sep_cma.py`) runs on
CPU with no GPU/API. Anything touching real weights, GPU workers, or GRPO needs
a GPU box. `docs/handoff.md` documents the borrowed 8×A800 box used for EXEC-grade
verification — confirm access before relying on it.

## Architecture notes worth knowing before editing

- **`openfugu/mini.py` is the spine.** It holds the verified structural constants
  (`HIDDEN=1024`, `N_AGENTS=7`, `N_ROLES=3`, `VEC_LEN=19456`, `HIDDEN_POS=-2`,
  `OPT_LAYER=26`, the verbatim router/worker system prompts) and exposes
  `FuguRouter` (hidden-state → worker/role logits) and `Coordinator` (the
  multi-turn `step_trinity` loop). Other modules import from it.
- **The 19456-float vector layout is load-bearing:** `[:9216]` = SVF
  singular-value offsets (9 matrices × 1024 — **7 layer-26 matrices + embed_tokens
  + lm_head**, not "9 in layer 26"), `[9216:]` = the `(10,1024)` linear head.
  `serve.py` also accepts a head-only `(10240,)` vector layered on a base SVF
  vector (backward compatible with full `(19456,)`).
- **Router input is the raw transcript** (`"role: content"`), **not** a chat
  template. Applying a chat template silently drops role accuracy to ~11% — it
  looks broken but is just the wrong formatting. This is the #1 trap.
- **Every non-obvious constant in the source is annotated with an evidence grade:**
  `[EXEC]` (reproduced on real weights), `[CODE]` (from authors' code),
  `[DATA]` (from training log/checkpoint), `[DOC]`/`[INFER]` (report/reconstruction).
  Preserve these grades when editing — they are the project's credibility.

## Documentation map

- `docs/HOW_FUGU_IS_IMPLEMENTED.md` — the clean math disclosure (start at §0).
- `docs/ARCHITECTURE.md` — investigation audit trail; §6 is a corrections log of
  every wrong turn. Read it before trusting any single claim.
- `docs/handoff.md` — what was done, what to trust, known traps, GPU box details.
- `results/` — run logs and the GRPO reward curve backing the README claims.

## OpenSpec workflow

This repo uses **OpenSpec** for spec-driven change management (`openspec/`). Each
change is a proposal with `proposal.md` / `design.md` / `tasks.md` and delta
specs; completed changes are archived under `openspec/changes/archive/` and their
capabilities live in `openspec/specs/`. Slash commands and skills exist for the
flow: propose → apply → archive (see `.claude/commands/opsx/` and
`.claude/skills/openspec-*`). Use them when adding or implementing a substantial
change rather than editing specs ad hoc.
