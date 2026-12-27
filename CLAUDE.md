# CLAUDE.md — ml_fw

Instructions for Claude Code **and** claude.ai/code (cloud) sessions working in this repo.
Both read this file. Edit it in dev-hub (`repos/ml_fw/CLAUDE.md`), not
here: this copy is replaced from the master at the start of each task.

## What this is
A machine-learning framework for space-weather forecasting: feature/target prep, model
training and tuning, correlation profiling, diagnostics, and a `perturbed_input`
module for ensemble input perturbation (ARIMA residual resampling).

## Environment & install
- Python **>= 3.12** (CI runs 3.12 only).
- Install (with test extras): `pip install -e ".[test]"` (adds pytest, pytest-cov).

## Commands
- Tests: `pytest`
- Lint (matches CI): `flake8 . --count --select=D,E,F,H,W --show-source --statistics`
  — note `D` = docstring checks are enforced; keep docstrings on public functions.
- Docs: Sphinx (`sphinx`, `sphinx_rtd_theme`, `m2r2`) — see `.github/workflows/docs.yml`.
- CI: `.github/workflows/main.yml` (tests + flake8), `docs.yml` (docs build).

## Layout (`ml_fw/`)
- `data_io.py`, `data/loaders.py` — feature & target preparation
- `ml_mod.py` — model training & tuning
- `profile.py` — correlation profiling
- `inspect/`, `plot/` — diagnostics & visualization
- `perturbed_input/` — ensemble perturbation: `fit`, `sampling`, `ensemble`,
  `diagnostics`, `plot`, `utils`
- `testing_scripts/` — dev scripts currently shipped in the package (see task MLFW-5)

## Conventions & gotchas
- Public functions need docstrings (flake8 `D` will fail CI otherwise).
- `perturbed_input` sees only driver inputs, never predictions/observations — keep
  forecast-verification/calibration logic in a separate module (planned `ml_fw.calibration`,
  subtask **MLFW-FA2** of feature MLFW-FA), not inside `perturbed_input`.

## Learnings

Durable facts from past tasks, promoted from `log/<ID>.md` by `mark-done` (max ~15).

_None yet._

## Task protocol (dev-hub tasks)

Tasks come from **dev-hub** (`kylermurphy/dev-hub`). Its `CLAUDE.md` → **Task protocol** is the
full, authoritative version; this is the summary. Each task is self-contained: start from its
board row alone.

- **Branch** `task/<ID>-<slug>` off the default branch; never commit to `main`.
- **First commit:** sync this file from its dev-hub master
  (`repos/ml_fw/CLAUDE.md`). Edit instructions in the master, never here.
- **Plan** saved to dev-hub `log/<ID>.md` before heavy work, naming who does each step (main
  model or a subagent). `plan-task <ID>` discusses it and **waits for Kyle's go**;
  `run-task <ID>` plans and runs without waiting, stopping only under dev-hub `CLAUDE.md` →
  When to stop and ask. A `plan <ID>` dry run saves nothing. **Draft PR** following dev-hub's `templates/PULL_REQUEST_TEMPLATE.md`
  (not copied here): ID, what, why, how tested, DoD check.
- **Bookkeeping** (`log/<ID>.md`, `TASK_LOG.md` row, board Status → `WIP`) goes straight to
  dev-hub `main`. In a branch-restricted session it goes to the designated branch with an
  open PR instead (say so in chat; never merge it yourself). Only `mark-done <ID>` sets `Done`.
- **Stop states:** `Blocked` (fill `## Blocked / open questions`) or `Usage-stopped`; keep
  `Next step` current and resume with `pickup-task <ID>`.
- **Batches** (`multi-task`, or `plan-task` with several IDs): one branch
  `task/<ID>+<ID>+…-<slug>` and one PR for up to 5 simple tasks; each keeps its own log, and
  commits are prefixed with their ID. A `Blocked` task is dropped from the batch; the rest
  ship. Rules: dev-hub `CLAUDE.md` → Batches.
- **Features** (dev-hub `FEATURE_BOARD.md`): larger work on one long-lived branch
  `feature/<ID>-<slug>` (IDs like `<PREFIX>FA`). Its subtasks (`<PREFIX>FA1`, …) are committed
  straight onto it, each commit prefixed with the subtask ID, after merging the default branch
  in; one draft PR into `main` carries the whole feature. Rules: dev-hub `CLAUDE.md` → Features.
- **Learnings:** mark lasting findings as `Learning:` lines in the log; `mark-done` promotes
  them into `## Learnings` above (via the master).
- **Subagents:** delegate only broad/mechanical work to cheaper models, per dev-hub
  `CLAUDE.md` → Subagents; the main session does all commits and pushes.
- Run `pytest` **and** the flake8 line above before opening the PR.
- Definition of done = the task's row on dev-hub `TASK_BOARD.md`.

## Task board
This repo's backlog IDs use the **`MLFW-`** prefix.
