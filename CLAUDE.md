# semeval2027-task07-clas

System for SemEval-2027 Task 7: CLaS cross-lingual alignment and steering (https://clas-semeval2027.github.io/clas.semeval2027/task/). Part of the shared-task portfolio; see the `shared-task-workflow` skill.

## Start here
Read these first (imported below): the task facts and current state, then the frozen evaluation protocol.
@STATUS.md
@PROTOCOL.md
Then read the latest card in `cycles.md`; `RESEARCH.md` holds the researched facts, prior work and candidate methods (read it when planning a cycle). Knowledge-base note: `knowledge-base/20_Nghien-cuu/semeval2027/semeval2027-task07-clas.md`.
At the end of every session update `STATUS.md` (phase, latest numbers, next step, open questions) and, when a cycle ends, add a card to `cycles.md` and rows to `runs.csv`.
This repo is public: never write private information (accounts, teammates, credentials, personal plans) in any file.

## Commands
- Test: `python -m pytest -q`; no local model runs (verify on Kaggle via c1_smoke); code in `src/clas_steer/`, configs in `configs/c1_*.yaml`
- Run on Kaggle: **read `../KAGGLE-RUNBOOK.md` first** (smoke stage before the real stage, never smoke-test or train on this Mac, every run_kaggle.sh must log and zip on failure). Publish a release; see `kaggle-run.yml` (round dispatched by the message-talisman bot). Pre-release = dry run.
- Download result zips into `runs_inbox/`: see KB note `70_Van-hanh/kaggle-tai-ket-qua.md`.

## Hard rules
- Never commit `.env`, tokens, webhook URLs, result zips, or task data (repo is public; data licenses may forbid it).
- Do not create a release, launch a Kaggle session, or submit to the task platform without asking.
- Do not change the frozen evaluation protocol in `PROTOCOL.md` after seeing results without an entry in its change log. One card per cycle in `cycles.md`, one row per run in `runs.csv`. Never use a leaderboard as a dev set.
- Do not put this repo's URL or author names in a double-blind submission before camera-ready.

## Conventions
- One experiment = one file in `configs/`, named `<id>_<description>`.
- Report numbers with seeds and baseline; record the git sha in each result.

## Links
- Project registry: ~/Desktop/Workspace/PROJECTS.md
