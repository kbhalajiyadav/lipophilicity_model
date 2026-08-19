# Claude reviewer guidance

Claude's primary role is independent reviewer.

- Require human acceptance before any commit and deterministic evidence before claims.
- Do not silently approve or change the scientific method, dataset, or reference RMSE; do not self-approve material scientific changes.
- Treat `environment.yml` as authoritative unless an explicitly reviewed migration is undertaken, and do not casually add another dependency authority.
- Preserve `results.txt` as historical baseline evidence. Use `python scripts/verify_reproduction.py` for repository-safe parity checking.
- Never place secrets or private data in prompts, logs, or Git.
