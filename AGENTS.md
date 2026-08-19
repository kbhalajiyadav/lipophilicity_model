# Repository guidance

- Obtain human acceptance before committing changes.
- Require deterministic evidence before making reproducibility or scientific claims.
- Do not silently change the scientific method, dataset, or reference RMSE.
- Treat `environment.yml` as the dependency authority unless an explicitly reviewed migration is undertaken; do not casually add another dependency authority.
- Preserve `results.txt` as historical baseline evidence. Use `python scripts/verify_reproduction.py` for repository-safe parity checking.
- Never place secrets or private data in prompts, logs, or Git.
- Do not self-approve material scientific changes.
