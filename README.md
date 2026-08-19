# Lipophilicity Model with Morgan Fingerprints

This project predicts experimental lipophilicity from molecular SMILES using Morgan fingerprints and an MLP regressor. It reports RMSE on one deterministic internal test split; this is not external or prospective validation.

## Environment

`environment.yml` is the canonical environment authority. On WSL, create and activate it with Mamba (recommended) or Conda:

```bash
mamba env create -f environment.yml
conda activate molecule_modeling
```

`conda env create -f environment.yml` may be used when Mamba is unavailable.

## Run

Normal training uses the committed configuration:

```bash
python src/train_model.py --config config.json
```

Direct training writes `results.txt`. That committed file is historical baseline evidence, so direct training currently overwrites it. For repository-safe parity verification, run instead:

```bash
python scripts/verify_reproduction.py
```

The harness copies only the required inputs to temporary storage, runs training there, and compares its RMSE with the historical value `0.7550751353411641` at an absolute tolerance of `1e-12`. The validated fresh baseline reproduction produced `0.7550751353411642`, differing by approximately `1.11e-16`.

## License

Licensed under Apache-2.0; see `LICENSE`.
