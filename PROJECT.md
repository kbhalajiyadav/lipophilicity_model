# Project

## Objective

Predict experimental lipophilicity from molecular SMILES using Morgan fingerprints and an MLP regressor.

## Current scientific method

- Dataset: `data/Lipophilicity.csv`
- Deterministic 80/20 train/test split with `random_state=42`
- Morgan fingerprints with radius 2 and 2,048 bits
- `StandardScaler` fitted on the training target
- `MLPRegressor` with hidden layers `(100, 100)`, `alpha=0.001`, and `random_state=42`
- Test RMSE metric after inverse-transforming predictions

## Known limitation

This is a single deterministic train/test split and internal test-set result. It is not external or prospective validation and does not establish general clinical or experimental validity.
