# Source versions

This repository vendors the complete source needed by the integration while
excluding model weights, datasets, generated results, build products, caches,
and nested Git metadata.

## TAPNet / BootsTAPIR

- Upstream: <https://github.com/google-deepmind/tapnet>
- Source commit: `c2cbab8`
- Local source state was clean; only the untracked `checkpoints/` directory was
  excluded.
- The upstream Apache-2.0 `LICENSE` and `CONTRIBUTING.md` are retained under
  `third_party/tracking_backend/`.

## Real-Time-Crop-Recognition-and-Stem-Localization

- Upstream: <https://github.com/ZhangXG001/Real-Time-Crop-Recognition-and-Stem-Localization>
- Base commit: `dd9d69d`
- The vendored copy includes the working-tree source used for this experiment,
  including local changes to the CSV generator, TensorFlow ops, train/test
  entry points and CSV configuration.
- Local source files `proof_mask.py` and `trans.py` are also included.
- Datasets, checkpoints, logs, result folders, test imagery and archives are
  excluded.
