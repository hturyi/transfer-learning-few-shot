Student ID: **63839**; `seed=63839`, `episode_seed=29`.

## Getting started

Python 3.10+ is required.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python main.py --quick
python main.py --full
```

The `--quick` option runs a single episode with a limited subset of experiments to verify that the project works. The `--full` option runs the complete set of experiments and is computationally demanding, especially when fine-tuning VGG.

### Running in Google Colab

Upload and extract the project archive, select a T4 GPU under Runtime settings, and run the following commands from the extracted project directory:

```python
!pip install -q -r requirements.txt
!python main.py --quick
!python main.py --full
```

The completed experimental results are already included in the submitted project. There is no need to rerun the experiments just to inspect them.

## Output files

All results are saved in the `outputs/` directory:

 `results.csv`
 `summary.csv`
 `parameters.csv`
 `batchnorm.csv`
 `transfer.csv`
 `accuracy_table.csv`
 `training_curves.png`
 `support_effect.png`
 `augmentation_histogram.png`
 `report.md`

Empty table cells indicate configurations that were not run.

## Experimental setup

- Each episode is a 10-way classification task with 10 query images per class. Full mode uses five shared episodes across configurations.
- Episodes are based on 10 unique support images and 10 separate query images per class. One-shot uses the first support image, while 20-shot and 30-shot add augmented copies of the same 10 original support images.
- Each original image and its augmented copies share the same `source_id`. The `assert_no_leak_in_episode` function checks that support and query sets do not overlap at the source-image level.
- Frozen configurations use ImageNet-pretrained feature extractors with linear classification heads. VGG uses `features + avgpool` and a flattened 25,088-dimensional feature vector instead of its original large classifier.
- PCA is fitted exclusively on the support set. The number of components is limited to `min(128, n_support-1, n_features)`.
- Query accuracy is monitored for diagnostic purposes. Query data is not used for optimization or hyperparameter selection within an episode. Query accuracy curves are used for observation rather than early stopping.
- When computational resources are limited, quick mode should only be used to verify functionality, not to draw final experimental conclusions.

## Corrected BatchNorm experiment

The existing non-BatchNorm measurements are retained. Run `python main.py --bn-only` from the project directory to replace the invalid BatchNorm measurements with five corrected episodes (12 epochs, batch size 16). The command regenerates the tables and interpretation. Until then the BatchNorm results are intentionally absent. Use the same dataset and runtime settings as the original run.
