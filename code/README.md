# Code: global cross-channel attention EEG MAE

Snapshot of the code used for the COMP 576 final report (copied from our main research repo).

- `pretrain.py` - MAE pretraining on TUEG (per-channel heatmaps, shared ViT-B/16, global cross-channel attention)
- `finetune.py`, `run_finetunes.py` - downstream fine-tuning (full, LoRA, 5%/10% few-shot)
- `tasks.py` - downstream task configs and published baseline numbers
- `mae/`, `models/`, `heatmaps/`, `dataloader/`, `metrics/`, `training_utils.py` - model, input rendering, data loading, metrics
- `preprocessors/` - dataset preprocessing to LMDB, few-shot subset construction
- `scripts/slurm/` - the exact Slurm jobs for pilot cache, pretraining, fine-tuning and few-shot splits
- `results/` - result reports, pretraining loss curves, per-task fine-tuning histories used in the report figures

Paths inside the Slurm scripts point to our cluster; set `PROJECT_ROOT` and `BRAIN_VISION_DATASETS_ROOT` for your setup.
Checkpoints and raw data are not included (TUEG/TUEV/TUAB require a data-use agreement with Temple University).
