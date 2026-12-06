# reviewed
# describe every downstream tasks

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = Path(
    os.environ.get("BRAIN_VISION_DATASETS_ROOT", PROJECT_ROOT.parent / "datasets")
)
PREPROCESSED_DOWNSTREAM_ROOT = Path(
    os.environ.get(
        "BRAIN_VISION_DOWNSTREAM_ROOT",
        DATASETS_ROOT / "preprocessed" / "downstream",
    )
)
DEFAULT_MAE_CKPT = Path(
    os.environ.get(
        "BRAIN_VISION_MAE_CKPT",
        DATASETS_ROOT / "original_checkpoints" / "mae_pretrain_vit_base.pth",
    )
)


TASK_CONFIGS = {
    "FACED": {
        "data_dir": "faced",
        "dataset_module": "faced",
        "model_module": "faced",
        "channels": 32,
        "segments": 10,
        "num_classes": 9,
        "task_type": "multiclass",
        "metric": "cohen_kappa",
    },
    "SEED-V": {
        "data_dir": "seed-v",
        "dataset_module": "seedv",
        "model_module": "seedv",
        "channels": 62,
        "segments": 1,
        "num_classes": 5,
        "task_type": "multiclass",
        "metric": "cohen_kappa",
    },
    "PhysioNet-MI": {
        "data_dir": "physionet-mi",
        "dataset_module": "physio",
        "model_module": "physio",
        "channels": 64,
        "segments": 4,
        "num_classes": 4,
        "task_type": "multiclass",
        "metric": "cohen_kappa",
    },
    "SHU-MI": {
        "data_dir": "shu-mi",
        "dataset_module": "shu",
        "model_module": "shu",
        "channels": 32,
        "segments": 4,
        "num_classes": 1,
        "task_type": "binary",
        "metric": "auroc",
    },
    "ISRUC": {
        "data_dir": "isruc",
        "dataset_module": "isruc",
        "model_module": "isruc",
        "channels": 6,
        "segments": 30,
        "num_classes": 5,
        "task_type": "multiclass",
        "metric": "cohen_kappa",
    },
    "CHB-MIT": {
        "data_dir": "chb-mit",
        "dataset_module": "chb",
        "model_module": "chb",
        "channels": 16,
        "segments": 10,
        "num_classes": 1,
        "task_type": "binary",
        "metric": "auroc",
    },
    "BCIC2020-3": {
        "data_dir": "bcic2020-3",
        "dataset_module": "speech",
        "model_module": "speech",
        "channels": 64,
        "segments": 3,
        "num_classes": 5,
        "task_type": "multiclass",
        "metric": "cohen_kappa",
    },
    "Mumtaz2016": {
        "data_dir": "mumtaz2016",
        "dataset_module": "mumtaz",
        "model_module": "mumtaz",
        "channels": 19,
        "segments": 5,
        "num_classes": 1,
        "task_type": "binary",
        "metric": "auroc",
    },
    "SEED-VIG": {
        "data_dir": "seed-vig",
        "dataset_module": "seedvig",
        "model_module": "seedvig",
        "channels": 17,
        "segments": 8,
        "num_classes": 1,
        "task_type": "regression",
        "metric": "r2",
    },
    "MentalArithmetic": {
        "data_dir": "mentalarithmetic",
        "dataset_module": "stress",
        "model_module": "stress",
        "channels": 20,
        "segments": 5,
        "num_classes": 1,
        "task_type": "binary",
        "metric": "auroc",
    },
    "TUEV": {
        "data_dir": "tuev",
        "dataset_module": "tuev",
        "model_module": "tuev",
        "channels": 16,
        "segments": 5,
        "num_classes": 6,
        "task_type": "multiclass",
        "metric": "cohen_kappa",
    },
    "TUAB": {
        "data_dir": "tuab",
        "dataset_module": "tuab",
        "model_module": "tuab",
        "channels": 16,
        "segments": 10,
        "num_classes": 1,
        "task_type": "binary",
        "metric": "auroc",
    },
    # "BCIC-IV-2a": {
    #     "data_dir": "bciciv2a",
    #     "dataset_module": "bciciv2a",
    #     "model_module": "bciciv2a",
    #     "channels": 22,
    #     "segments": 4,
    #     "num_classes": 4,
    #     "task_type": "multiclass",
    #     "metric": "cohen_kappa",
    # },
}


def preprocessed_dir(task_name: str) -> Path:
    return PREPROCESSED_DOWNSTREAM_ROOT / TASK_CONFIGS[task_name]["data_dir"]


CBRAMOD_PAPER_METRICS = {
    # Appendix downstream result table in pipeline/cbramod.pdf.
    "FACED": {"metric": "cohen_kappa", "value": 0.5041},
    "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.5222},
    "ISRUC": {"metric": "cohen_kappa", "value": 0.7442},
    "CHB-MIT": {"metric": "auroc", "value": 0.8892},
    "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.4216},
    "Mumtaz2016": {"metric": "auroc", "value": 0.9921},
    "MentalArithmetic": {"metric": "auroc", "value": 0.7905},
    "TUEV": {"metric": "cohen_kappa", "value": 0.6772},
    "TUAB": {"metric": "auroc", "value": 0.9227},
}

BIOT_PAPER_METRICS = {
    # BIOT's own reported test metric on each dataset, as published in the CBraMod
    # paper's baseline comparison tables (pipeline/cbramod.pdf, Table 2/3 + Appendix
    # Tables 7/8/9/10/13/14). BIOT's own paper only benchmarks TUAB/TUEV/CHB-MIT;
    # CBraMod's authors fine-tuned BIOT's public code+pretrained weights on the other
    # 6 datasets. CHB-MIT/TUEV/TUAB use the same 16-ch bipolar montage as our LMDBs
    # (paper: "consistent with BIOT"); FACED/PhysioNet-MI/BCIC2020-3 (>18 channels)
    # used multiple BIOT sub-models per paper Appendix D.2, unlike our single-model
    # extended-channel-embedding adaptation -- large deltas there may reflect that
    # methodology difference rather than a reproduction bug.
    "FACED": {"metric": "cohen_kappa", "value": 0.4476},
    "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.4875},
    "ISRUC": {"metric": "cohen_kappa", "value": 0.7192},
    "CHB-MIT": {"metric": "auroc", "value": 0.8761},
    "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.3650},
    "Mumtaz2016": {"metric": "auroc", "value": 0.9758},
    "MentalArithmetic": {"metric": "auroc", "value": 0.7536},
    "TUEV": {"metric": "cohen_kappa", "value": 0.5273},
    "TUAB": {"metric": "auroc", "value": 0.8815},
}

LABRAM_PAPER_METRICS = {
    # LaBraM-Base's own reported test metric on each dataset, same source as
    # BIOT_PAPER_METRICS above (CBraMod paper's baseline tables, "LaBraM-Base" row).
    "FACED": {"metric": "cohen_kappa", "value": 0.4698},
    "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.4912},
    "ISRUC": {"metric": "cohen_kappa", "value": 0.7231},
    "CHB-MIT": {"metric": "auroc", "value": 0.8679},
    "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.3800},
    "Mumtaz2016": {"metric": "auroc", "value": 0.9782},
    "MentalArithmetic": {"metric": "auroc", "value": 0.7721},
    "TUEV": {"metric": "cohen_kappa", "value": 0.6637},
    "TUAB": {"metric": "auroc", "value": 0.9022},
}

# The CBraMod paper's 7 non-foundation (from-scratch, supervised) baselines,
# re-implemented by CBraMod's authors on BIOT's public code, as reported in
# pipeline/cbramod.pdf Table 2 (FACED), Table 3 (PhysioNet-MI), Table 7
# (ISRUC), Table 8 (CHB-MIT), Table 9 (BCIC2020-3), Table 10 (Mumtaz2016),
# Table 12 (MentalArithmetic), Table 13 (TUEV), Table 14 (TUAB). Same
# {metric, value} shape as CBRAMOD/BIOT/LABRAM_PAPER_METRICS above, keyed by
# model name then dataset.
NONFOUNDATION_PAPER_METRICS = {
    "EEGNet": {
        "FACED": {"metric": "cohen_kappa", "value": 0.3342},
        "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.4468},
        "ISRUC": {"metric": "cohen_kappa", "value": 0.7040},
        "CHB-MIT": {"metric": "auroc", "value": 0.8048},
        "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.3016},
        "Mumtaz2016": {"metric": "auroc", "value": 0.9639},
        "MentalArithmetic": {"metric": "auroc", "value": 0.7321},
        "TUEV": {"metric": "cohen_kappa", "value": 0.3577},
        "TUAB": {"metric": "auroc", "value": 0.8412},
    },
    "EEGConformer": {
        "FACED": {"metric": "cohen_kappa", "value": 0.3858},
        "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.4736},
        "ISRUC": {"metric": "cohen_kappa", "value": 0.7143},
        "CHB-MIT": {"metric": "auroc", "value": 0.8226},
        "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.3133},
        "Mumtaz2016": {"metric": "auroc", "value": 0.9702},
        "MentalArithmetic": {"metric": "auroc", "value": 0.7424},
        "TUEV": {"metric": "cohen_kappa", "value": 0.3967},
        "TUAB": {"metric": "auroc", "value": 0.8445},
    },
    "SPaRCNet": {
        "FACED": {"metric": "cohen_kappa", "value": 0.3978},
        "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.4564},
        "ISRUC": {"metric": "cohen_kappa", "value": 0.7097},
        "CHB-MIT": {"metric": "auroc", "value": 0.8143},
        "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.3033},
        "Mumtaz2016": {"metric": "auroc", "value": 0.9781},
        "MentalArithmetic": {"metric": "auroc", "value": 0.7418},
        "TUEV": {"metric": "cohen_kappa", "value": 0.4233},
        "TUAB": {"metric": "auroc", "value": 0.8676},
    },
    "ContraWR": {
        "FACED": {"metric": "cohen_kappa", "value": 0.4231},
        "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.4527},
        "ISRUC": {"metric": "cohen_kappa", "value": 0.7178},
        "CHB-MIT": {"metric": "auroc", "value": 0.8097},
        "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.3078},
        "Mumtaz2016": {"metric": "auroc", "value": 0.9621},
        "MentalArithmetic": {"metric": "auroc", "value": 0.7332},
        "TUEV": {"metric": "cohen_kappa", "value": 0.3912},
        "TUAB": {"metric": "auroc", "value": 0.8456},
    },
    "CNN-Transformer": {
        "FACED": {"metric": "cohen_kappa", "value": 0.4017},
        "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.4725},
        "ISRUC": {"metric": "cohen_kappa", "value": 0.7129},
        "CHB-MIT": {"metric": "auroc", "value": 0.8662},
        "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.3166},
        "Mumtaz2016": {"metric": "auroc", "value": 0.9742},
        "MentalArithmetic": {"metric": "auroc", "value": 0.7258},
        "TUEV": {"metric": "cohen_kappa", "value": 0.3815},
        "TUAB": {"metric": "auroc", "value": 0.8461},
    },
    "FFCL": {
        "FACED": {"metric": "cohen_kappa", "value": 0.3987},
        "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.4323},
        "ISRUC": {"metric": "cohen_kappa", "value": 0.7016},
        "CHB-MIT": {"metric": "auroc", "value": 0.8271},
        "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.3301},
        "Mumtaz2016": {"metric": "auroc", "value": 0.9753},
        "MentalArithmetic": {"metric": "auroc", "value": 0.7330},
        "TUEV": {"metric": "cohen_kappa", "value": 0.3732},
        "TUAB": {"metric": "auroc", "value": 0.8569},
    },
    "ST-Transformer": {
        "FACED": {"metric": "cohen_kappa", "value": 0.4137},
        "PhysioNet-MI": {"metric": "cohen_kappa", "value": 0.4712},
        "ISRUC": {"metric": "cohen_kappa", "value": 0.7013},
        "CHB-MIT": {"metric": "auroc", "value": 0.8237},
        "BCIC2020-3": {"metric": "cohen_kappa", "value": 0.2941},
        "Mumtaz2016": {"metric": "auroc", "value": 0.9594},
        "MentalArithmetic": {"metric": "auroc", "value": 0.7132},
        "TUEV": {"metric": "cohen_kappa", "value": 0.3765},
        "TUAB": {"metric": "auroc", "value": 0.8707},
    },
}


def safe_name(value: str) -> str:
    return value.lower().replace("-", "_").replace(" ", "_")
