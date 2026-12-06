#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import io
import pickle
import re
import zipfile
from pathlib import Path

import mne
import numpy as np
import scipy.io
from scipy import signal
from tqdm import tqdm

from common import (
    DOWNSTREAM_ROOT,
    DST_FS,
    LMDBDatasetWriter,
    PREPROCESSED_ROOT,
    bipolar_reference,
    cap_items,
    ensure_points,
    file_stem,
    fixed_length_patch,
    list_files,
    require_channels,
    resample_array,
    sanitize_key,
    split_by_counts,
    split_by_ratio,
    trim_and_patch,
    write_segmented_recording,
)


MONTAGE_PAIRS = [
    ("EEG FP1-REF", "EEG F7-REF"),
    ("EEG F7-REF", "EEG T3-REF"),
    ("EEG T3-REF", "EEG T5-REF"),
    ("EEG T5-REF", "EEG O1-REF"),
    ("EEG FP2-REF", "EEG F8-REF"),
    ("EEG F8-REF", "EEG T4-REF"),
    ("EEG T4-REF", "EEG T6-REF"),
    ("EEG T6-REF", "EEG O2-REF"),
    ("EEG FP1-REF", "EEG F3-REF"),
    ("EEG F3-REF", "EEG C3-REF"),
    ("EEG C3-REF", "EEG P3-REF"),
    ("EEG P3-REF", "EEG O1-REF"),
    ("EEG FP2-REF", "EEG F4-REF"),
    ("EEG F4-REF", "EEG C4-REF"),
    ("EEG C4-REF", "EEG P4-REF"),
    ("EEG P4-REF", "EEG O2-REF"),
]

CHB_CHANNELS = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
]

MUMTAZ_CHANNELS = [
    "EEG Fp1-LE",
    "EEG Fp2-LE",
    "EEG F3-LE",
    "EEG F4-LE",
    "EEG C3-LE",
    "EEG C4-LE",
    "EEG P3-LE",
    "EEG P4-LE",
    "EEG O1-LE",
    "EEG O2-LE",
    "EEG F7-LE",
    "EEG F8-LE",
    "EEG T3-LE",
    "EEG T4-LE",
    "EEG T5-LE",
    "EEG T6-LE",
    "EEG Fz-LE",
    "EEG Cz-LE",
    "EEG Pz-LE",
]

STRESS_CHANNELS = [
    "EEG Fp1",
    "EEG Fp2",
    "EEG F3",
    "EEG F4",
    "EEG F7",
    "EEG F8",
    "EEG T3",
    "EEG T4",
    "EEG C3",
    "EEG C4",
    "EEG T5",
    "EEG T6",
    "EEG P3",
    "EEG P4",
    "EEG O1",
    "EEG O2",
    "EEG Fz",
    "EEG Cz",
    "EEG Pz",
    "EEG A2-A1",
]

PHYSIO_CHANNELS = [
    "Fc5.",
    "Fc3.",
    "Fc1.",
    "Fcz.",
    "Fc2.",
    "Fc4.",
    "Fc6.",
    "C5..",
    "C3..",
    "C1..",
    "Cz..",
    "C2..",
    "C4..",
    "C6..",
    "Cp5.",
    "Cp3.",
    "Cp1.",
    "Cpz.",
    "Cp2.",
    "Cp4.",
    "Cp6.",
    "Fp1.",
    "Fpz.",
    "Fp2.",
    "Af7.",
    "Af3.",
    "Afz.",
    "Af4.",
    "Af8.",
    "F7..",
    "F5..",
    "F3..",
    "F1..",
    "Fz..",
    "F2..",
    "F4..",
    "F6..",
    "F8..",
    "Ft7.",
    "Ft8.",
    "T7..",
    "T8..",
    "T9..",
    "T10.",
    "Tp7.",
    "Tp8.",
    "P7..",
    "P5..",
    "P3..",
    "P1..",
    "Pz..",
    "P2..",
    "P4..",
    "P6..",
    "P8..",
    "Po7.",
    "Po3.",
    "Poz.",
    "Po4.",
    "Po8.",
    "O1..",
    "Oz..",
    "O2..",
    "Iz..",
]


def read_edf_uV(
    path: Path,
    channels: list[str] | None = None,
    resample: int = DST_FS,
    l_freq: float | None = None,
    h_freq: float | None = None,
    notch: float | None = None,
    average_ref: bool = False,
) -> np.ndarray:
    raw = mne.io.read_raw_edf(path, preload=True, encoding="latin1", verbose="ERROR")
    if channels is not None:
        require_channels(raw.info["ch_names"], channels)
        raw.pick_channels(channels, ordered=True, verbose="ERROR")
    if average_ref:
        raw.set_eeg_reference(ref_channels="average", verbose="ERROR")
    if l_freq is not None or h_freq is not None:
        raw.filter(l_freq=l_freq, h_freq=h_freq, verbose="ERROR")
    if notch is not None:
        raw.notch_filter(notch, verbose="ERROR")
    raw.resample(resample, verbose="ERROR")
    return raw.get_data(units="uV").astype(np.float32)


def preprocess_stress(args: argparse.Namespace) -> None:
    files = cap_items(list_files(args.root, ".edf"), args.limit)
    splits = split_by_counts(files, 56, 8)
    meta = {"dataset": "MentalArithmetic", "sample_shape": "20 x 5 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for split, split_files in splits.items():
            for path in tqdm(split_files, desc=f"stress:{split}"):
                data = read_edf_uV(path, STRESS_CHANNELS)
                label = int(path.stem.rsplit("_", 1)[1]) - 1
                write_segmented_recording(
                    writer, split, file_stem(path), data, label, segment_seconds=5
                )
    print_counts(args.out)


def preprocess_mumtaz(args: argparse.Namespace) -> None:
    files = [p for p in list_files(args.root, ".edf") if "TASK" not in p.name]
    h_files = sorted(p for p in files if not p.name.startswith("MDD"))
    mdd_files = sorted(p for p in files if p.name.startswith("MDD"))
    if args.limit > 0:
        h_files = h_files[: args.limit]
        mdd_files = mdd_files[: args.limit]
    splits = {
        "train": h_files[:40] + mdd_files[:42],
        "val": h_files[40:48] + mdd_files[42:52],
        "test": h_files[48:] + mdd_files[52:],
    }
    meta = {"dataset": "Mumtaz2016", "sample_shape": "19 x 5 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for split, split_files in splits.items():
            for path in tqdm(split_files, desc=f"mumtaz:{split}"):
                try:
                    data = read_edf_uV(path, MUMTAZ_CHANNELS, l_freq=0.3, h_freq=75, notch=50)
                except Exception as exc:
                    print(f"[skip] {path}: {exc}")
                    continue
                label = int(path.name.startswith("MDD"))
                write_segmented_recording(
                    writer, split, file_stem(path), data, label, segment_seconds=5
                )
    print_counts(args.out)


def preprocess_physio(args: argparse.Namespace) -> None:
    subject_dirs = sorted(p for p in Path(args.root).iterdir() if p.is_dir())
    subject_dirs = cap_items(subject_dirs, args.limit)
    splits = split_by_counts(subject_dirs, 70, 19)
    tasks = ["04", "06", "08", "10", "12", "14"]
    meta = {"dataset": "PhysioNet-MI", "sample_shape": "64 x 4 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for split, subjects in splits.items():
            for subject_dir in tqdm(subjects, desc=f"physio:{split}"):
                for task in tasks:
                    path = subject_dir / f"{subject_dir.name}R{task}.edf"
                    if not path.exists():
                        continue
                    try:
                        raw = mne.io.read_raw_edf(path, preload=True, encoding="latin1", verbose="ERROR")
                        raw.pick_channels(PHYSIO_CHANNELS, ordered=True, verbose="ERROR")
                        raw.set_eeg_reference(ref_channels="average", verbose="ERROR")
                        raw.filter(l_freq=0.3, h_freq=None, verbose="ERROR")
                        raw.notch_filter(60, verbose="ERROR")
                        raw.resample(DST_FS, verbose="ERROR")
                        events, event_dict = mne.events_from_annotations(raw, verbose="ERROR")
                        epochs = mne.Epochs(
                            raw,
                            events,
                            event_id=event_dict,
                            tmin=0,
                            tmax=4.0 - 1.0 / raw.info["sfreq"],
                            baseline=None,
                            preload=True,
                            verbose="ERROR",
                        )
                        data = epochs.get_data(units="uV").astype(np.float32)
                    except Exception as exc:
                        print(f"[skip] {path}: {exc}")
                        continue
                    for idx, (sample, event) in enumerate(zip(data, epochs.events[:, 2])):
                        if int(event) == event_dict.get("T0", 1):
                            continue
                        if task in {"04", "08", "12"}:
                            label = int(event) - 2
                        else:
                            label = int(event)
                        sample = fixed_length_patch(sample[:, -800:], 4)
                        writer.put(split, f"{path.stem}-{idx}", sample, label)
    print_counts(args.out)


def preprocess_shu(args: argparse.Namespace) -> None:
    root = Path(args.root)
    mat_root = root / "mat"
    files = sorted(mat_root.glob("*.mat")) if mat_root.exists() else sorted(root.glob("*.mat"))
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        raise FileNotFoundError(
            f"No extracted SHU .mat files found under {root}. Extract mat_files.zip first."
        )
    splits = split_by_counts(files, 75, 25)
    meta = {"dataset": "SHU-MI", "sample_shape": "32 x 4 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for split, split_files in splits.items():
            for path in tqdm(split_files, desc=f"shu:{split}"):
                mat = scipy.io.loadmat(path)
                eeg = mat["data"].astype(np.float32)
                labels = mat["labels"][0]
                eeg = signal.resample(eeg, 800, axis=2).astype(np.float32)
                eeg = eeg.reshape(eeg.shape[0], eeg.shape[1], 4, DST_FS)
                for idx, (sample, label) in enumerate(zip(eeg, labels)):
                    writer.put(split, f"{path.stem}-{idx}", sample, int(label) - 1)
    print_counts(args.out)


def _load_speech_mat(path: Path, key: str) -> tuple[np.ndarray, np.ndarray]:
    mat = scipy.io.loadmat(path)
    epo = mat[key][0, 0]
    eeg = epo["x"].transpose(2, 1, 0).astype(np.float32)
    labels = np.argmax(epo["y"].transpose(1, 0), axis=1).astype(np.int64)
    eeg = eeg[:, :, -768:]
    eeg = signal.resample(eeg, 600, axis=2).astype(np.float32)
    return eeg.reshape(eeg.shape[0], eeg.shape[1], 3, DST_FS), labels


def preprocess_speech(args: argparse.Namespace) -> None:
    root = Path(args.root)
    meta = {"dataset": "BCIC2020-3", "sample_shape": "64 x 3 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        split_info = [
            ("train", root / "training", "epo_train"),
            ("val", root / "validation", "epo_validation"),
        ]
        for split, folder, key in split_info:
            files = cap_items(sorted(folder.glob("*.mat")), args.limit)
            for path in tqdm(files, desc=f"speech:{split}"):
                eeg, labels = _load_speech_mat(path, key)
                for idx, (sample, label) in enumerate(zip(eeg, labels)):
                    writer.put(split, f"{split}-{path.stem}-{idx}", sample, int(label))
        test_dir = root / "test"
        if test_dir.exists():
            try:
                import h5py
                import pandas as pd

                answer_path = test_dir / "Track3_Answer Sheet_Test.xlsx"
                answer = pd.read_excel(answer_path).head(53).values
                answer = answer[2:, 1:][:, 1:30:2].transpose(1, 0)
                files = cap_items(sorted(test_dir.glob("*.mat")), args.limit)
                for file_idx, path in enumerate(tqdm(files, desc="speech:test")):
                    with h5py.File(path, "r") as h5:
                        eeg = np.asarray(h5["epo_test"]["x"], dtype=np.float32)
                    eeg = eeg[:, :, -768:]
                    eeg = signal.resample(eeg, 600, axis=2).astype(np.float32)
                    eeg = eeg.reshape(eeg.shape[0], eeg.shape[1], 3, DST_FS)
                    for idx, (sample, label) in enumerate(zip(eeg, answer[file_idx])):
                        writer.put("test", f"test-{path.stem}-{idx}", sample, int(label) - 1)
            except Exception as exc:
                print(f"[warn] skipped BCIC2020-3 test split: {exc}")
    print_counts(args.out)


def preprocess_faced(args: argparse.Namespace) -> None:
    root = Path(args.root)
    processed_root = root / "Processed_data"
    if not processed_root.exists():
        processed_root = root / "processed_data"
    files: list[Path] = []
    zip_path = root / "Data.zip"
    raw_root = root / "Data"
    if processed_root.exists():
        files = sorted(processed_root.iterdir())
    elif zip_path.exists():
        if not raw_root.exists():
            raise FileNotFoundError(
                "FACED Data.zip has not been extracted. Extract it under the FACED root first."
            )
        files = sorted(p for p in raw_root.iterdir() if p.is_dir() and (p / "data.bdf").exists())
    if args.limit > 0:
        files = files[: args.limit]
    labels = np.array(
        [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8],
        dtype=np.int64,
    )
    splits = split_by_counts(files, 80, 20)
    meta = {"dataset": "FACED", "sample_shape": "32 x 10 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for split, split_files in splits.items():
            for path in tqdm(split_files, desc=f"faced:{split}"):
                if path.is_file():
                    with open(path, "rb") as f:
                        array = pickle.load(f)
                    eeg = signal.resample(array, 6000, axis=2).astype(np.float32)
                    eeg = eeg.reshape(28, 32, 30, DST_FS)
                    trial_labels = labels
                    key_prefix = path.stem
                else:
                    try:
                        eeg, trial_labels = _load_faced_raw_trials(path, labels)
                    except Exception as exc:
                        print(f"[skip] {path}: {exc}")
                        continue
                    key_prefix = path.name
                for trial_idx, (trial, label) in enumerate(zip(eeg, trial_labels)):
                    for chunk_idx in range(3):
                        sample = trial[:, 10 * chunk_idx : 10 * (chunk_idx + 1), :]
                        writer.put(
                            split,
                            f"{key_prefix}-{trial_idx}-{chunk_idx}",
                            sample,
                            int(label),
                        )
    print_counts(args.out)


def _load_faced_raw_trials(subject_dir: Path, labels_by_vid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mat = scipy.io.loadmat(subject_dir / "After_remarks.mat")["After_remark"]
    vids = np.array([int(mat[i, 0]["vid"][0, 0]) for i in range(mat.shape[0])], dtype=np.int64)
    trial_labels = labels_by_vid[vids - 1]
    event_times = _parse_faced_event_times(subject_dir / "evt.bdf", len(vids))
    raw = mne.io.read_raw_bdf(subject_dir / "data.bdf", preload=False, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    trials = []
    for start_s, end_s in event_times:
        start = max(0, int(round(start_s * sfreq)))
        stop = min(raw.n_times, int(round(end_s * sfreq)))
        data = raw.get_data(start=start, stop=stop, units="uV").astype(np.float32)
        data = signal.resample(data, 30 * DST_FS, axis=1).astype(np.float32)
        trials.append(data.reshape(data.shape[0], 30, DST_FS))
    return np.stack(trials, axis=0), trial_labels


def _parse_faced_event_times(event_path: Path, expected_trials: int) -> list[tuple[float, float]]:
    text = event_path.read_bytes().decode("latin1", errors="ignore")
    nums = [float(x) for x in re.findall(r"\+(\d+\.\d+)", text)]
    triples: list[tuple[float, float, float]] = []
    idx = 0
    while idx + 2 < len(nums):
        first_gap = nums[idx + 1] - nums[idx]
        second_gap = nums[idx + 2] - nums[idx + 1]
        if 0.05 <= first_gap <= 0.2 and second_gap >= 20.0:
            triples.append((nums[idx], nums[idx + 1], nums[idx + 2]))
            idx += 3
        else:
            idx += 1
    if len(triples) < expected_trials:
        raise ValueError(f"expected {expected_trials} FACED event triples, got {len(triples)}")
    return [(start, end) for _, start, end in triples[:expected_trials]]


def preprocess_seedv(args: argparse.Namespace) -> None:
    root = Path(args.root) / "files"
    if not root.exists():
        root = Path(args.root)
    files = cap_items(sorted(root.glob("*.cnt")), args.limit)
    if not files:
        raise FileNotFoundError(f"No SEED-V .cnt files found under {root}")
    useless_ch = ["M1", "M2", "VEO", "HEO"]
    trials_of_sessions = {
        "1": {
            "start": [30, 132, 287, 555, 773, 982, 1271, 1628, 1730, 2025, 2227, 2435, 2667, 2932, 3204],
            "end": [102, 228, 524, 742, 920, 1240, 1568, 1697, 1994, 2166, 2401, 2607, 2901, 3172, 3359],
        },
        "2": {
            "start": [30, 299, 548, 646, 836, 1000, 1091, 1392, 1657, 1809, 1966, 2186, 2333, 2490, 2741],
            "end": [267, 488, 614, 773, 967, 1059, 1331, 1622, 1777, 1908, 2153, 2302, 2428, 2709, 2817],
        },
        "3": {
            "start": [30, 353, 478, 674, 825, 908, 1200, 1346, 1451, 1711, 2055, 2307, 2457, 2726, 2888],
            "end": [321, 418, 643, 764, 877, 1147, 1284, 1418, 1679, 1996, 2275, 2425, 2664, 2857, 3066],
        },
    }
    labels_of_sessions = {
        "1": [4, 1, 3, 2, 0, 4, 1, 3, 2, 0, 4, 1, 3, 2, 0],
        "2": [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
        "3": [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
    }
    trials_split = {"train": range(5), "val": range(5, 10), "test": range(10, 15)}
    meta = {"dataset": "SEED-V", "sample_shape": "62 x 1 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for path in tqdm(files, desc="seedv"):
            raw = mne.io.read_raw_cnt(path, preload=True, verbose="ERROR")
            raw.drop_channels([ch for ch in useless_ch if ch in raw.ch_names])
            raw.resample(DST_FS, verbose="ERROR")
            raw.filter(l_freq=0.3, h_freq=75, verbose="ERROR")
            data = raw.get_data(units="uV").astype(np.float32)
            session = path.stem.split("_")[1]
            labels = labels_of_sessions[session]
            for split, trial_ids in trials_split.items():
                for trial_id in trial_ids:
                    start = trials_of_sessions[session]["start"][trial_id] * DST_FS
                    end = trials_of_sessions[session]["end"][trial_id] * DST_FS
                    trial = data[:, start:end]
                    samples = trim_and_patch(trial, segment_seconds=1)
                    for idx, sample in enumerate(samples):
                        writer.put(split, f"{path.stem}-{trial_id}-{idx}", sample, labels[trial_id])
    print_counts(args.out)


def preprocess_seedvig(args: argparse.Namespace) -> None:
    root = Path(args.root)
    data_dir = root / "mat" / "Raw_Data"
    labels_dir = root / "mat" / "perclos_labels"
    if not data_dir.exists():
        data_dir = root / "Raw_Data"
        labels_dir = root / "perclos_labels"
    files = cap_items(sorted(data_dir.glob("*.mat")), args.limit)
    if not files:
        raise FileNotFoundError(f"No SEED-VIG .mat files found under {data_dir}")
    splits = split_by_counts(files, 15, 4)
    meta = {"dataset": "SEED-VIG", "sample_shape": "17 x 8 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for split, split_files in splits.items():
            for path in tqdm(split_files, desc=f"seedvig:{split}"):
                eeg = scipy.io.loadmat(path)["EEG"][0][0][0]
                labels = scipy.io.loadmat(labels_dir / path.name)["perclos"][:, 0]
                eeg = eeg.reshape(885, 8, DST_FS, 17).transpose(0, 3, 1, 2)
                for idx, (sample, label) in enumerate(zip(eeg, labels)):
                    writer.put(split, f"{path.stem}-{idx}", sample, float(label))
    print_counts(args.out)


def _parse_chb_summary(summary_path: Path) -> dict[str, list[tuple[int, int]]]:
    current_file: str | None = None
    seizure_count = 0
    output: dict[str, list[tuple[int, int]]] = {}
    lines = summary_path.read_text(errors="ignore").splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if line.startswith("File Name:"):
            current_file = line.split(":", 1)[1].strip()
            output.setdefault(current_file, [])
        elif line.startswith("Number of Seizures in File:"):
            seizure_count = int(line.rsplit(" ", 1)[-1])
        elif current_file and seizure_count and line.startswith("Seizure Start Time:"):
            start = int(line.split()[-2])
            if idx + 1 < len(lines) and "Seizure End Time" in lines[idx + 1]:
                end = int(lines[idx + 1].split()[-2])
                output.setdefault(current_file, []).append((start, end))
        idx += 1
    return output


def preprocess_chb(args: argparse.Namespace) -> None:
    root = Path(args.root)
    split_pats = {
        "test": {"chb23", "chb24"},
        "val": {"chb21", "chb22"},
    }
    meta = {"dataset": "CHB-MIT", "sample_shape": "16 x 10 x 200"}
    folders = cap_items(sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("chb")), args.limit)
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for folder in tqdm(folders, desc="chb"):
            split = "train"
            if folder.name in split_pats["val"]:
                split = "val"
            elif folder.name in split_pats["test"]:
                split = "test"
            summary = _parse_chb_summary(folder / f"{folder.name}-summary.txt")
            edf_files = sorted(folder.glob("*.edf"))
            if args.max_files > 0:
                edf_files = edf_files[: args.max_files]
            for path in edf_files:
                try:
                    raw = mne.io.read_raw_edf(path, preload=True, encoding="latin1", verbose="ERROR")
                    picked = []
                    for ch in CHB_CHANNELS:
                        if ch in raw.ch_names:
                            picked.append(ch)
                        elif f"{ch}-0" in raw.ch_names:
                            picked.append(f"{ch}-0")
                        elif f"{ch}-1" in raw.ch_names:
                            picked.append(f"{ch}-1")
                        else:
                            raise KeyError(ch)
                    raw.pick_channels(picked, ordered=True, verbose="ERROR")
                    raw.resample(DST_FS, verbose="ERROR")
                    data = raw.get_data(units="uV").astype(np.float32)
                    samples = trim_and_patch(data, segment_seconds=10)
                    seizures = summary.get(path.name, [])
                except Exception as exc:
                    print(f"[skip] {path}: {exc}")
                    continue
                for idx, sample in enumerate(samples):
                    start = idx * 10
                    end = start + 10
                    label = int(any(start < sz_end and end > sz_start for sz_start, sz_end in seizures))
                    writer.put(split, f"{folder.name}-{path.stem}-{idx}", sample, label)
    print_counts(args.out)


def preprocess_tuab(args: argparse.Namespace) -> None:
    root = Path(args.root) / "edf"
    if not root.exists():
        root = Path(args.root)
    channel_std = "01_tcp_ar"
    train_abn = root / "train" / "abnormal" / channel_std
    train_norm = root / "train" / "normal" / channel_std
    eval_abn = root / "eval" / "abnormal" / channel_std
    eval_norm = root / "eval" / "normal" / channel_std
    train_abn_sub = sorted({p.name.split("_")[0] for p in train_abn.glob("*.edf")})
    train_norm_sub = sorted({p.name.split("_")[0] for p in train_norm.glob("*.edf")})
    split_subs = {
        "train": set(train_abn_sub[: int(len(train_abn_sub) * 0.8)] + train_norm_sub[: int(len(train_norm_sub) * 0.8)]),
        "val": set(train_abn_sub[int(len(train_abn_sub) * 0.8) :] + train_norm_sub[int(len(train_norm_sub) * 0.8) :]),
    }
    jobs: list[tuple[str, Path, int]] = []
    for folder, label in [(train_abn, 1), (train_norm, 0)]:
        for path in sorted(folder.glob("*.edf")):
            split = "train" if path.name.split("_")[0] in split_subs["train"] else "val"
            jobs.append((split, path, label))
    for folder, label in [(eval_abn, 1), (eval_norm, 0)]:
        jobs.extend(("test", path, label) for path in sorted(folder.glob("*.edf")))
    if args.limit > 0:
        jobs = jobs[: args.limit]
    meta = {"dataset": "TUAB", "sample_shape": "16 x 10 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for split, path, label in tqdm(jobs, desc="tuab"):
            try:
                raw = mne.io.read_raw_edf(path, preload=True, encoding="latin1", verbose="ERROR")
                raw.resample(DST_FS, verbose="ERROR")
                raw.filter(l_freq=0.3, h_freq=75, verbose="ERROR")
                raw.notch_filter(60, verbose="ERROR")
                data = bipolar_reference(raw.get_data(units="uV"), raw.ch_names, MONTAGE_PAIRS)
            except Exception as exc:
                print(f"[skip] {path}: {exc}")
                continue
            write_segmented_recording(
                writer, split, file_stem(path), data, label, segment_seconds=10
            )
    print_counts(args.out)


def _read_tuev_events(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", ndmin=2)


def preprocess_tuev(args: argparse.Namespace) -> None:
    root = Path(args.root) / "edf"
    if not root.exists():
        root = Path(args.root)
    train_files = sorted((root / "train").rglob("*.edf"))
    eval_files = sorted((root / "eval").rglob("*.edf"))
    subjects = sorted({p.name.split("_")[0] for p in train_files})
    train_subjects = set(subjects[: int(len(subjects) * 0.8)])
    jobs: list[tuple[str, Path]] = [
        ("train" if p.name.split("_")[0] in train_subjects else "val", p)
        for p in train_files
    ]
    jobs.extend(("test", p) for p in eval_files)
    if args.limit > 0:
        jobs = jobs[: args.limit]
    meta = {"dataset": "TUEV", "sample_shape": "16 x 5 x 200", "labels": "0..5"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for split, path in tqdm(jobs, desc="tuev"):
            rec_path = path.with_suffix(".rec")
            if not rec_path.exists():
                continue
            try:
                raw = mne.io.read_raw_edf(path, preload=True, encoding="latin1", verbose="ERROR")
                raw.resample(DST_FS, verbose="ERROR")
                raw.filter(l_freq=0.3, h_freq=75, verbose="ERROR")
                raw.notch_filter(60, verbose="ERROR")
                data = bipolar_reference(raw.get_data(units="uV"), raw.ch_names, MONTAGE_PAIRS)
                padded = np.concatenate([data, data, data], axis=1)
                offset = data.shape[1]
                events = _read_tuev_events(rec_path)
            except Exception as exc:
                print(f"[skip] {path}: {exc}")
                continue
            for idx, event in enumerate(events):
                start = int(round(float(event[1]) * DST_FS))
                end = int(round(float(event[2]) * DST_FS))
                window = padded[:, offset + start - 2 * DST_FS : offset + end + 2 * DST_FS]
                window = ensure_points(window, 5 * DST_FS)
                sample = fixed_length_patch(window, 5)
                label = int(event[3]) - 1
                writer.put(split, f"{path.stem}-{idx}", sample, label)
    print_counts(args.out)


def preprocess_bciciv2a(args: argparse.Namespace) -> None:
    root = Path(args.root)
    files_dict = {
        "train": ["A01E.mat", "A01T.mat", "A02E.mat", "A02T.mat", "A03E.mat", "A03T.mat", "A04E.mat", "A04T.mat", "A05E.mat", "A05T.mat"],
        "val": ["A06E.mat", "A06T.mat", "A07E.mat", "A07T.mat"],
        "test": ["A08E.mat", "A08T.mat", "A09E.mat", "A09T.mat"],
    }
    meta = {"dataset": "BCIC-IV-2a", "sample_shape": "22 x 4 x 200"}
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for split, names in files_dict.items():
            if args.limit > 0:
                names = names[: args.limit]
            for name in tqdm(names, desc=f"bciciv2a:{split}"):
                path = root / name
                if not path.exists():
                    continue
                mat = scipy.io.loadmat(path)
                for run_idx in range(3, len(mat["data"][0])):
                    run = mat["data"][0, run_idx][0, 0]
                    raw_data = run[0][:, :22].astype(np.float32)
                    events = run[1][:, 0].tolist()
                    labels = run[2][:, 0]
                    events.append(raw_data.shape[0])
                    for idx, label in enumerate(labels):
                        start, end = events[idx], events[idx + 1]
                        sample = raw_data[start:end].T
                        sample = sample - np.mean(sample, axis=0, keepdims=True)
                        b, a = signal.butter(5, [0.3 / 125, 50 / 125], btype="band")
                        sample = signal.lfilter(b, a, sample, axis=-1)
                        sample = sample[:, 2 * 250 : 6 * 250]
                        sample = signal.resample(sample, 800, axis=-1).astype(np.float32)
                        writer.put(split, f"{path.stem}-{run_idx}-{idx}", fixed_length_patch(sample, 4), int(label) - 1)
    print_counts(args.out)


def preprocess_isruc(args: argparse.Namespace) -> None:
    root = Path(args.root)
    pairs = []
    for subject in range(1, 101):
        rec = root / "subgroupI" / str(subject) / f"{subject}.rec"
        lab = root / "subgroupI" / str(subject) / f"{subject}_1.txt"
        if not rec.exists():
            rec = root / str(subject) / f"{subject}.rec"
            lab = root / str(subject) / f"{subject}_1.txt"
        if rec.exists() and lab.exists():
            pairs.append((subject, rec, lab))
    if args.limit > 0:
        pairs = pairs[: args.limit]
    if not pairs:
        raise FileNotFoundError(
            f"No extracted ISRUC subgroupI records found under {root}. Extract the .rar files first."
        )
    label2id = {"0": 0, "1": 1, "2": 2, "3": 3, "5": 4}
    meta = {"dataset": "ISRUC", "sample_shape": "6 x 30 x 200"}
    isruc_edf = _load_isruc_edf_reader()
    with LMDBDatasetWriter(args.out, args.map_size, meta=meta) as writer:
        for subject, rec, lab in tqdm(pairs, desc="isruc"):
            split = "train" if subject <= 80 else "val" if subject <= 90 else "test"
            raw = isruc_edf.read_raw_edf(rec, preload=True, encoding="latin1", verbose="ERROR")
            raw.filter(0.3, 35, verbose="ERROR")
            raw.notch_filter(50, verbose="ERROR")
            raw.resample(DST_FS, verbose="ERROR")
            data = raw.get_data(units="uV").astype(np.float32)
            data = data[2:8]
            labels = [label2id[line.strip()] for line in lab.read_text().splitlines() if line.strip()]
            samples = trim_and_patch(data, segment_seconds=30)
            n = min(len(samples), len(labels))
            for idx in range(n):
                writer.put(split, f"ISRUC-group1-{subject}-{idx}", samples[idx], int(labels[idx]))
    print_counts(args.out)


def _load_isruc_edf_reader():
    path = Path(__file__).resolve().parents[1] / "cbramod_preprocessors" / "ISRUC" / "edf_.py"
    spec = importlib.util.spec_from_file_location("isruc_edf_reader", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load ISRUC EDF reader from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROCESSORS = {
    "faced": preprocess_faced,
    "seed-v": preprocess_seedv,
    "seedv": preprocess_seedv,
    "physionet-mi": preprocess_physio,
    "physio": preprocess_physio,
    "shu-mi": preprocess_shu,
    "shu": preprocess_shu,
    "isruc": preprocess_isruc,
    "chb-mit": preprocess_chb,
    "chb": preprocess_chb,
    "bcic2020-3": preprocess_speech,
    "speech": preprocess_speech,
    "mumtaz2016": preprocess_mumtaz,
    "mumtaz": preprocess_mumtaz,
    "seed-vig": preprocess_seedvig,
    "seedvig": preprocess_seedvig,
    "mentalarithmetic": preprocess_stress,
    "stress": preprocess_stress,
    "tuev": preprocess_tuev,
    "tuab": preprocess_tuab,
    "bciciv2a": preprocess_bciciv2a,
    "bcic-iv-2a": preprocess_bciciv2a,
}

DEFAULT_ROOTS = {
    "faced": DOWNSTREAM_ROOT / "faced",
    "seed-v": DOWNSTREAM_ROOT / "seed-v",
    "physionet-mi": DOWNSTREAM_ROOT / "physionet-mi",
    "shu-mi": DOWNSTREAM_ROOT / "shu-mi",
    "isruc": DOWNSTREAM_ROOT / "isruc",
    "chb-mit": DOWNSTREAM_ROOT / "chb-mit",
    "bcic2020-3": DOWNSTREAM_ROOT / "bcic2020-3",
    "mumtaz2016": DOWNSTREAM_ROOT / "mumtaz2016",
    "seed-vig": DOWNSTREAM_ROOT / "seed-vig",
    "mentalarithmetic": DOWNSTREAM_ROOT / "mentalarithmetic",
    "tuev": DOWNSTREAM_ROOT / "tuev",
    "tuab": DOWNSTREAM_ROOT / "tuab",
    "bciciv2a": DOWNSTREAM_ROOT / "bciciv2a",
}


def canonical_dataset(name: str) -> str:
    key = name.lower()
    aliases = {
        "physio": "physionet-mi",
        "shu": "shu-mi",
        "seedv": "seed-v",
        "seedvig": "seed-vig",
        "chb": "chb-mit",
        "speech": "bcic2020-3",
        "mumtaz": "mumtaz2016",
        "stress": "mentalarithmetic",
        "bcic-iv-2a": "bciciv2a",
    }
    return aliases.get(key, key)


def print_counts(path: Path) -> None:
    import lmdb

    env = lmdb.open(str(path), readonly=True, lock=False)
    with env.begin() as txn:
        keys = pickle.loads(txn.get(b"__keys__"))
    env.close()
    total = sum(len(v) for v in keys.values())
    print(f"[done] {path} train={len(keys['train'])} val={len(keys['val'])} test={len(keys['test'])} total={total}")


def build_parser(default_dataset: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess downstream EEG datasets to LMDB.")
    parser.add_argument(
        "--dataset",
        default=default_dataset,
        choices=sorted(PROCESSORS.keys()),
        help="dataset to preprocess",
    )
    parser.add_argument("--root", type=Path, default=None, help="raw dataset root")
    parser.add_argument("--out", type=Path, default=None, help="output LMDB directory")
    parser.add_argument("--limit", type=int, default=-1, help="limit files or subjects for smoke tests")
    parser.add_argument("--max-files", type=int, default=-1, help="limit EDF files per subject where applicable")
    parser.add_argument("--map-size", type=int, default=128 * 1024**3)
    return parser


def main(default_dataset: str | None = None) -> None:
    parser = build_parser(default_dataset)
    args = parser.parse_args()
    if args.dataset is None:
        parser.error("--dataset is required")
    dataset = canonical_dataset(args.dataset)
    args.dataset = dataset
    args.root = args.root or DEFAULT_ROOTS[dataset]
    args.out = args.out or PREPROCESSED_ROOT / sanitize_key(dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[preprocess] dataset={dataset} root={args.root} out={args.out}")
    PROCESSORS[dataset](args)


if __name__ == "__main__":
    main()
