# Downstream preprocessing

Modified downstream preprocessors live in this directory. The original CBraMod
reference scripts are not required for the current prepared LMDB datasets.

All downstream processors write LMDB datasets with this record format:

```python
{
    "sample": np.float32 array with shape (channels, seconds, 200),
    "label": int or float,
}
```

The last dimension is always one second at 200 Hz, matching the prompt
requirement. Values are stored in microvolts; divide by `100` in the dataset
loader before model input, as CBraMod does.

## Usage

Run the shared CLI:

```bash
python preprocessors/downstream.py \
  --dataset mentalarithmetic
```

or use a dataset wrapper:

```bash
python preprocessors/stress.py
python preprocessors/mumtaz.py
python preprocessors/physio.py
```

Defaults:

- Raw data root: `/work/hdd/bgby/ykim18/projects/datasets/downstream_datasets/<dataset>`
- Output LMDB: `/work/hdd/bgby/ykim18/projects/datasets/preprocessed/downstream/<dataset>`

Useful smoke-test options:

```bash
python preprocessors/downstream.py \
  --dataset chb-mit \
  --limit 1 \
  --max-files 1 \
  --out /tmp/chb_smoke \
  --map-size 1000000000
```

## Dataset names

Supported `--dataset` values:

- `faced`
- `seed-v`
- `physionet-mi`
- `shu-mi`
- `isruc`
- `chb-mit`
- `bcic2020-3`
- `mumtaz2016`
- `seed-vig`
- `mentalarithmetic`
- `tuev`
- `tuab`
- `bciciv2a`

Notes for the current local dataset tree:

- `faced` currently has raw `Data.zip`; this preprocessor expects the
  CBraMod-style `Processed_data` files.
- `shu-mi` currently has `mat_files.zip`; extract it first so `mat/*.mat`
  exists.
- `isruc` currently has `.rar` files; extract subgroup I first.
- `seed-v` and `seed-vig` appear empty locally.
- `bcic2020-3` train and validation work with installed packages. Test split
  needs `h5py` for MATLAB v7.3 files.
