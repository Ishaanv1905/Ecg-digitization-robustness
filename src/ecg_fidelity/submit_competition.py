"""Competition submission: digitize the hidden test images and write the submission file.

python -m ecg_fidelity.submit_competition --digitiser-dir ECG-Digitiser --out /kaggle/working

Runs inside a Kaggle notebook with internet off, as the competition requires. Each test image
is traced by ECG-Digitiser exactly as in digitize_competition, and each lead's trace is
resampled to the number of rows test.csv asks for at that ECG's sampling rate. A lead the
digitizer did not find, and every lead of an image it failed on, is submitted as 0 mV.

The submission has one row per sample: id ``{ecg}_{row}_{lead}`` and the value in mV.
"""

import argparse
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .digitize_competition import EcgDigitiser
from .perturbations import PRINTOUT_COLUMNS

log = logging.getLogger(__name__)

COLUMN_SECONDS = 2.5


def find_test_dir(root: Path = Path("/kaggle/input")) -> Path:
    """Locate the attached competition data: the folder holding test.csv and test/."""
    for candidate in sorted(root.rglob("test.csv")):
        if (candidate.parent / "test").is_dir():
            return candidate.parent
    raise FileNotFoundError(f"no test.csv next to a test/ folder under {root}")


def lead_values(trace: np.ndarray | None, lead: str, rows: int, fs: float, trace_fs: float):
    """One lead's submitted values: ``rows`` samples at ``fs``, in mV.

    A trace covering more than half of the requested time (the 10 s rhythm strip, or a
    2.5 s lead asked for 2.5 s) is stretched over all rows. A short trace asked for a longer
    time, such as lead II read from its column when the rhythm strip was missed, is put at
    the start of its printout column and the rest is 0 mV.
    """
    out = np.zeros(rows, dtype=np.float32)
    if trace is None or len(trace) < 2 or rows == 0:
        return out
    trace = np.nan_to_num(np.asarray(trace, dtype=np.float64))
    seconds, wanted = len(trace) / trace_fs, rows / fs
    if seconds > wanted / 2:
        samples, start = rows, 0
    else:
        samples = min(int(round(seconds * fs)), rows)
        column = PRINTOUT_COLUMNS.get(lead.upper(), 0)
        start = min(int(round(column * COLUMN_SECONDS * fs)), rows - samples)
    where = np.minimum(np.arange(samples) * len(trace) / samples, len(trace) - 1)
    out[start : start + samples] = np.interp(where, np.arange(len(trace)), trace)
    return out


def ecg_rows(ecg: str, leads: pd.DataFrame, traces: dict) -> tuple[list[np.ndarray], list]:
    """The ids and values of one ECG, in the order of its rows in test.csv."""
    ids, values = [], []
    for lead, rows, fs in leads[["lead", "number_of_rows", "fs"]].itertuples(index=False):
        rows = int(rows)
        found = traces.get(str(lead).upper())
        values.append(lead_values(found, str(lead), rows, float(fs), EcgDigitiser.fs))
        ids.append(np.char.add(np.char.add(f"{ecg}_", np.arange(rows).astype(str)), f"_{lead}"))
    return ids, values


def match_sample(submission: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Put the rows in the order of the sample submission, when the competition gives one."""
    paths = sorted(root.glob("sample_submission.*"))
    if not paths:
        log.info("no sample submission found; rows follow test.csv")
        return submission
    path = paths[0]
    if path.suffix == ".parquet":
        sample_ids = pd.read_parquet(path, columns=["id"])["id"].astype(str)
    else:
        sample_ids = pd.read_csv(path, usecols=["id"], dtype={"id": str})["id"]
    if len(sample_ids) == len(submission) and (sample_ids.to_numpy() == submission["id"]).all():
        return submission
    ordered = submission.set_index("id")["value"].reindex(sample_ids)
    missing = int(ordered.isna().sum())
    log.warning("reordered to the sample submission; %d of its ids had no value", missing)
    return pd.DataFrame({"id": sample_ids.to_numpy(), "value": ordered.fillna(0).to_numpy()})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--competition-dir", type=Path, help="default: found under /kaggle/input")
    parser.add_argument("--digitiser-dir", type=Path, default=Path("ECG-Digitiser"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--batch", type=int, default=32, help="images segmented together")
    parser.add_argument("--max-side", type=int, default=2200, help="shrink larger images to this")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, digitiser=None) -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    root = args.competition_dir or find_test_dir()
    test = pd.read_csv(root / "test.csv", dtype={"id": str, "lead": str})
    ecgs = list(dict.fromkeys(test["id"]))
    log.info("%d test ECGs, %d leads, %d rows to submit", len(ecgs), len(test),
             int(test["number_of_rows"].sum()))  # fmt: skip
    if digitiser is None:
        # Test-time flips are skipped, as in the evaluation: they quadruple segmentation time.
        digitiser = EcgDigitiser.load(
            args.digitiser_dir, args.device, mirroring=False, max_side=args.max_side
        )

    by_ecg = dict(tuple(test.groupby("id", sort=False)))
    ids, values, failed = [], [], 0
    for first in range(0, len(ecgs), args.batch):
        batch = ecgs[first : first + args.batch]
        results = digitiser.digitize([root / "test" / f"{ecg}.png" for ecg in batch],
                                     args.out / "work")  # fmt: skip
        for ecg, result in zip(batch, results, strict=True):
            failed += "error" in result
            ecg_ids, ecg_values = ecg_rows(ecg, by_ecg[ecg], result.get("traces", {}))
            ids += ecg_ids
            values += ecg_values
        done = first + len(batch)
        remaining = (time.time() - started) / done * (len(ecgs) - done)
        log.info("digitized %d/%d images, about %.0f min left", done, len(ecgs), remaining / 60)

    submission = pd.DataFrame({"id": np.concatenate(ids), "value": np.concatenate(values)})
    submission = match_sample(submission, root)
    submission.to_csv(args.out / "submission.csv", index=False, float_format="%.4f")
    shutil.rmtree(args.out / "work", ignore_errors=True)
    log.info("wrote %d rows; %d of %d images failed and were submitted as 0 mV; %.0f min",
             len(submission), failed, len(ecgs), (time.time() - started) / 60)  # fmt: skip
    return submission


if __name__ == "__main__":
    main()
