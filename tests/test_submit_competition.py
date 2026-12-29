import numpy as np
import pandas as pd
import pytest

from ecg_fidelity import submit_competition
from ecg_fidelity.submit_competition import lead_values

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def wave(seconds, fs=500):
    return np.sin(2 * np.pi * 1.3 * np.arange(int(seconds * fs)) / fs)


def test_a_trace_of_the_requested_length_is_kept_sample_for_sample():
    trace = wave(2.5)
    np.testing.assert_allclose(lead_values(trace, "V1", 1250, 500, 500), trace, atol=1e-6)


def test_a_trace_is_resampled_to_the_requested_rate():
    out = lead_values(wave(10), "II", 2500, 250, 500)
    np.testing.assert_allclose(out, wave(10, 250), atol=1e-3)


def test_a_short_lead_ii_fills_only_its_printed_column():
    out = lead_values(wave(2.5), "II", 5000, 500, 500)
    np.testing.assert_allclose(out[:1250], wave(2.5), atol=1e-6)
    assert (out[1250:] == 0).all()


def test_missing_or_broken_traces_are_zero():
    assert (lead_values(None, "V2", 1250, 500, 500) == 0).all()
    out = lead_values(np.full(1250, np.nan), "V2", 1250, 500, 500)
    assert out.shape == (1250,) and (out == 0).all()


class StubDigitiser:
    """Returns a perfect 12-lead trace for image 11 and fails on image 12."""

    fs = 500

    def digitize(self, paths, work):
        results = []
        for path in paths:
            if path.stem == "12":
                results.append({"error": "vectorise: ValueError: no lead found"})
                continue
            traces = {lead.upper(): wave(10 if lead == "II" else 2.5) for lead in LEADS}
            results.append({"traces": traces})
        return results


@pytest.fixture
def test_dir(tmp_path):
    from PIL import Image

    root = tmp_path / "comp"
    (root / "test").mkdir(parents=True)
    rows = []
    for ecg, fs in (("11", 500), ("12", 250)):
        Image.new("RGB", (40, 30)).save(root / "test" / f"{ecg}.png")
        for lead in LEADS:
            seconds = 10 if lead == "II" else 2.5
            rows.append({"id": ecg, "lead": lead, "fs": fs, "number_of_rows": int(seconds * fs)})
    pd.DataFrame(rows).to_csv(root / "test.csv", index=False)
    return root


def test_submission_has_one_row_per_requested_sample(test_dir, tmp_path):
    out = tmp_path / "out"
    submission = submit_competition.main(
        ["--competition-dir", str(test_dir), "--out", str(out), "--batch", "1"],
        digitiser=StubDigitiser(),
    )
    written = pd.read_csv(out / "submission.csv")
    assert list(written.columns) == ["id", "value"]
    assert len(written) == len(submission) == 11 * 1250 + 5000 + 11 * 625 + 2500
    assert written["id"].iloc[0] == "11_0_I" and written["id"].iloc[-1] == "12_624_V6"
    lead_ii = written[written["id"].str.match(r"11_\d+_II$")]["value"].to_numpy()
    np.testing.assert_allclose(lead_ii, wave(10), atol=1e-4)
    assert (written[written["id"].str.startswith("12_")]["value"] == 0).all()
    assert not (out / "work").exists()


def test_rows_follow_the_sample_submission(test_dir, tmp_path):
    test = pd.read_csv(test_dir / "test.csv", dtype={"id": str})
    ids = [f"{e}_{r}_{lead}" for e, lead, n in test[["id", "lead", "number_of_rows"]].values
           for r in range(n)]  # fmt: skip
    pd.DataFrame({"id": ids[::-1], "value": 0.0}).to_csv(test_dir / "sample_submission.csv")
    out = tmp_path / "out"
    submission = submit_competition.main(
        ["--competition-dir", str(test_dir), "--out", str(out)], digitiser=StubDigitiser()
    )
    assert submission["id"].tolist() == ids[::-1]
    first_of_ii = submission.set_index("id").loc["11_125_II", "value"]
    assert first_of_ii == pytest.approx(wave(10)[125], abs=1e-6)
