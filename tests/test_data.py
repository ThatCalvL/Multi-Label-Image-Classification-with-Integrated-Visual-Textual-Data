import numpy as np
import pytest

from mlic import data


def write(tmp_path, body):
    path = tmp_path / "x.csv"
    path.write_text("ImageID,Labels,Caption\n" + body)
    return path


def test_parser_handles_quotes_commas_and_trailing_slash(tmp_path):
    df = data.read_csv(
        write(
            tmp_path,
            '0.jpg,1,"A man, a plan."\n'
            '1.jpg,3 13,"sign that reads "COURT"/"\n'
            '2.jpg,1 18,"inside of a room/"\n'
            "3.jpg,2,plain text\n"
            '4.jpg,2,"broken\nacross lines"\n',
        )
    )
    assert df.Caption.tolist() == [
        "A man, a plan.",
        'sign that reads "COURT"',
        "inside of a room",
        "plain text",
        "broken across lines",
    ]


def test_label_round_trip():
    import pandas as pd

    y = data.encode_labels(pd.Series(["1 19", "13", "8 3 13"]))
    assert y.sum() == 6
    assert data.decode_labels(y) == ["1 19", "13", "3 8 13"]


def test_splits_are_disjoint_and_cover_everything():
    rng = np.random.default_rng(0)
    y = (rng.random((2000, 18)) < 0.1).astype(np.float32)
    y[y.sum(1) == 0, 0] = 1
    s = data.make_splits(y)
    assert np.array_equal(np.sort(np.concatenate(list(s.values()))), np.arange(2000))
    assert np.array_equal(s["test"], data.make_splits(y)["test"])


@pytest.mark.skipif(not data.DATA_ROOT.exists(), reason="dataset not downloaded")
def test_real_dataset_is_complete():
    train = data.read_csv(data.DATA_ROOT / "train.csv")
    test = data.read_csv(data.DATA_ROOT / "test.csv")
    assert (len(train), len(test)) == (30000, 10000)
    ids = set(train.ImageID) | set(test.ImageID)
    assert ids == {p.name for p in (data.DATA_ROOT / "data").glob("*.jpg")}
    y = data.encode_labels(train.Labels)
    for part in data.make_splits(y).values():
        assert y[part].sum(0).min() >= 20
