"""T7 tests: synthetic tf gz files -> joined per-(item,pos) parquet cache."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

import src.build_cache as bc

# Two-rung mini-ladder (monkeypatched over "qwen") keeps fixtures hand-checkable.
TEST_RUNGS = [("qwen0.5b", 0.5), ("qwen1.5b", 1.5)]
GEN, DS = "qwen72b", "gsm8k"


def _tok(tok_id, char_s, char_e, lp, rank, argmax_id, ent):
    # tf record layout: [tok_id, char_s, char_e, target_lp, target_rank,
    #                    argmax_id, ent20, top20_ids, top20_lps]
    return [tok_id, char_s, char_e, lp, rank, argmax_id, ent,
            [argmax_id, tok_id], [-0.1, lp]]


# rung 0: item a (3 pos), item b (2 pos)
R0_ITEMS = [
    {"item_id": "a", "n_prompt_toks": 10, "toks": [
        _tok(11, 0, 3, -0.5, 1, 11, 1.0),
        _tok(12, 3, 5, -2.0, 3, 99, 2.0),
        # rank=2 but argmax_id == tok_id: am must still be False (rank rules)
        _tok(13, 5, 9, -1.0, 2, 13, 0.5),
    ]},
    {"item_id": "b", "n_prompt_toks": 12, "toks": [
        _tok(21, 0, 2, -0.1, 1, 21, 0.1),
        _tok(22, 2, 6, -3.5, 7, 88, 3.0),
    ]},
]
# rung 1: same (item, pos) keys, different scores
R1_ITEMS = [
    {"item_id": "a", "n_prompt_toks": 10, "toks": [
        _tok(11, 0, 3, -0.2, 1, 11, 0.8),
        _tok(12, 3, 5, -1.5, 2, 77, 1.5),
        _tok(13, 5, 9, -0.9, 1, 13, 0.4),
    ]},
    {"item_id": "b", "n_prompt_toks": 12, "toks": [
        _tok(21, 0, 2, -0.05, 1, 21, 0.05),
        _tok(22, 2, 6, -2.5, 4, 66, 2.5),
    ]},
]


def _write_tf(tf_root, rung_key, items):
    path = tf_root / rung_key / GEN / f"{DS}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


@pytest.fixture
def tf_root(tmp_path, monkeypatch):
    monkeypatch.setitem(bc.LADDER_RUNGS, "qwen", TEST_RUNGS)
    root = tmp_path / "tf"
    _write_tf(root, "qwen0.5b", R0_ITEMS)
    _write_tf(root, "qwen1.5b", R1_ITEMS)
    return root


def _build(tf_root, tmp_path):
    out = bc.build_cache(tf_root, "qwen", GEN, DS, tmp_path / "cache")
    return out, pd.read_parquet(out)


def test_join_happy_path(tf_root, tmp_path):
    out, df = _build(tf_root, tmp_path)
    assert out == tmp_path / "cache" / "qwen" / GEN / f"{DS}.parquet"
    assert out.exists()
    assert len(df) == 5  # zero-mismatch inner join keeps every (item, pos)
    assert list(df.columns) == [
        "item_id", "pos", "tok_id", "char_s", "char_e",
        "lp_r0", "rank_r0", "am_r0", "ent_r0",
        "lp_r1", "rank_r1", "am_r1", "ent_r1",
    ]
    row = df[(df.item_id == "a") & (df.pos == 1)].iloc[0]
    assert row.tok_id == 12 and row.char_s == 3 and row.char_e == 5
    assert row.lp_r0 == pytest.approx(-2.0)
    assert row.rank_r0 == 3
    assert row.ent_r0 == pytest.approx(2.0)
    assert row.lp_r1 == pytest.approx(-1.5)
    assert row.rank_r1 == 2
    assert row.ent_r1 == pytest.approx(1.5)
    # rows sorted by (item_id, pos)
    keys = list(zip(df.item_id, df.pos))
    assert keys == sorted(keys)


def test_dtypes(tf_root, tmp_path):
    _, df = _build(tf_root, tmp_path)
    assert df.item_id.dtype == object
    for col in ("pos", "tok_id", "char_s", "char_e", "rank_r0", "rank_r1"):
        assert df[col].dtype == np.int32, col
    for col in ("lp_r0", "ent_r0", "lp_r1", "ent_r1"):
        assert df[col].dtype == np.float32, col
    for col in ("am_r0", "am_r1"):
        assert df[col].dtype == np.bool_, col


def test_argmax_match_is_rank_eq_1(tf_root, tmp_path):
    _, df = _build(tf_root, tmp_path)
    a = df[df.item_id == "a"].set_index("pos")
    assert a.loc[0, "am_r0"] == True  # noqa: E712  rank 1
    assert a.loc[1, "am_r0"] == False  # noqa: E712  rank 3
    # rank 2 with argmax_id == tok_id: still NOT a match (rank decides)
    assert a.loc[2, "am_r0"] == False  # noqa: E712
    assert a.loc[2, "am_r1"] == True  # noqa: E712  rank 1 in rung 1
    b = df[df.item_id == "b"].set_index("pos")
    assert list(b.am_r0) == [True, False]
    assert list(b.am_r1) == [True, False]


def test_missing_item_raises(tmp_path, monkeypatch):
    monkeypatch.setitem(bc.LADDER_RUNGS, "qwen", TEST_RUNGS)
    root = tmp_path / "tf"
    _write_tf(root, "qwen0.5b", R0_ITEMS)
    _write_tf(root, "qwen1.5b", R1_ITEMS[:1])  # item b missing: 2/5 rows = 40%
    with pytest.raises(ValueError, match="[Mm]ismatch"):
        bc.build_cache(root, "qwen", GEN, DS, tmp_path / "cache")


def test_truncated_item_raises(tmp_path, monkeypatch):
    monkeypatch.setitem(bc.LADDER_RUNGS, "qwen", TEST_RUNGS)
    root = tmp_path / "tf"
    _write_tf(root, "qwen0.5b", R0_ITEMS)
    truncated = [dict(R1_ITEMS[0], toks=R1_ITEMS[0]["toks"][:2]), R1_ITEMS[1]]
    _write_tf(root, "qwen1.5b", truncated)  # 1/5 rows = 20% mismatch
    with pytest.raises(ValueError, match="[Mm]ismatch"):
        bc.build_cache(root, "qwen", GEN, DS, tmp_path / "cache")


def test_missing_rung_file_raises(tmp_path, monkeypatch):
    monkeypatch.setitem(bc.LADDER_RUNGS, "qwen", TEST_RUNGS)
    root = tmp_path / "tf"
    _write_tf(root, "qwen0.5b", R0_ITEMS)  # no qwen1.5b file at all
    with pytest.raises(FileNotFoundError):
        bc.build_cache(root, "qwen", GEN, DS, tmp_path / "cache")


def test_cli_main(tf_root, tmp_path, capsys):
    out_dir = tmp_path / "cache"
    bc.main(["--tf", str(tf_root), "--ladder", "qwen", "--generator", GEN,
             "--dataset", DS, "--out", str(out_dir)])
    expected = out_dir / "qwen" / GEN / f"{DS}.parquet"
    assert expected.exists()
    assert str(expected) in capsys.readouterr().out
