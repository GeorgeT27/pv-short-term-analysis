"""pvcore.ds_io：找文件（目录 / 起报文件名）与安全读取，缺东西只告警不退出。"""
import pandas as pd

from pvcore.ds_io import issue_files, model_columns, read_parquet_safe, resolve_parquet


def _write(path, update_time="2026-11-09 10:14", **extra):
    df = pd.DataFrame({"station": ["plant_guangfu1358"],
                       "timestamp_win": [pd.Timestamp("2026-11-09 10:00")],
                       "A": [[1.0, 2.0]],
                       "update_time": [pd.Timestamp(update_time)], **extra})
    df.to_parquet(path)
    return str(path)


def test_resolve_dir_with_one_file(tmp_path):
    p = _write(tmp_path / "202611091000_x.parquet")
    assert resolve_parquet(str(tmp_path), "predict") == p


def test_resolve_dir_picks_latest_update_time(tmp_path, capsys):
    _write(tmp_path / "a.parquet", "2026-11-09 10:50")
    _write(tmp_path / "b.parquet", "2026-11-09 10:14")
    assert resolve_parquet(str(tmp_path), "predict").endswith("a.parquet")
    assert "[warn]" in capsys.readouterr().out


def test_resolve_missing_returns_none_and_warns(tmp_path, capsys):
    assert resolve_parquet(str(tmp_path / "nope"), "predict") is None
    assert "[warn]" in capsys.readouterr().out
    (tmp_path / "empty").mkdir()
    assert resolve_parquet(str(tmp_path / "empty"), "predict") is None


def test_issue_files_parses_token_and_dedups(tmp_path):
    _write(tmp_path / "202611090215_20261109030000.parquet")
    _write(tmp_path / "202611090230_a.parquet", "2026-11-09 03:00")
    b = _write(tmp_path / "202611090230_b.parquet", "2026-11-09 03:30")
    (tmp_path / "readme.txt").write_text("x")
    got = issue_files(str(tmp_path), "ultra")
    assert sorted(got) == [pd.Timestamp("2026-11-09 02:15"), pd.Timestamp("2026-11-09 02:30")]
    assert got[pd.Timestamp("2026-11-09 02:30")] == b


def test_issue_files_missing_dir_is_empty(tmp_path, capsys):
    assert issue_files(str(tmp_path / "nope"), "ultra") == {}
    assert "[warn]" in capsys.readouterr().out


def test_model_columns_skips_scalars(tmp_path):
    df = pd.read_parquet(_write(tmp_path / "x.parquet", cap=[5.0]))
    assert model_columns(df) == ["A"]


def test_read_parquet_safe_ignores_unknown_columns(tmp_path, capsys):
    p = _write(tmp_path / "x.parquet")
    df = read_parquet_safe(p, columns=["station", "nope"])
    assert list(df.columns) == ["station"]
    assert read_parquet_safe(str(tmp_path / "missing.parquet")) is None
    assert "[warn]" in capsys.readouterr().out
