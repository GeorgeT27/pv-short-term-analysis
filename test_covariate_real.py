"""pvcore.covariate_real：旧格式 input 的 GHI_real_future 多文件拼接。"""
import pandas as pd

from pvcore.covariate_real import load_covariate_real


def _write(path, win, val, stations=("plant_guangfu1358",)):
    pd.DataFrame({"station": list(stations), "timestamp_win": [pd.Timestamp(win)] * len(stations),
                  "GHI_real_future": [[float(val)] * 480 for _ in stations]}).to_parquet(path)
    return str(path)


def test_two_files_stitch_and_later_wins(tmp_path):
    a = _write(tmp_path / "a.parquet", "2026-11-08 10:00", 1.0)
    b = _write(tmp_path / "b.parquet", "2026-11-09 10:00", 2.0)
    s = load_covariate_real([b, a])["plant_guangfu1358"]
    assert s.loc[pd.Timestamp("2026-11-09 10:00")] == 1.0
    assert s.loc[pd.Timestamp("2026-11-09 10:15")] == 2.0
    assert s.index.min() == pd.Timestamp("2026-11-08 10:15")


def test_missing_covariate_path_warns_and_skips(tmp_path, capsys):
    a = _write(tmp_path / "a.parquet", "2026-11-08 10:00", 1.0)
    got = load_covariate_real([str(tmp_path / "nope"), a])
    assert (got["plant_guangfu1358"] == 1.0).all()
    assert "[warn]" in capsys.readouterr().out


def test_directory_reads_every_file(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    _write(d / "a.parquet", "2026-11-08 10:00", 1.0)
    _write(d / "b.parquet", "2026-11-09 10:00", 2.0)
    s = load_covariate_real([str(d)])["plant_guangfu1358"]
    assert set(s.unique()) == {1.0, 2.0}


def test_station_absent_is_just_absent(tmp_path):
    a = _write(tmp_path / "a.parquet", "2026-11-08 10:00", 1.0)
    assert "province_guangxi_solar" not in load_covariate_real([a])


def test_empty_paths_returns_empty_dict(capsys):
    assert load_covariate_real(None) == {} and load_covariate_real([]) == {}
    assert capsys.readouterr().out == ""
