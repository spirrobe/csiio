"""Header/metadata fidelity across format conversions (station, signature, table, units, processing)."""

import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csiio import CSIDataFile, convert_csi_file, read_csi_files
from csiio.write_csi_files import write_csi_tob1

HEADER = ["TOB1", "7854", "CR3000", "7854", "CR3000.Std.27", "CPU:CSAT3.CR3", "60331", "slow_scan"]
TOA5_HEADER = '"TOA5","7854","CR3000","7854","CR3000.Std.27","CPU:CSAT3.CR3","60331","slow_scan"'
PROCESS = {"Logger": "Avg", "HFP_R": "Avg: HFP Resistance"}


@pytest.fixture
def tob1_source(tmp_path):
    index = pd.date_range("2015-07-17 12:00:00", periods=10, freq="1s")
    df = pd.DataFrame(
        {
            "Logger (degC)": np.arange(10) * 0.5,
            "HFP_R (mV / (W / m2))": np.arange(10) * 0.25 + 60,
            "Counter": np.arange(10),
        },
        index=index,
    )
    meta = [
        HEADER,
        ["TIMESTAMP", "RECORD", "Logger", "HFP_R", "Counter"],
        ["TS", "RN", "degC", "mV / (W / m2)", ""],
        ["", "", PROCESS["Logger"], PROCESS["HFP_R"], "Smp"],
        ["", "ULONG", "IEEE4", "IEEE4", "INT4"],  # inference would pick UINT2 for Counter
    ]
    path = tmp_path / "source.dat"
    write_csi_tob1(str(path), df, meta=meta)
    return path, df[["Logger (degC)", "HFP_R (mV / (W / m2))"]]


def _lines(path):
    return Path(path).read_text(encoding="utf-8").splitlines()


def _values(path):
    data, _ = read_csi_files(str(path), asdataframe=True, quiet=True)
    return data[["Logger (degC)", "HFP_R (mV / (W / m2))"]]


def test_toa5_header_units_and_processing(tob1_source, tmp_path):
    src, _ = tob1_source
    toa5 = convert_csi_file(str(src), str(tmp_path / "a.dat"), "TOA5")
    lines = _lines(toa5)
    assert lines[0] == TOA5_HEADER
    assert lines[1] == '"TIMESTAMP","RECORD","Logger","HFP_R","Counter"'
    assert lines[2] == '"TS","RN","degC","mV / (W / m2)",""'
    assert lines[3] == '"","","Avg","Avg: HFP Resistance","Smp"'


def test_tob1_toa5_tob1_roundtrip_keeps_header(tob1_source, tmp_path):
    src, df = tob1_source
    toa5 = convert_csi_file(str(src), str(tmp_path / "a.dat"), "TOA5")
    back = convert_csi_file(str(toa5), str(tmp_path / "b.dat"), "TOB1")
    head = (
        Path(back)
        .read_bytes()
        .split(b"\r\n" if b"\r\n" in Path(back).read_bytes()[:200] else b"\n")
    )
    assert head[0].decode() == ",".join(f'"{x}"' for x in HEADER)
    assert head[3].decode() == '"","","","Avg","Avg: HFP Resistance","Smp"'
    np.testing.assert_allclose(_values(back).to_numpy(), df.to_numpy())


def test_csidatafile_write_from_ascii_meta_to_tob1(tob1_source, tmp_path):
    src, df = tob1_source
    toa5 = convert_csi_file(str(src), str(tmp_path / "a.dat"), "TOA5")
    via_convert = convert_csi_file(str(toa5), str(tmp_path / "c.dat"), "TOB1")

    obj = CSIDataFile(str(toa5))
    obj.read()
    obj.paths = []
    via_object = obj.write(str(tmp_path / "d.dat"), "TOB1")

    assert obj.meta[0][0] == "TOB1"  # meta names the format that was written
    assert Path(via_object).read_bytes() == Path(via_convert).read_bytes()
    np.testing.assert_allclose(_values(via_object).to_numpy(), df.to_numpy())


def test_csidatafile_later_writes_use_source_format(tob1_source, tmp_path):
    src, _ = tob1_source
    via_convert = convert_csi_file(str(src), str(tmp_path / "c.dat"), "TOB1")

    obj = CSIDataFile(str(src))
    obj.read()
    obj.paths = []
    obj.write(str(tmp_path / "first.csv"), "CSV")
    assert obj.meta[0][0] == "CSV"
    via_object = obj.write(str(tmp_path / "d.dat"), "TOB1")

    # TOB1 field types still come from the TOB1 source, not from the intermediate CSV write
    assert Path(via_object).read_bytes() == Path(via_convert).read_bytes()


def test_csixml_processing_aligned_by_name(tob1_source, tmp_path):
    src, _ = tob1_source
    xml = convert_csi_file(str(src), str(tmp_path / "x.dat"), "CSIXML")
    fields = {
        f.get("name"): f.get("process") for f in ElementTree.parse(xml).getroot().iter("field")
    }
    assert fields["Logger"] == PROCESS["Logger"]
    assert fields["HFP_R"] == PROCESS["HFP_R"]


def test_toaci1_layout_and_roundtrip(tob1_source, tmp_path):
    src, df = tob1_source
    aci = convert_csi_file(str(src), str(tmp_path / "e.dat"), "TOACI1")
    lines = _lines(aci)
    assert lines[0] == '"TOACI1","7854","slow_scan"'
    assert lines[1] == '"TIMESTAMP","RECORD","Logger","HFP_R","Counter"'
    assert lines[2].startswith('"2015-07-17 12:00:00"') or lines[2].startswith(
        "2015-07-17 12:00:00"
    )

    data, _ = read_csi_files(str(aci), asdataframe=True, quiet=True)
    assert len(data) == len(df)
    np.testing.assert_allclose(data[["Logger", "HFP_R"]].to_numpy(dtype=float), df.to_numpy())

    toa5 = convert_csi_file(str(aci), str(tmp_path / "f.dat"), "TOA5")
    assert (
        _lines(toa5)[0]
        == '"TOA5","7854","converted","converted","converted","converted","converted","slow_scan"'
    )


@pytest.mark.parametrize("names", ['"TMSTAMP","RECNBR"', '"TIMESTAMP","RECORD"'])
def test_toaci1_record_numbers_survive_conversion(tmp_path, names):
    source = tmp_path / "logger.dat"
    source.write_text(
        '"TOACI1","gold","one_min"\n'
        f'{names},"temp_degf_AVG"\n'
        '"2001-12-30 19:16:00",18002,69.05\n'
        '"2001-12-30 19:17:00",18003,69.06\n',
        encoding="utf-8",
    )
    obj = CSIDataFile(str(source))
    obj.read(meta_only=True)
    assert obj.meta[1][:2] == ["TIMESTAMP", "RECORD"]
    assert obj.meta[1] == ["TIMESTAMP", "RECORD", "temp_degf_AVG"]
    assert obj.meta[2][:2] == ["TS", "RN"]
    data = obj.read()
    assert isinstance(data.index, pd.DatetimeIndex)
    assert data["RECORD (RN)"].tolist() == [18002, 18003]
    assert str(data["RECORD (RN)"].dtype) == "Int64"

    output = convert_csi_file(str(source), str(tmp_path / "converted.dat"), "TOB1")
    converted, _ = read_csi_files(output)
    assert converted["RECORD (RN)"].tolist() == [18002, 18003]
    assert list(converted.columns) == ["RECORD (RN)", "temp_degf_AVG"]
    assert converted.index.equals(data.index)
    np.testing.assert_allclose(converted["temp_degf_AVG"], [69.05, 69.06], rtol=1e-6)
