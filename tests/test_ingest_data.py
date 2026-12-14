import zipfile
from pathlib import Path

import pytest

from applied_ml_pipeline.ingest_data import DataIngestorFactory, ZipDataIngestor


def make_zip(path: Path, files: dict[str, str]) -> str:
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return str(path)


def test_ingest_loads_single_csv(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "data.zip", {"houses.csv": "price,area\n100,50\n200,80\n"})
    df = ZipDataIngestor(extract_dir=str(tmp_path / "out")).ingest(zip_path)
    assert df.shape == (2, 2)
    assert list(df.columns) == ["price", "area"]


def test_ingest_ignores_csvs_already_in_extract_dir(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.csv").write_text("x\n1\n")
    zip_path = make_zip(tmp_path / "data.zip", {"houses.csv": "price\n100\n"})
    df = ZipDataIngestor(extract_dir=str(out)).ingest(zip_path)
    assert list(df.columns) == ["price"]


def test_ingest_rejects_non_zip(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"not a \.zip"):
        ZipDataIngestor(extract_dir=str(tmp_path)).ingest("data.csv")


def test_ingest_rejects_zip_without_csv(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "data.zip", {"readme.txt": "hi"})
    with pytest.raises(FileNotFoundError):
        ZipDataIngestor(extract_dir=str(tmp_path / "out")).ingest(zip_path)


def test_ingest_rejects_zip_with_multiple_csvs(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "data.zip", {"a.csv": "x\n1\n", "b.csv": "y\n2\n"})
    with pytest.raises(ValueError, match="Multiple CSV"):
        ZipDataIngestor(extract_dir=str(tmp_path / "out")).ingest(zip_path)


def test_factory_returns_zip_ingestor() -> None:
    assert isinstance(DataIngestorFactory.get_data_ingestor(".zip"), ZipDataIngestor)


def test_factory_rejects_unknown_extension() -> None:
    with pytest.raises(ValueError, match=r"\.json"):
        DataIngestorFactory.get_data_ingestor(".json")
