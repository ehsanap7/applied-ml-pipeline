"""Load raw data files into pandas DataFrames, picking the ingestor by file extension."""

import os
import zipfile
from abc import ABC, abstractmethod

import pandas as pd


class DataIngestor(ABC):
    @abstractmethod
    def ingest(self, file_path: str) -> pd.DataFrame: ...


class ZipDataIngestor(DataIngestor):
    def __init__(self, extract_dir: str = "extracted_data") -> None:
        self.extract_dir = extract_dir

    def ingest(self, file_path: str) -> pd.DataFrame:
        """Extract a zip holding exactly one CSV and load that CSV."""
        if not file_path.endswith(".zip"):
            raise ValueError(f"The provided file is not a .zip file: {file_path}")

        with zipfile.ZipFile(file_path, "r") as zip_ref:
            zip_ref.extractall(self.extract_dir)
            csv_files = [name for name in zip_ref.namelist() if name.endswith(".csv")]

        if len(csv_files) == 0:
            raise FileNotFoundError(f"No CSV file found in {file_path}")
        if len(csv_files) > 1:
            raise ValueError(f"Multiple CSV files found in {file_path}: {csv_files}")

        return pd.read_csv(os.path.join(self.extract_dir, csv_files[0]))


class DataIngestorFactory:
    @staticmethod
    def get_data_ingestor(file_extension: str) -> DataIngestor:
        if file_extension == ".zip":
            return ZipDataIngestor()
        raise ValueError(f"No ingestor available for file extension: {file_extension}")


if __name__ == "__main__":
    file_path = "data/archive.zip"
    file_extension = os.path.splitext(file_path)[1]
    data_ingestor = DataIngestorFactory.get_data_ingestor(file_extension)
    df = data_ingestor.ingest(file_path)
    print(df.head())
