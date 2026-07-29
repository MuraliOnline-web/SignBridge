import pytest
import pandas as pd
from pathlib import Path
from signbridge.data.validator import DatasetValidator
from signbridge.data.inspector import DatasetInspector
from signbridge.data.parser import DatasetParser
from signbridge.exceptions.custom_exceptions import DatasetNotFoundError

def test_dataset_validator_not_found():
    with pytest.raises(DatasetNotFoundError):
        DatasetValidator("invalid/path/to/dataset")

def test_dataset_inspector_empty_path(tmp_path):
    inspector = DatasetInspector(tmp_path)
    result = inspector.inspect()
    assert result["file_count"] == 0
    assert result["total_size_mb"] == 0.0

def test_dataset_parser(tmp_path):
    class_a = tmp_path / "A"
    class_a.mkdir()
    (class_a / "1.jpg").touch()
    
    parser = DatasetParser(tmp_path)
    df = parser.parse_directory_structure()
    
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df.iloc[0]["label"] == "A"
