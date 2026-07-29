from pathlib import Path
from typing import List, Dict
import pandas as pd
from signbridge.logger import setup_logger

logger = setup_logger(__name__)

class DatasetParser:
    """Parses dataset annotations or structure into a unified format."""
    
    def __init__(self, dataset_path: Path | str):
        self.dataset_path = Path(dataset_path)
        
    def parse_directory_structure(self) -> pd.DataFrame:
        """Parses standard PyTorch ImageFolder style structure (class_name/file)."""
        records = []
        for class_dir in [d for d in self.dataset_path.iterdir() if d.is_dir()]:
            class_name = class_dir.name
            for file_path in class_dir.iterdir():
                if file_path.is_file():
                    records.append({
                        "file_path": str(file_path),
                        "label": class_name
                    })
        return pd.DataFrame(records)
