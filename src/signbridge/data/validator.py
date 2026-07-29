from pathlib import Path
from typing import List, Dict
from signbridge.logger import setup_logger
from signbridge.exceptions import DatasetNotFoundError
from signbridge.constants import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

logger = setup_logger(__name__)

class DatasetValidator:
    """Validates the structure and integrity of datasets."""
    
    def __init__(self, dataset_path: Path | str):
        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.exists():
            raise DatasetNotFoundError(self.dataset_path)
            
    def validate_structure(self, expected_dirs: List[str]) -> bool:
        """Checks if expected subdirectories exist."""
        is_valid = True
        for dir_name in expected_dirs:
            dir_path = self.dataset_path / dir_name
            if not dir_path.exists():
                logger.warning(f"Missing expected directory: {dir_path}")
                is_valid = False
        return is_valid
        
    def check_corrupt_files(self, file_type: str = "image") -> List[Path]:
        """Checks for empty or inaccessible files."""
        extensions = IMAGE_EXTENSIONS if file_type == "image" else VIDEO_EXTENSIONS
        corrupt_files = []
        
        for ext in extensions:
            for file_path in self.dataset_path.rglob(f"*{ext}"):
                if file_path.stat().st_size == 0:
                    corrupt_files.append(file_path)
                    
        return corrupt_files
