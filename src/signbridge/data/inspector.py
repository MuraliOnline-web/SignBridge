from pathlib import Path
from typing import Dict, Any
from signbridge.logger import setup_logger

logger = setup_logger(__name__)

class DatasetInspector:
    """Inspects datasets to gather basic metadata."""
    
    def __init__(self, dataset_path: Path | str):
        self.dataset_path = Path(dataset_path)
        
    def inspect(self) -> Dict[str, Any]:
        """Gathers metadata such as file counts and sizes."""
        if not self.dataset_path.exists():
            return {}
            
        file_count = sum(1 for _ in self.dataset_path.rglob('*') if _.is_file())
        total_size = sum(f.stat().st_size for f in self.dataset_path.rglob('*') if f.is_file())
        
        return {
            "path": str(self.dataset_path),
            "file_count": file_count,
            "total_size_mb": round(total_size / (1024 * 1024), 2)
        }
