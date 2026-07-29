import json
from pathlib import Path
from typing import Dict, Any
import pandas as pd
from signbridge.logger import setup_logger
from signbridge.constants import MANIFESTS_DIR

logger = setup_logger(__name__)

class ManifestGenerator:
    """Generates standard manifest files for datasets."""
    
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.manifest_path = MANIFESTS_DIR / f"{dataset_name}_manifest.json"
        
    def generate(self, data: pd.DataFrame, metadata: Dict[str, Any]):
        """Generates and saves the manifest."""
        manifest = {
            "dataset_name": self.dataset_name,
            "metadata": metadata,
            "records": data.to_dict(orient="records")
        }
        
        MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=4)
        logger.info(f"Manifest generated: {self.manifest_path}")
