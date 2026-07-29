import yaml
from pathlib import Path
from typing import Any, Dict
from signbridge.exceptions.custom_exceptions import ConfigurationError

def load_yaml_config(file_path: Path | str) -> Dict[str, Any]:
    """
    Loads a YAML configuration file.
    
    Args:
        file_path (Path | str): Path to the YAML file.
        
    Returns:
        Dict[str, Any]: Parsed configuration data.
        
    Raises:
        ConfigurationError: If file not found or invalid YAML.
    """
    path = Path(file_path)
    if not path.exists():
        if path.name == "dataset.yaml":
            raise ConfigurationError(
                f"Config file not found: {path}\n"
                "Please copy 'configs/dataset.example.yaml' to 'configs/dataset.yaml' "
                "and update the paths to match your local dataset locations."
            )
        raise ConfigurationError(f"Config file not found: {path}")
        
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ConfigurationError(f"Error parsing YAML config {path}: {e}")
