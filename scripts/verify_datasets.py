from pathlib import Path
from signbridge.utils.config_utils import load_yaml_config

def verify_datasets():
    print("=== Dataset Verification ===")
    try:
        config = load_yaml_config("configs/dataset.yaml")
    except Exception as e:
        print(f"[FAIL] Could not load dataset.yaml: {e}")
        return
        
    for ds_name, ds_info in config.items():
        if ds_name == "preprocessing":
            continue
            
        path = Path(ds_info["path"])
        exists = path.exists()
        color = "\033[92m" if exists else "\033[91m"
        status = "PASS" if exists else "FAIL"
        reset = "\033[0m"
        print(f"[{color}{status}{reset}] Dataset '{ds_name}': {path}")
        if exists:
            classes = [d for d in path.iterdir() if d.is_dir()]
            print(f"       -> Found {len(classes)} class directories.")
            if len(classes) == 0:
                print(f"       -> [WARNING] Directory is empty.")

if __name__ == "__main__":
    verify_datasets()
