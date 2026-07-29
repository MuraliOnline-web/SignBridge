from pathlib import Path

def setup_project():
    print("=== Project Setup ===")
    dirs_to_create = [
        "data/raw", "data/interim", "data/processed", "data/manifests", "data/cache",
        "logs", "outputs/reports", "outputs/figures", "outputs/predictions",
        "saved_models/static", "saved_models/dynamic", "saved_models/checkpoints"
    ]
    
    for d in dirs_to_create:
        p = Path(d)
        if not p.exists():
            p.mkdir(parents=True)
            print(f"Created directory: {d}")
        else:
            print(f"Directory already exists: {d}")
            
    print("\nProject setup complete. Ready for development.")

if __name__ == "__main__":
    setup_project()
