import os
import cv2
import yaml
import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import warnings

# Suppress warnings from image libraries
warnings.filterwarnings("ignore")

def load_config(config_path="configs/dataset.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def is_valid_image(filepath):
    try:
        img = cv2.imread(str(filepath))
        if img is None:
            return False, None
        return True, img.shape[:2]
    except:
        return False, None

def is_valid_video(filepath):
    try:
        cap = cv2.VideoCapture(str(filepath))
        if not cap.isOpened():
            return False, 0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if frames <= 0:
            return False, 0
        return True, frames
    except:
        return False, 0

def analyze_datasets():
    config = load_config()
    
    reports_dir = Path("outputs/reports")
    figures_dir = Path("outputs/figures")
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    datasets = {k: v for k, v in config.items() if isinstance(v, dict) and "path" in v}
    
    all_stats = {}
    summary_md = ["# Dataset Analysis Summary\n"]
    
    for ds_name, ds_info in datasets.items():
        path = Path(ds_info["path"])
        ds_type = ds_info["type"]
        
        print(f"\nAnalyzing dataset: {ds_name} at {path}")
        
        if not path.exists():
            print(f"Path does not exist: {path}")
            continue
            
        classes = [d for d in path.iterdir() if d.is_dir()]
        class_names = [d.name for d in classes]
        num_classes = len(classes)
        
        samples_per_class = {}
        corrupted_files = 0
        invalid_formats = 0
        total_size_bytes = 0
        resolutions = []
        video_frames = []
        file_hashes = set()
        duplicates = 0
        
        for cls_dir in tqdm(classes, desc=f"Processing {ds_name} classes"):
            files = [f for f in cls_dir.iterdir() if f.is_file()]
            samples_per_class[cls_dir.name] = len(files)
            
            for f in files:
                total_size_bytes += f.stat().st_size
                
                # Simple validation
                if ds_type == "image":
                    valid, res = is_valid_image(f)
                    if not valid:
                        corrupted_files += 1
                        invalid_formats += 1
                    else:
                        resolutions.append(res)
                elif ds_type == "video":
                    valid, frames = is_valid_video(f)
                    if not valid:
                        corrupted_files += 1
                        invalid_formats += 1
                    else:
                        video_frames.append(frames)
        
        total_samples = sum(samples_per_class.values())
        size_mb = total_size_bytes / (1024 * 1024)
        
        # Plot class distribution
        if samples_per_class:
            plt.figure(figsize=(10, 5))
            plt.bar(samples_per_class.keys(), samples_per_class.values())
            plt.xticks(rotation=90)
            plt.title(f"Class Distribution: {ds_name}")
            plt.tight_layout()
            plt.savefig(figures_dir / f"{ds_name}_class_distribution.png")
            plt.close()
            
        # Plot resolutions or frames
        if ds_type == "image" and resolutions:
            heights, widths = zip(*resolutions)
            plt.figure(figsize=(6, 4))
            plt.scatter(widths, heights, alpha=0.5)
            plt.title(f"Image Resolutions: {ds_name}")
            plt.xlabel("Width")
            plt.ylabel("Height")
            plt.tight_layout()
            plt.savefig(figures_dir / f"{ds_name}_resolutions.png")
            plt.close()
        elif ds_type == "video" and video_frames:
            plt.figure(figsize=(6, 4))
            plt.hist(video_frames, bins=20)
            plt.title(f"Video Frame Counts: {ds_name}")
            plt.xlabel("Frames")
            plt.ylabel("Frequency")
            plt.tight_layout()
            plt.savefig(figures_dir / f"{ds_name}_frames.png")
            plt.close()
            
        stats = {
            "total_classes": num_classes,
            "total_samples": total_samples,
            "corrupted_files": corrupted_files,
            "invalid_formats": invalid_formats,
            "duplicates": duplicates,
            "size_mb": round(size_mb, 2)
        }
        all_stats[ds_name] = stats
        
        summary_md.append(f"## {ds_name}")
        summary_md.append(f"- **Type:** {ds_type}")
        summary_md.append(f"- **Total Classes:** {num_classes}")
        summary_md.append(f"- **Total Samples:** {total_samples}")
        summary_md.append(f"- **Corrupted/Invalid Files:** {corrupted_files}")
        summary_md.append(f"- **Dataset Size:** {round(size_mb, 2)} MB\n")
        
        # Save class distribution to CSV
        df = pd.DataFrame(list(samples_per_class.items()), columns=["Class", "Samples"])
        df.to_csv(reports_dir / f"{ds_name}_class_distribution.csv", index=False)
        
    # Write summary files
    with open(reports_dir / "dataset_summary.md", "w") as f:
        f.write("\n".join(summary_md))
        
    with open(reports_dir / "dataset_statistics.json", "w") as f:
        json.dump(all_stats, f, indent=4)
        
    print("\nDataset analysis complete. Reports saved to outputs/reports/ and figures to outputs/figures/.")

if __name__ == "__main__":
    analyze_datasets()
