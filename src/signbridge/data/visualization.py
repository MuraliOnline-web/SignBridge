import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List
from signbridge.constants import OUTPUTS_DIR

class DatasetVisualizer:
    """Visualizes dataset properties and samples."""
    
    def __init__(self):
        self.figures_dir = OUTPUTS_DIR / "figures"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
    def plot_class_distribution(self, class_counts: Dict[str, int], title: str = "Class Distribution"):
        plt.figure(figsize=(12, 6))
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        plt.bar(classes, counts)
        plt.title(title)
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.savefig(self.figures_dir / "class_distribution.png")
        plt.close()

    def preview_random_images(self, images: List[np.ndarray], title: str = "Image Preview"):
        if not images:
            return
        n = min(len(images), 5)
        fig, axes = plt.subplots(1, n, figsize=(15, 3))
        if n == 1:
            axes = [axes]
        for i, ax in enumerate(axes):
            ax.imshow(images[i])
            ax.axis('off')
        plt.suptitle(title)
        plt.savefig(self.figures_dir / "image_preview.png")
        plt.close()

    def plot_dataset_statistics(self, stats: Dict[str, float]):
        pass
