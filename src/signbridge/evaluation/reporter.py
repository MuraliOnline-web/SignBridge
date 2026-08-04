import csv
import json
from pathlib import Path
import pandas as pd
from typing import Dict, Any

class TrainingReporter:
    """Generates automated generic training summaries appended to CSV and rendered as Markdown."""
    
    def __init__(self, output_dir: str = "outputs/reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "training_summary.csv"
        self.md_path = self.output_dir / "training_summary.md"
        
        self.columns = [
            "Model", "Dataset", "Task", "Number of Classes", 
            "Epochs Configured", "Epochs Completed", "Best Epoch", 
            "Best Validation Accuracy", "Best Validation Loss", "Test Accuracy", 
            "Precision", "Recall", "F1 Score", "Training Loss", "Test Loss", 
            "Total Parameters", "Trainable Parameters", "Model Size (MB)", 
            "Optimizer", "Scheduler", "Learning Rate", "Batch Size", 
            "Image Size", "Training Device", "Training Time", 
            "Average Epoch Time", "Checkpoint Path", "TensorBoard Log Path", 
            "Training Report Path", "Training Date", "Git Commit SHA", "Training Status",
            "Experiment ID", "Experiment Directory"
        ]
        
    def append_record(self, record: Dict[str, Any]):
        file_exists = self.csv_path.exists()
        
        # Ensure all columns are present in record, use "N/A" if missing
        row = {col: record.get(col, "N/A") for col in self.columns}
        
        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
            
        self._update_markdown()
        
    def _update_markdown(self):
        if not self.csv_path.exists():
            return
            
        df = pd.read_csv(self.csv_path)
        md_content = "# Automated Training Summary\n\n"
        md_content += df.to_markdown(index=False)
        
        with open(self.md_path, mode="w", encoding="utf-8") as f:
            f.write(md_content)
