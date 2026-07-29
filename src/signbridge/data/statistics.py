import pandas as pd
from typing import Dict
from signbridge.logger import setup_logger

logger = setup_logger(__name__)

class DatasetStatistics:
    """Computes statistics over the parsed dataset."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        
    def get_class_distribution(self) -> Dict[str, int]:
        """Returns the count of samples per class."""
        if "label" not in self.df.columns:
            logger.warning("Label column not found in dataframe.")
            return {}
        return self.df['label'].value_counts().to_dict()
