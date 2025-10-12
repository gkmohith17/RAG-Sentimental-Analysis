# data_processor.py
import pandas as pd
import re
from typing import Tuple
from sklearn.model_selection import train_test_split

class DataProcessor:
    """Handle data loading, cleaning, and preprocessing"""
    
    def __init__(self, config):
        self.config = config
        
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'[@#]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load and preprocess emotion dataset"""
        print(f"Loading data from {filepath}...")
        
        try:
            df = pd.read_csv(filepath, encoding='utf-8-sig')
        except UnicodeDecodeError:
            print("⚠️ UTF-8 failed, trying ISO-8859-1...")
            df = pd.read_csv(filepath, encoding='ISO-8859-1')

        
        if 'tweet' in df.columns:
            df.rename(columns={'tweet': 'text'}, inplace=True)
        if 'emotion' in df.columns and 'label' not in df.columns:
            df.rename(columns={'emotion': 'label'}, inplace=True)
            
        df['clean_text'] = df['text'].apply(self.clean_text)
        df = df[df['clean_text'].str.len() > 0]
        
        print(f"Loaded {len(df)} samples")
        print(f"Label distribution:\n{df['label'].value_counts()}")
        
        return df
    
    def create_train_test_split(self, df: pd.DataFrame, 
                                test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into train and test sets"""
        train_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            stratify=df['label'],
            random_state=42
        )
        
        print(f"Train set: {len(train_df)} samples")
        print(f"Test set: {len(test_df)} samples")
        
        return train_df, test_df