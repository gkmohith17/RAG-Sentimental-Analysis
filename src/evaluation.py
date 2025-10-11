# evaluation.py
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    classification_report, confusion_matrix
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict

class RAGEvaluator:
    """Comprehensive evaluation for RAG emotion classifier"""
    
    def __init__(self, config):
        self.config = config
        
    def compute_metrics(self, y_true: List[int], y_pred: List[int]) -> Dict:
        """Compute classification metrics"""
        
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
    
    def plot_confusion_matrix(self, y_true: List[int], y_pred: List[int], save_path: str = None):
        """Plot confusion matrix"""
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        labels = [self.config.EMOTION_LABELS.get(i, str(i)) for i in range(len(cm))]
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix - RAG Emotion Classifier')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved confusion matrix to {save_path}")
        
        plt.close()
    
    def generate_report(self, y_true: List[int], y_pred: List[int]) -> Dict:
        """Generate evaluation report"""
        
        print("\n" + "="*60)
        print("RAG EMOTION CLASSIFIER - EVALUATION REPORT")
        print("="*60)
        
        metrics = self.compute_metrics(y_true, y_pred)
        
        print("\n📊 CLASSIFICATION METRICS:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        
        print("\n" + "="*60)
        
        return metrics