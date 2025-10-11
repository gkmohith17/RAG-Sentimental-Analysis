import React, { useState } from 'react';
import { ChevronDown, ChevronRight, CheckCircle, AlertCircle, Code, Database, Cpu, BarChart } from 'lucide-react';

const RAGEmotionGuide = () => {
  const [expandedSections, setExpandedSections] = useState({});

  const toggleSection = (id) => {
    setExpandedSections(prev => ({...prev, [id]: !prev[id]}));
  };

  const sections = [
    {
      id: 'setup',
      title: '1. Environment Setup & Installation',
      icon: <Code className="w-5 h-5" />,
      content: `# Create virtual environment
python -m venv rag_emotion_env
source rag_emotion_env/bin/activate  # On Windows: rag_emotion_env\\Scripts\\activate

# Install required packages
pip install weaviate-client sentence-transformers openai pandas scikit-learn numpy tqdm matplotlib seaborn`,
      description: 'Set up your Python environment with all necessary dependencies'
    },
    {
      id: 'structure',
      title: '2. Project Structure',
      icon: <Database className="w-5 h-5" />,
      content: `rag_emotion_classifier/
│
├── data/
│   ├── emotion_dataset.csv       # Your labeled emotion data
│   └── test_data.csv             # Test set (optional)
│
├── src/
│   ├── data_processor.py         # Data loading and preprocessing
│   ├── vector_store.py           # Weaviate integration
│   ├── rag_pipeline.py           # Main RAG pipeline
│   ├── evaluation.py             # Metrics and assessment
│   └── config.py                 # Configuration settings
│
├── models/                       # Local embedding models cache
├── results/                      # Evaluation results
├── main.py                       # Main execution script
└── requirements.txt`,
      description: 'Organized project structure for maintainability'
    },
    {
      id: 'config',
      title: '3. Configuration (config.py)',
      icon: <AlertCircle className="w-5 h-5" />,
      content: `# config.py
import os

class Config:
    # Weaviate Configuration
    WEAVIATE_URL = "http://localhost:8080"  # Local Weaviate instance
    WEAVIATE_CLASS_NAME = "EmotionTweets"
    
    # Embedding Model
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Fast and efficient
    # Alternative: "BAAI/bge-small-en-v1.5" for better quality
    
    # RAG Parameters
    TOP_K_RETRIEVAL = 5  # Number of examples to retrieve
    
    # LLM Configuration (Choose one)
    LLM_PROVIDER = "openai"  # Options: "openai", "local", "gemini"
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = "gpt-4o-mini"  # Cost-effective option
    
    # Emotion Labels
    EMOTION_LABELS = {
        0: "sadness",
        1: "joy", 
        2: "love",
        3: "anger",
        4: "fear",
        5: "surprise"
    }
    
    # Data paths
    DATA_PATH = "data/emotion_dataset.csv"
    TEST_PATH = "data/test_data.csv"
    RESULTS_PATH = "results/"`,
      description: 'Central configuration for all system parameters'
    }
  ];

  const codeFiles = [
    {
      id: 'data_processor',
      title: '4. Data Processor (data_processor.py)',
      code: `# data_processor.py
import pandas as pd
import re
from typing import Tuple, List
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
        # Remove URLs
        text = re.sub(r'http\\S+|www\\S+|https\\S+', '', text)
        # Remove mentions and hashtags symbols (keep text)
        text = re.sub(r'[@#]', '', text)
        # Remove extra whitespace
        text = re.sub(r'\\s+', ' ', text).strip()
        
        return text
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load and preprocess emotion dataset"""
        print(f"Loading data from {filepath}...")
        
        # Adjust column names based on your CSV structure
        # Expected columns: 'text' and 'label' or 'emotion'
        df = pd.read_csv(filepath)
        
        # Standardize column names
        if 'tweet' in df.columns:
            df.rename(columns={'tweet': 'text'}, inplace=True)
        if 'emotion' in df.columns and 'label' not in df.columns:
            df.rename(columns={'emotion': 'label'}, inplace=True)
            
        # Clean text
        df['clean_text'] = df['text'].apply(self.clean_text)
        
        # Remove empty texts
        df = df[df['clean_text'].str.len() > 0]
        
        print(f"Loaded {len(df)} samples")
        print(f"Label distribution:\\n{df['label'].value_counts()}")
        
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
        
        return train_df, test_df`
    },
    {
      id: 'vector_store',
      title: '5. Vector Store Manager (vector_store.py)',
      code: `# vector_store.py
import weaviate
from weaviate.classes.config import Configure, Property, DataType
from sentence_transformers import SentenceTransformer
import pandas as pd
from tqdm import tqdm
from typing import List, Dict

class WeaviateVectorStore:
    """Manage Weaviate vector database for emotion classification"""
    
    def __init__(self, config):
        self.config = config
        self.client = None
        self.embedding_model = None
        
    def connect(self):
        """Connect to Weaviate instance"""
        print(f"Connecting to Weaviate at {self.config.WEAVIATE_URL}...")
        
        self.client = weaviate.connect_to_local(
            host=self.config.WEAVIATE_URL.split("//")[-1].split(":")[0],
            port=int(self.config.WEAVIATE_URL.split(":")[-1])
        )
        
        print("✓ Connected to Weaviate")
        
    def load_embedding_model(self):
        """Load sentence transformer model"""
        print(f"Loading embedding model: {self.config.EMBEDDING_MODEL}...")
        self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)
        print("✓ Embedding model loaded")
        
    def create_schema(self):
        """Create Weaviate schema for emotion tweets"""
        
        # Delete existing collection if exists
        if self.client.collections.exists(self.config.WEAVIATE_CLASS_NAME):
            self.client.collections.delete(self.config.WEAVIATE_CLASS_NAME)
            print(f"Deleted existing collection: {self.config.WEAVIATE_CLASS_NAME}")
        
        # Create new collection
        self.client.collections.create(
            name=self.config.WEAVIATE_CLASS_NAME,
            properties=[
                Property(name="text", data_type=DataType.TEXT),
                Property(name="clean_text", data_type=DataType.TEXT),
                Property(name="label", data_type=DataType.INT),
                Property(name="emotion_name", data_type=DataType.TEXT),
            ],
            vectorizer_config=Configure.Vectorizer.none()  # We provide vectors manually
        )
        
        print(f"✓ Created schema: {self.config.WEAVIATE_CLASS_NAME}")
        
    def ingest_data(self, df: pd.DataFrame, batch_size: int = 100):
        """Ingest training data into Weaviate"""
        print(f"Ingesting {len(df)} documents into Weaviate...")
        
        collection = self.client.collections.get(self.config.WEAVIATE_CLASS_NAME)
        
        # Process in batches
        for i in tqdm(range(0, len(df), batch_size), desc="Ingesting batches"):
            batch_df = df.iloc[i:i+batch_size]
            
            # Generate embeddings for batch
            texts = batch_df['clean_text'].tolist()
            vectors = self.embedding_model.encode(texts, show_progress_bar=False)
            
            # Prepare batch data
            with collection.batch.dynamic() as batch:
                for idx, row in batch_df.iterrows():
                    vector_idx = idx - i
                    
                    batch.add_object(
                        properties={
                            "text": row['text'],
                            "clean_text": row['clean_text'],
                            "label": int(row['label']),
                            "emotion_name": self.config.EMOTION_LABELS.get(
                                int(row['label']), "unknown"
                            )
                        },
                        vector=vectors[vector_idx].tolist()
                    )
        
        print(f"✓ Ingested {len(df)} documents")
        
    def search(self, query_text: str, limit: int = None) -> List[Dict]:
        """Search for similar examples"""
        if limit is None:
            limit = self.config.TOP_K_RETRIEVAL
            
        # Generate query vector
        query_vector = self.embedding_model.encode(query_text)
        
        # Search Weaviate
        collection = self.client.collections.get(self.config.WEAVIATE_CLASS_NAME)
        
        response = collection.query.near_vector(
            near_vector=query_vector.tolist(),
            limit=limit,
            return_metadata=['distance']
        )
        
        # Format results
        results = []
        for obj in response.objects:
            results.append({
                'text': obj.properties['clean_text'],
                'label': obj.properties['label'],
                'emotion_name': obj.properties['emotion_name'],
                'distance': obj.metadata.distance
            })
            
        return results
    
    def close(self):
        """Close Weaviate connection"""
        if self.client:
            self.client.close()
            print("✓ Closed Weaviate connection")`
    },
    {
      id: 'rag_pipeline',
      title: '6. RAG Pipeline (rag_pipeline.py)',
      code: `# rag_pipeline.py
from typing import List, Dict
import openai
from config import Config

class RAGEmotionClassifier:
    """Main RAG pipeline for emotion classification"""
    
    def __init__(self, vector_store, config: Config):
        self.vector_store = vector_store
        self.config = config
        
        if config.LLM_PROVIDER == "openai":
            openai.api_key = config.OPENAI_API_KEY
    
    def create_prompt(self, query_text: str, retrieved_examples: List[Dict]) -> str:
        """Create few-shot prompt with retrieved examples"""
        
        emotion_labels_str = ", ".join([f"{k}: {v}" for k, v in self.config.EMOTION_LABELS.items()])
        
        prompt = f"""You are an expert emotion classifier. Your task is to classify text into one of these emotion categories:
{emotion_labels_str}

Based on the similar examples below, classify the input text. Output ONLY the numeric label (0-5).

SIMILAR EXAMPLES FROM DATABASE:
"""
        
        for i, example in enumerate(retrieved_examples, 1):
            prompt += f"\\nExample {i}:\\n"
            prompt += f"Text: \\"{example['text']}\\"\\n"
            prompt += f"Emotion: {example['label']} ({example['emotion_name']})\\n"
        
        prompt += f"""
INPUT TEXT TO CLASSIFY:
"{query_text}"

CLASSIFICATION (output only the number):"""
        
        return prompt
    
    def call_llm(self, prompt: str) -> str:
        """Call LLM with the prompt"""
        
        if self.config.LLM_PROVIDER == "openai":
            response = openai.chat.completions.create(
                model=self.config.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are an emotion classification expert. Respond only with a single number."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=10
            )
            return response.choices[0].message.content.strip()
        
        else:
            raise ValueError(f"Unsupported LLM provider: {self.config.LLM_PROVIDER}")
    
    def parse_llm_output(self, llm_response: str) -> int:
        """Parse LLM output to extract label"""
        import re
        
        # Extract first number from response
        match = re.search(r'\\d+', llm_response)
        if match:
            label = int(match.group())
            # Validate label is in range
            if label in self.config.EMOTION_LABELS:
                return label
        
        # Default fallback
        print(f"Warning: Could not parse LLM output: {llm_response}")
        return 0
    
    def classify(self, text: str, return_details: bool = False):
        """Classify a single text using RAG pipeline"""
        
        # Step 1: Retrieve similar examples
        retrieved_examples = self.vector_store.search(text)
        
        # Step 2: Create prompt
        prompt = self.create_prompt(text, retrieved_examples)
        
        # Step 3: Call LLM
        llm_response = self.call_llm(prompt)
        
        # Step 4: Parse output
        predicted_label = self.parse_llm_output(llm_response)
        
        if return_details:
            return {
                'predicted_label': predicted_label,
                'predicted_emotion': self.config.EMOTION_LABELS[predicted_label],
                'retrieved_examples': retrieved_examples,
                'prompt': prompt,
                'llm_response': llm_response
            }
        
        return predicted_label
    
    def batch_classify(self, texts: List[str]) -> List[int]:
        """Classify multiple texts"""
        from tqdm import tqdm
        
        predictions = []
        for text in tqdm(texts, desc="Classifying"):
            pred = self.classify(text)
            predictions.append(pred)
            
        return predictions`
    },
    {
      id: 'evaluation',
      title: '7. Evaluation Metrics (evaluation.py)',
      code: `# evaluation.py
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    classification_report, confusion_matrix
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import pandas as pd

class RAGEvaluator:
    """Comprehensive evaluation for RAG emotion classifier"""
    
    def __init__(self, config):
        self.config = config
        
    def compute_classification_metrics(self, y_true: List[int], 
                                       y_pred: List[int]) -> Dict:
        """Compute standard classification metrics"""
        
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, _ = \\
            precision_recall_fscore_support(y_true, y_pred, average=None)
        
        for label, emotion in self.config.EMOTION_LABELS.items():
            if label < len(precision_per_class):
                metrics[f'{emotion}_precision'] = precision_per_class[label]
                metrics[f'{emotion}_recall'] = recall_per_class[label]
                metrics[f'{emotion}_f1'] = f1_per_class[label]
        
        return metrics
    
    def compute_retrieval_metrics(self, retrieval_results: List[Dict],
                                   y_true: List[int]) -> Dict:
        """Compute retrieval quality metrics"""
        
        hit_rate_scores = []
        mrr_scores = []
        
        for i, result in enumerate(retrieval_results):
            true_label = y_true[i]
            retrieved_labels = [ex['label'] for ex in result['retrieved_examples']]
            
            # Hit Rate: Is true label in retrieved examples?
            hit = 1 if true_label in retrieved_labels else 0
            hit_rate_scores.append(hit)
            
            # MRR: Position of first correct label
            try:
                position = retrieved_labels.index(true_label) + 1
                mrr_scores.append(1.0 / position)
            except ValueError:
                mrr_scores.append(0.0)
        
        metrics = {
            'hit_rate': np.mean(hit_rate_scores),
            'mean_reciprocal_rank': np.mean(mrr_scores)
        }
        
        return metrics
    
    def compute_faithfulness(self, retrieval_results: List[Dict],
                            y_pred: List[int]) -> float:
        """Check if LLM predictions align with retrieved context"""
        
        faithful_count = 0
        
        for i, result in enumerate(retrieval_results):
            prediction = y_pred[i]
            retrieved_labels = [ex['label'] for ex in result['retrieved_examples']]
            
            # Most common label in retrieved examples
            if retrieved_labels:
                majority_label = max(set(retrieved_labels), 
                                   key=retrieved_labels.count)
                if prediction == majority_label:
                    faithful_count += 1
        
        faithfulness = faithful_count / len(retrieval_results)
        return faithfulness
    
    def plot_confusion_matrix(self, y_true: List[int], y_pred: List[int],
                             save_path: str = None):
        """Plot confusion matrix"""
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        labels = [self.config.EMOTION_LABELS[i] for i in range(len(cm))]
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix - RAG Emotion Classifier')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved confusion matrix to {save_path}")
        
        plt.close()
    
    def generate_report(self, y_true: List[int], y_pred: List[int],
                       retrieval_results: List[Dict] = None) -> Dict:
        """Generate comprehensive evaluation report"""
        
        print("\\n" + "="*60)
        print("RAG EMOTION CLASSIFIER - EVALUATION REPORT")
        print("="*60)
        
        # Classification metrics
        class_metrics = self.compute_classification_metrics(y_true, y_pred)
        
        print("\\n📊 CLASSIFICATION METRICS:")
        print(f"  Accuracy:  {class_metrics['accuracy']:.4f}")
        print(f"  Precision: {class_metrics['precision']:.4f}")
        print(f"  Recall:    {class_metrics['recall']:.4f}")
        print(f"  F1-Score:  {class_metrics['f1_score']:.4f}")
        
        # Per-class metrics
        print("\\n📈 PER-CLASS F1-SCORES:")
        for label, emotion in self.config.EMOTION_LABELS.items():
            f1_key = f'{emotion}_f1'
            if f1_key in class_metrics:
                print(f"  {emotion.capitalize():12s}: {class_metrics[f1_key]:.4f}")
        
        # Retrieval metrics (if available)
        if retrieval_results:
            retrieval_metrics = self.compute_retrieval_metrics(
                retrieval_results, y_true
            )
            faithfulness = self.compute_faithfulness(retrieval_results, y_pred)
            
            print("\\n🔍 RETRIEVAL METRICS:")
            print(f"  Hit Rate@{self.config.TOP_K_RETRIEVAL}: {retrieval_metrics['hit_rate']:.4f}")
            print(f"  Mean Reciprocal Rank: {retrieval_metrics['mean_reciprocal_rank']:.4f}")
            
            print("\\n🎯 GENERATION METRICS:")
            print(f"  Faithfulness: {faithfulness:.4f}")
            
            class_metrics.update(retrieval_metrics)
            class_metrics['faithfulness'] = faithfulness
        
        print("\\n" + "="*60)
        
        return class_metrics`
    },
    {
      id: 'main',
      title: '8. Main Execution Script (main.py)',
      code: `# main.py
import pandas as pd
import os
from config import Config
from data_processor import DataProcessor
from vector_store import WeaviateVectorStore
from rag_pipeline import RAGEmotionClassifier
from evaluation import RAGEvaluator

def main():
    """Main execution pipeline"""
    
    print("\\n🚀 RAG-BASED EMOTION CLASSIFICATION SYSTEM\\n")
    
    # Initialize configuration
    config = Config()
    
    # Create results directory
    os.makedirs(config.RESULTS_PATH, exist_ok=True)
    
    # Step 1: Load and process data
    print("\\n" + "="*60)
    print("STEP 1: DATA LOADING & PREPROCESSING")
    print("="*60)
    
    processor = DataProcessor(config)
    df = processor.load_data(config.DATA_PATH)
    train_df, test_df = processor.create_train_test_split(df, test_size=0.2)
    
    # Step 2: Initialize Weaviate and ingest data
    print("\\n" + "="*60)
    print("STEP 2: VECTOR DATABASE SETUP")
    print("="*60)
    
    vector_store = WeaviateVectorStore(config)
    vector_store.connect()
    vector_store.load_embedding_model()
    vector_store.create_schema()
    vector_store.ingest_data(train_df)
    
    # Step 3: Initialize RAG pipeline
    print("\\n" + "="*60)
    print("STEP 3: RAG PIPELINE INITIALIZATION")
    print("="*60)
    
    rag_classifier = RAGEmotionClassifier(vector_store, config)
    print("✓ RAG classifier ready")
    
    # Step 4: Test on sample
    print("\\n" + "="*60)
    print("STEP 4: SAMPLE PREDICTION (with details)")
    print("="*60)
    
    sample_text = test_df.iloc[0]['clean_text']
    sample_true_label = test_df.iloc[0]['label']
    
    result = rag_classifier.classify(sample_text, return_details=True)
    
    print(f"\\nInput: {sample_text}")
    print(f"True Label: {sample_true_label} ({config.EMOTION_LABELS[sample_true_label]})")
    print(f"Predicted: {result['predicted_label']} ({result['predicted_emotion']})")
    print(f"\\nRetrieved Examples:")
    for i, ex in enumerate(result['retrieved_examples'], 1):
        print(f"  {i}. [{ex['emotion_name']}] {ex['text'][:60]}...")
    
    # Step 5: Evaluate on test set
    print("\\n" + "="*60)
    print("STEP 5: FULL EVALUATION ON TEST SET")
    print("="*60)
    
    print(f"\\nClassifying {len(test_df)} test samples...")
    
    # Batch classification with details for retrieval metrics
    retrieval_results = []
    predictions = []
    
    for _, row in test_df.iterrows():
        result = rag_classifier.classify(row['clean_text'], return_details=True)
        predictions.append(result['predicted_label'])
        retrieval_results.append(result)
    
    # Evaluate
    evaluator = RAGEvaluator(config)
    metrics = evaluator.generate_report(
        test_df['label'].tolist(),
        predictions,
        retrieval_results
    )
    
    # Save confusion matrix
    evaluator.plot_confusion_matrix(
        test_df['label'].tolist(),
        predictions,
        save_path=os.path.join(config.RESULTS_PATH, 'confusion_matrix.png')
    )
    
    # Save metrics to file
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(
        os.path.join(config.RESULTS_PATH, 'evaluation_metrics.csv'),
        index=False
    )
    print(f"\\n✓ Saved metrics to {config.RESULTS_PATH}")
    
    # Step 6: Interactive testing (optional)
    print("\\n" + "="*60)
    print("STEP 6: INTERACTIVE TESTING")
    print("="*60)
    print("\\nYou can now test with custom text!")
    print("Type 'quit' to exit\\n")
    
    while True:
        user_input = input("Enter text to classify: ").strip()
        
        if user_input.lower() == 'quit':
            break
            
        if user_input:
            result = rag_classifier.classify(user_input, return_details=True)
            print(f"\\n→ Predicted Emotion: {result['predicted_emotion']} (label: {result['predicted_label']})")
            print("  Based on similar examples:")
            for i, ex in enumerate(result['retrieved_examples'][:3], 1):
                print(f"    {i}. [{ex['emotion_name']}] {ex['text'][:50]}...")
            print()
    
    # Cleanup
    vector_store.close()
    print("\\n✓ Pipeline completed successfully!")

if __name__ == "__main__":
    main()`
    },
    {
      id: 'requirements',
      title: '9. Requirements File (requirements.txt)',
      code: `# requirements.txt
weaviate-client>=4.0.0
sentence-transformers>=2.2.0
openai>=1.0.0
pandas>=2.0.0
scikit-learn>=1.3.0
numpy>=1.24.0
tqdm>=4.65.0
matplotlib>=3.7.0
seaborn>=0.12.0
torch>=2.0.0`
    }
  ];

  const setupSteps = [
    {
      title: 'Install Weaviate (Docker)',
      command: `docker run -d \\
  -p 8080:8080 \\
  --name weaviate \\
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \\
  -e PERSISTENCE_DATA_PATH='/var/lib/weaviate' \\
  semitechnologies/weaviate:latest`,
      description: 'Run Weaviate locally using Docker'
    },
    {
      title: 'Verify Weaviate',
      command: 'curl http://localhost:8080/v1/meta',
      description: 'Check if Weaviate is running'
    },
    {
      title: 'Set OpenAI API Key',
      command: 'export OPENAI_API_KEY="your-api-key-here"',
      description: 'Set your OpenAI API key as environment variable'
    },
    {
      title: 'Run the Pipeline',
      command: 'python main.py',
      description: 'Execute the complete RAG pipeline'
    }
  ];

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 p-6">
      <div className="max-w-6xl mx-auto">
        {/* Header */}
        <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-8 mb-6 border border-white/20">
          <h1 className="text-4xl font-bold text-white mb-2">
            RAG Emotion Classification System
          </h1>
          <p className="text-purple-200 text-lg">
            Complete implementation guide with Weaviate + LLM
          </p>
        </div>

        {/* Quick Start Guide */}
        <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 mb-6 border border-white/20">
          <h2 className="text-2xl font-bold text-white mb-4 flex items-center gap-2">
            <Cpu className="w-6 h-6" />
            Quick Start Steps
          </h2>
          <div className="space-y-3">
            {setupSteps.map((step, idx) => (
              <div key={idx} className="bg-black/30 rounded-lg p-4">
                <div className="flex items-start gap-3">
                  <div className="flex-shrink-0 w-8 h-8 bg-purple-500 rounded-full flex items-center justify-center text-white font-bold">
                    {idx + 1}
                  </div>
                  <div className="flex-1">
                    <h3 className="text-white font-semibold mb-1">{step.title}</h3>
                    <p className="text-purple-200 text-sm mb-2">{step.description}</p>
                    <pre className="bg-black/50 text-green-400 p-3 rounded font-mono text-sm overflow-x-auto">
                      {step.command}
                    </pre>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Main Sections */}
        <div className="space-y-4">
          {sections.map((section) => (
            <div key={section.id} className="bg-white/10 backdrop-blur-lg rounded-xl border border-white/20 overflow-hidden">
              <button
                onClick={() => toggleSection(section.id)}
                className="w-full p-6 flex items-center justify-between hover:bg-white/5 transition-colors"
              >
                <div className="flex items-center gap-3">
                  <div className="text-purple-400">{section.icon}</div>
                  <div className="text-left">
                    <h3 className="text-xl font-bold text-white">{section.title}</h3>
                    <p className="text-purple-200 text-sm">{section.description}</p>
                  </div>
                </div>
                {expandedSections[section.id] ? 
                  <ChevronDown className="w-6 h-6 text-purple-400" /> : 
                  <ChevronRight className="w-6 h-6 text-purple-400" />
                }
              </button>
              
              {expandedSections[section.id] && (
                <div className="p-6 pt-0">
                  <pre className="bg-black/50 text-green-400 p-4 rounded-lg overflow-x-auto font-mono text-sm">
                    {section.content}
                  </pre>
                </div>
              )}
            </div>
          ))}

          {/* Code Files */}
          {codeFiles.map((file) => (
            <div key={file.id} className="bg-white/10 backdrop-blur-lg rounded-xl border border-white/20 overflow-hidden">
              <button
                onClick={() => toggleSection(file.id)}
                className="w-full p-6 flex items-center justify-between hover:bg-white/5 transition-colors"
              >
                <div className="flex items-center gap-3">
                  <Code className="w-5 h-5 text-blue-400" />
                  <div className="text-left">
                    <h3 className="text-xl font-bold text-white">{file.title}</h3>
                  </div>
                </div>
                {expandedSections[file.id] ? 
                  <ChevronDown className="w-6 h-6 text-blue-400" /> : 
                  <ChevronRight className="w-6 h-6 text-blue-400" />
                }
              </button>
              
              {expandedSections[file.id] && (
                <div className="p-6 pt-0">
                  <pre className="bg-black/50 text-green-400 p-4 rounded-lg overflow-x-auto font-mono text-sm whitespace-pre">
                    {file.code}
                  </pre>
                </div>
              )}
            </div>
          ))}
        </div>

        {/* Data Format Section */}
        <div className="bg-white/10 backdrop-blur-lg rounded-xl border border-white/20 p-6 mt-6">
          <h2 className="text-2xl font-bold text-white mb-4 flex items-center gap-2">
            <Database className="w-6 h-6" />
            Expected Data Format
          </h2>
          <p className="text-purple-200 mb-4">
            Your CSV file should have the following structure:
          </p>
          <pre className="bg-black/50 text-green-400 p-4 rounded-lg font-mono text-sm overflow-x-auto">
{`text,label
"I am feeling so happy today!",1
"This is the worst day ever",0
"I love spending time with my family",2
"I am furious about what happened",3
"That scared me so much",4
"Wow I didn't expect that!",5`}
          </pre>
          <div className="mt-4 text-purple-200 text-sm">
            <p><strong>Labels:</strong></p>
            <ul className="list-disc list-inside mt-2 space-y-1">
              <li>0: Sadness</li>
              <li>1: Joy</li>
              <li>2: Love</li>
              <li>3: Anger</li>
              <li>4: Fear</li>
              <li>5: Surprise</li>
            </ul>
          </div>
        </div>

        {/* Architecture Diagram */}
        <div className="bg-white/10 backdrop-blur-lg rounded-xl border border-white/20 p-6 mt-6">
          <h2 className="text-2xl font-bold text-white mb-4 flex items-center gap-2">
            <BarChart className="w-6 h-6" />
            System Architecture Flow
          </h2>
          <div className="bg-black/30 rounded-lg p-6">
            <div className="space-y-4 text-white font-mono text-sm">
              <div className="flex items-center gap-3">
                <div className="w-8 h-8 bg-purple-500 rounded-full flex items-center justify-center font-bold">1</div>
                <div className="flex-1 bg-purple-900/50 p-3 rounded">
                  <strong>Input:</strong> User enters text → "I'm feeling terrible today"
                </div>
              </div>
              <div className="ml-4 border-l-2 border-purple-500 h-6"></div>
              
              <div className="flex items-center gap-3">
                <div className="w-8 h-8 bg-blue-500 rounded-full flex items-center justify-center font-bold">2</div>
                <div className="flex-1 bg-blue-900/50 p-3 rounded">
                  <strong>Embedding:</strong> Convert text to vector using SentenceTransformer
                </div>
              </div>
              <div className="ml-4 border-l-2 border-blue-500 h-6"></div>
              
              <div className="flex items-center gap-3">
                <div className="w-8 h-8 bg-green-500 rounded-full flex items-center justify-center font-bold">3</div>
                <div className="flex-1 bg-green-900/50 p-3 rounded">
                  <strong>Retrieval:</strong> Weaviate finds Top-5 similar examples with labels
                </div>
              </div>
              <div className="ml-4 border-l-2 border-green-500 h-6"></div>
              
              <div className="flex items-center gap-3">
                <div className="w-8 h-8 bg-yellow-500 rounded-full flex items-center justify-center font-bold">4</div>
                <div className="flex-1 bg-yellow-900/50 p-3 rounded">
                  <strong>Augmentation:</strong> Build prompt with retrieved examples
                </div>
              </div>
              <div className="ml-4 border-l-2 border-yellow-500 h-6"></div>
              
              <div className="flex items-center gap-3">
                <div className="w-8 h-8 bg-red-500 rounded-full flex items-center justify-center font-bold">5</div>
                <div className="flex-1 bg-red-900/50 p-3 rounded">
                  <strong>Generation:</strong> LLM classifies based on context → Output: 0 (sadness)
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Tips and Best Practices */}
        <div className="bg-white/10 backdrop-blur-lg rounded-xl border border-white/20 p-6 mt-6">
          <h2 className="text-2xl font-bold text-white mb-4 flex items-center gap-2">
            <CheckCircle className="w-6 h-6" />
            Tips & Best Practices
          </h2>
          <div className="space-y-3 text-purple-200">
            <div className="bg-black/30 rounded-lg p-4">
              <h3 className="font-bold text-white mb-2">💡 Start Small</h3>
              <p className="text-sm">Test with 1,000-5,000 samples first to validate the pipeline before scaling</p>
            </div>
            
            <div className="bg-black/30 rounded-lg p-4">
              <h3 className="font-bold text-white mb-2">🎯 Tune TOP_K</h3>
              <p className="text-sm">Experiment with TOP_K (3-10). More examples = better context but higher cost</p>
            </div>
            
            <div className="bg-black/30 rounded-lg p-4">
              <h3 className="font-bold text-white mb-2">💰 Cost Management</h3>
              <p className="text-sm">Use gpt-4o-mini for development. Each classification = 1 API call</p>
            </div>
            
            <div className="bg-black/30 rounded-lg p-4">
              <h3 className="font-bold text-white mb-2">🔍 Monitor Retrieval Quality</h3>
              <p className="text-sm">Check Hit Rate metric - should be &gt;0.7 for good retrieval performance</p>
            </div>
            
            <div className="bg-black/30 rounded-lg p-4">
              <h3 className="font-bold text-white mb-2">⚡ Local LLM Alternative</h3>
              <p className="text-sm">Use Ollama with Llama 3.1 for free inference (modify rag_pipeline.py)</p>
            </div>
          </div>
        </div>

        {/* Troubleshooting */}
        <div className="bg-white/10 backdrop-blur-lg rounded-xl border border-white/20 p-6 mt-6">
          <h2 className="text-2xl font-bold text-white mb-4 flex items-center gap-2">
            <AlertCircle className="w-6 h-6" />
            Common Issues & Solutions
          </h2>
          <div className="space-y-3">
            <details className="bg-black/30 rounded-lg p-4">
              <summary className="text-white font-semibold cursor-pointer">
                Weaviate connection error
              </summary>
              <p className="text-purple-200 text-sm mt-2">
                <strong>Solution:</strong> Verify Docker is running: <code className="bg-black/50 px-2 py-1 rounded">docker ps</code>
                <br/>Check port 8080 is not in use by another service
              </p>
            </details>
            
            <details className="bg-black/30 rounded-lg p-4">
              <summary className="text-white font-semibold cursor-pointer">
                Slow embedding generation
              </summary>
              <p className="text-purple-200 text-sm mt-2">
                <strong>Solution:</strong> Use GPU if available. Install: <code className="bg-black/50 px-2 py-1 rounded">pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118</code>
              </p>
            </details>
            
            <details className="bg-black/30 rounded-lg p-4">
              <summary className="text-white font-semibold cursor-pointer">
                OpenAI API rate limits
              </summary>
              <p className="text-purple-200 text-sm mt-2">
                <strong>Solution:</strong> Add delays between requests or batch smaller. Use Tier 2+ API key for higher limits
              </p>
            </details>
            
            <details className="bg-black/30 rounded-lg p-4">
              <summary className="text-white font-semibold cursor-pointer">
                Low accuracy (&lt;50%)
              </summary>
              <p className="text-purple-200 text-sm mt-2">
                <strong>Solution:</strong> Check data quality, ensure labels are correct, try better embedding model (BGE), increase TOP_K
              </p>
            </details>
          </div>
        </div>

        {/* Footer */}
        <div className="bg-gradient-to-r from-purple-900/50 to-blue-900/50 backdrop-blur-lg rounded-xl border border-white/20 p-6 mt-6 text-center">
          <p className="text-white text-lg font-semibold mb-2">
            🚀 Ready to build your RAG emotion classifier!
          </p>
          <p className="text-purple-200 text-sm">
            Follow the steps above, copy each code file, and run <code className="bg-black/50 px-2 py-1 rounded">python main.py</code>
          </p>
        </div>
      </div>
    </div>
  );
};

export default RAGEmotionGuide;