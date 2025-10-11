# config.py
import os

class Config:
    # Weaviate Cloud Configuration
    WEAVIATE_URL = os.getenv("WEAVIATE_URL", "https://your-cluster.weaviate.network")
    WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", "")
    WEAVIATE_CLASS_NAME = "EmotionTweets"
    
    # Hugging Face Configuration
    HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
    HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    HF_LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"  # Free inference API
    HF_API_URL = "https://api-inference.huggingface.co/models/"
    
    # RAG Parameters
    TOP_K_RETRIEVAL = 5
    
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
    RESULTS_PATH = "results/"