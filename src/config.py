# config.py
import os

class Config:
    # Weaviate Cloud Configuration
    WEAVIATE_URL = os.getenv("WEAVIATE_URL", "9rtqe9i2r36hiobixfvya.c0.asia-southeast1.gcp.weaviate.cloud")
    WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", "U2o4OVdyU1N3cVlINGxxQV9HSkdFclpJbGxreHJHUGRKYjhqWWZ2YUt0T1UyUk5uUnI2M3FQT1I4VzkwPV92MjAw")
    WEAVIATE_CLASS_NAME = "ragemotion"
    
    # Hugging Face Embedding Configuration
    HF_API_TOKEN = os.getenv("HF_API_TOKEN", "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")
    HF_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
    HF_API_URL = "https://router.huggingface.co/hf-inference/models/"
    
    # Gemini API Configuration
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyAe18iiVdnNjHOuIptREjna6ev_ycrCk8M")  # Replace with your key
    GEMINI_MODEL = "gemini-2.0-flash-exp"  # Stable, free, works with all API versions
    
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