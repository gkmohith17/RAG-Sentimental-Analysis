# config.py
import os

class Config:
    # Weaviate Cloud Configuration
    WEAVIATE_URL = os.getenv("WEAVIATE_URL", "WEIAVATE_URL")
    WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", "API_KEY_OF_WEAIVATE")
    WEAVIATE_CLASS_NAME = "CLUSTER_NAME_OF_WEAIVATE"
    
    # Hugging Face Embedding Configuration
    HF_API_TOKEN = os.getenv("HF_API_TOKEN", "HUGGING_FACE_API_KEY")
    HF_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
    HF_API_URL = "https://router.huggingface.co/hf-inference/models/"
    
    # Gemini API Configuration
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "GEMINI_API_KEY")  
    GEMINI_MODEL = "gemini-2.0-flash-exp"  
    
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