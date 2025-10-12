# config.py
import os

class Config:
    # Weaviate Cloud Configuration
    WEAVIATE_URL = os.getenv("WEAVIATE_URL", "rzbtpoqxtic4diuqkalh8g.c0.asia-southeast1.gcp.weaviate.cloud")
    WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", "KzVNWmZaSENQVFptOGtYL19QVFFPTVg5U0hOdGVFY01mb3BuNG1pOVNpaDY1S3JDY2REclhxT1FYM2J3PV92MjAw")
    WEAVIATE_CLASS_NAME = "ragemotion"
    
    # Hugging Face Configuration
    HF_API_TOKEN = os.getenv("HF_API_TOKEN", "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")
    HF_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
    HF_LLM_MODEL = "google/flan-t5-base" # Free inference API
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