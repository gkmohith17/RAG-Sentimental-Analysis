# vector_store.py
import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.init import Auth
import pandas as pd
from tqdm import tqdm
from typing import List, Dict
import requests
import time

class WeaviateVectorStore:
    """Manage Weaviate vector database for emotion classification"""
    
    def __init__(self, config):
        self.config = config
        self.client = None
        
    def get_hf_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings from Hugging Face API"""
        api_url = f"{self.config.HF_API_URL}{self.config.HF_EMBEDDING_MODEL}"
        headers = {"Authorization": f"Bearer {self.config.HF_API_TOKEN}"}
        
        max_retries = 3
        retry_delay = 20

        texts = [str(t) for t in texts]
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    api_url,
                    headers=headers,
                    json={
                        "model": self.config.HF_EMBEDDING_MODEL,
                        "inputs": texts
                    }
                )
                
                if response.status_code == 503:
                    print(f"Model loading... waiting {retry_delay}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(retry_delay)
                    continue
                    
                response.raise_for_status()
                return response.json()
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Error: {e}. Retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                else:
                    raise
        
        raise Exception("Failed to get embeddings after all retries")
        
    def connect(self):
        """Connect to Weaviate Cloud"""
        print(f"Connecting to Weaviate Cloud at {self.config.WEAVIATE_URL}...")
        
        self.client = weaviate.connect_to_weaviate_cloud(
            cluster_url=self.config.WEAVIATE_URL,
            auth_credentials=Auth.api_key(self.config.WEAVIATE_API_KEY)
        )
        
        print("✓ Connected to Weaviate Cloud")
        
    def create_schema(self):
        """Create Weaviate schema for emotion tweets"""
        
        if self.client.collections.exists(self.config.WEAVIATE_CLASS_NAME):
            self.client.collections.delete(self.config.WEAVIATE_CLASS_NAME)
            print(f"Deleted existing collection: {self.config.WEAVIATE_CLASS_NAME}")
        
        self.client.collections.create(
            name=self.config.WEAVIATE_CLASS_NAME,
            properties=[
                Property(name="text", data_type=DataType.TEXT),
                Property(name="clean_text", data_type=DataType.TEXT),
                Property(name="label", data_type=DataType.INT),
                Property(name="emotion_name", data_type=DataType.TEXT),
            ],
            vectorizer_config=Configure.Vectorizer.none()
        )
        
        print(f"✓ Created schema: {self.config.WEAVIATE_CLASS_NAME}")
        
    def ingest_data(self, df: pd.DataFrame, batch_size: int = 10):
        """Ingest training data into Weaviate"""
        print(f"Ingesting {len(df)} documents into Weaviate Cloud...")
        
        collection = self.client.collections.get(self.config.WEAVIATE_CLASS_NAME)
        
        for i in tqdm(range(0, len(df), batch_size), desc="Ingesting batches"):
            batch_df = df.iloc[i:i+batch_size]
            
            texts = batch_df['clean_text'].tolist()
            
            vectors = self.get_hf_embeddings(texts)
            
            with collection.batch.dynamic() as batch:
                for idx, row in enumerate(batch_df.itertuples()):
                    batch.add_object(
                        properties={
                            "text": row.text,
                            "clean_text": row.clean_text,
                            "label": int(row.label),
                            "emotion_name": self.config.EMOTION_LABELS.get(
                                int(row.label), "unknown"
                            )
                        },
                        vector=vectors[idx]
                    )
            
            time.sleep(1)  # Rate limiting
        
        print(f"✓ Ingested {len(df)} documents")
        
    def search(self, query_text: str, limit: int = None) -> List[Dict]:
        """Search for similar examples"""
        if limit is None:
            limit = self.config.TOP_K_RETRIEVAL
            
        query_vector = self.get_hf_embeddings([query_text])[0]
        
        collection = self.client.collections.get(self.config.WEAVIATE_CLASS_NAME)
        
        response = collection.query.near_vector(
            near_vector=query_vector,
            limit=limit,
            return_metadata=['distance']
        )
        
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
            print("✓ Closed Weaviate connection")