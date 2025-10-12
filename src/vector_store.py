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
        
    def get_hf_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Get embeddings from Hugging Face Inference API using sentence transformers"""
        api_url = f"{self.config.HF_API_URL}{self.config.HF_EMBEDDING_MODEL}"
        headers = {
            "Authorization": f"Bearer {self.config.HF_API_TOKEN}",
            "Content-Type": "application/json"
        }

        embeddings = []
        
        for text in texts:
            try:
                # Send single text to get its embedding
                payload = {
                    "inputs": text,
                    "options": {"wait_for_model": True}
                }
                
                response = requests.post(api_url, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()

                # Parse the embedding from response
                if isinstance(data, list):
                    if isinstance(data[0], (int, float)):
                        # Direct embedding vector
                        embeddings.append(data)
                    elif isinstance(data[0], list):
                        # Nested - take mean/first token embedding
                        # For sentence-transformers, usually need to mean pool
                        if isinstance(data[0][0], (int, float)):
                            # It's token embeddings, take first one (CLS token)
                            embeddings.append(data[0])
                        else:
                            raise ValueError(f"Unexpected nested structure: {type(data[0][0])}")
                else:
                    raise ValueError(f"Unexpected response type: {type(data)}")
                    
            except requests.exceptions.HTTPError as e:
                print(f"HTTP Error for text: {text[:50]}...")
                print(f"Response: {response.text if 'response' in locals() else 'No response'}")
                raise
            except Exception as e:
                print(f"Error processing text: {text[:50]}...")
                if 'data' in locals():
                    print(f"Response data: {str(data)[:200]}")
                raise
        
        return embeddings

        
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