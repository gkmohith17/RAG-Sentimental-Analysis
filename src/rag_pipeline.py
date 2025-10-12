# rag_pipeline.py
from typing import List, Dict
import requests
import re
import time

class RAGEmotionClassifier:
    """Main RAG pipeline for emotion classification"""
    
    def __init__(self, vector_store, config):
        self.vector_store = vector_store
        self.config = config
        self.api_url = f"{config.HF_API_URL}{config.HF_LLM_MODEL}"
        self.headers = {"Authorization": f"Bearer {config.HF_API_TOKEN}"}
    
    def create_prompt(self, query_text: str, retrieved_examples: List[Dict]) -> str:
        """Create few-shot prompt with retrieved examples - optimized for T5"""
        
        # Simplified prompt for T5 models
        prompt = "Classify the emotion (0=sadness, 1=joy, 2=love, 3=anger, 4=fear, 5=surprise).\n\n"
        
        for i, example in enumerate(retrieved_examples[:3], 1):  # Use only top 3 examples
            prompt += f"Text: {example['text']}\nEmotion: {example['label']}\n\n"
        
        prompt += f"Text: {query_text}\nEmotion:"
        
        return prompt
    
    def call_llm(self, prompt: str) -> str:
        """Call Hugging Face LLM API with improved error handling"""
        
        max_retries = 3
        retry_delay = 10
        
        for attempt in range(max_retries):
            try:
                payload = {
                    "inputs": prompt,
                    "parameters": {
                        "max_new_tokens": 10,
                        "temperature": 0.1,
                        "return_full_text": False,
                        "do_sample": False
                    },
                    "options": {"wait_for_model": True, "use_cache": False}
                }
                
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=60
                )
                
                # Handle 503 - Model loading
                if response.status_code == 503:
                    wait_time = retry_delay * (attempt + 1)
                    print(f"Model loading... waiting {wait_time}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                
                # Handle 404 - Model not found
                if response.status_code == 404:
                    print(f"Error: Model {self.config.HF_LLM_MODEL} not found or not accessible")
                    print(f"Response: {response.text}")
                    return '0'
                
                response.raise_for_status()
                result = response.json()
                
                # Parse different response formats
                if isinstance(result, list) and len(result) > 0:
                    if isinstance(result[0], dict):
                        return result[0].get('generated_text', '0').strip()
                    elif isinstance(result[0], str):
                        return result[0].strip()
                elif isinstance(result, dict):
                    return result.get('generated_text', '0').strip()
                
                return '0'
                
            except requests.exceptions.Timeout:
                print(f"Timeout on attempt {attempt + 1}/{max_retries}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                return '0'
                
            except requests.exceptions.HTTPError as e:
                print(f"HTTP Error on attempt {attempt + 1}/{max_retries}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                return '0'
                
            except Exception as e:
                print(f"Error on attempt {attempt + 1}/{max_retries}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                else:
                    return '0'
        
        return '0'
    
    def parse_llm_output(self, llm_response: str) -> int:
        """Parse LLM output to extract label"""
        
        # Try to find a number 0-5
        match = re.search(r'\b[0-5]\b', llm_response)
        if match:
            label = int(match.group())
            if label in self.config.EMOTION_LABELS:
                return label
        
        # Fallback: look for emotion names
        llm_lower = llm_response.lower()
        for label, emotion in self.config.EMOTION_LABELS.items():
            if emotion.lower() in llm_lower:
                return label
        
        return 0
    
    def classify(self, text: str, return_details: bool = False):
        """Classify a single text using RAG pipeline"""
        
        retrieved_examples = self.vector_store.search(text)
        prompt = self.create_prompt(text, retrieved_examples)
        llm_response = self.call_llm(prompt)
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
            time.sleep(1)  # Increased rate limiting for free tier
            
        return predictions