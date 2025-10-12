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
        self.llm_available = self.check_llm_availability()
        
    def check_llm_availability(self):
        """Check if LLM is accessible"""
        try:
            response = requests.get(
                self.api_url,
                headers=self.headers,
                timeout=5
            )
            if response.status_code in [200, 503]:
                print(f"✓ LLM model {self.config.HF_LLM_MODEL} is accessible")
                return True
            else:
                print(f"✗ LLM model not accessible (Status: {response.status_code})")
                print("Using majority vote fallback from retrieved examples")
                return False
        except Exception as e:
            print(f"✗ Cannot access LLM: {e}")
            print("Using majority vote fallback from retrieved examples")
            return False
    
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
        
        max_retries = 1  # Only try once since we have fallback
        
        for attempt in range(max_retries):
            try:
                payload = {
                    "inputs": prompt,
                    "parameters": {
                        "max_new_tokens": 5,
                        "temperature": 0.01,
                        "return_full_text": False,
                        "do_sample": False
                    },
                    "options": {"wait_for_model": True, "use_cache": False}
                }
                
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=10  # Short timeout
                )
                
                # Handle 503 - Model loading
                if response.status_code == 503:
                    time.sleep(5)
                    continue
                
                # Handle 404/403 - Model not accessible
                if response.status_code in [404, 403]:
                    return 'fallback'
                
                response.raise_for_status()
                result = response.json()
                
                # Parse different response formats
                if isinstance(result, list) and len(result) > 0:
                    if isinstance(result[0], dict):
                        return result[0].get('generated_text', 'fallback').strip()
                    elif isinstance(result[0], str):
                        return result[0].strip()
                elif isinstance(result, dict):
                    return result.get('generated_text', 'fallback').strip()
                
                return 'fallback'
                
            except KeyboardInterrupt:
                raise
                
            except Exception:
                return 'fallback'
        
        return 'fallback'
    
    def parse_llm_output(self, llm_response: str) -> int:
        """Parse LLM output to extract label"""
        
        # If fallback was used, use majority vote
        if llm_response == 'fallback' or llm_response == 'fallback_majority_vote':
            return 0  # Will be overridden by majority vote in classify()
        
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
        
        # If LLM is not available, use majority vote from retrieved examples
        if not self.llm_available:
            predicted_label = self.majority_vote_classify(retrieved_examples)
            llm_response = "fallback_majority_vote"
            classification_method = "majority_vote"
        else:
            prompt = self.create_prompt(text, retrieved_examples)
            llm_response = self.call_llm(prompt)
            
            # Check if LLM failed and we need fallback
            if llm_response == 'fallback':
                predicted_label = self.majority_vote_classify(retrieved_examples)
                classification_method = "majority_vote_fallback"
            else:
                predicted_label = self.parse_llm_output(llm_response)
                classification_method = "llm"
        
        if return_details:
            return {
                'predicted_label': predicted_label,
                'predicted_emotion': self.config.EMOTION_LABELS[predicted_label],
                'retrieved_examples': retrieved_examples,
                'prompt': prompt if self.llm_available else None,
                'llm_response': llm_response,
                'classification_method': classification_method
            }
        
        return predicted_label
    
    def majority_vote_classify(self, retrieved_examples: List[Dict]) -> int:
        """Fallback: Use majority vote from retrieved examples"""
        from collections import Counter
        
        labels = [ex['label'] for ex in retrieved_examples]
        if labels:
            # Return most common label
            return Counter(labels).most_common(1)[0][0]
        return 0
    
    def batch_classify(self, texts: List[str]) -> List[int]:
        """Classify multiple texts"""
        from tqdm import tqdm
        
        predictions = []
        for text in tqdm(texts, desc="Classifying"):
            pred = self.classify(text)
            predictions.append(pred)
            if self.llm_available:
                time.sleep(0.5)  # Rate limiting only if using LLM
            
        return predictions