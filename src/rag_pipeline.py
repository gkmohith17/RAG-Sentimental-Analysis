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
        """Create few-shot prompt with retrieved examples"""
        
        emotion_labels_str = ", ".join([f"{k}: {v}" for k, v in self.config.EMOTION_LABELS.items()])
        
        prompt = f"""Classify the text into one emotion category: {emotion_labels_str}

Examples:
"""
        
        for i, example in enumerate(retrieved_examples, 1):
            prompt += f"{i}. Text: \"{example['text']}\" → Emotion: {example['label']} ({example['emotion_name']})\n"
        
        prompt += f"""
Now classify this text. Reply with ONLY the number (0-5):
Text: "{query_text}"
Classification:"""
        
        return prompt
    
    def call_llm(self, prompt: str) -> str:
        """Call Hugging Face LLM API"""
        
        max_retries = 3
        retry_delay = 20
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json={
                        "inputs": prompt,
                        "parameters": {
                            "max_new_tokens": 10,
                            "temperature": 0.1,
                            "return_full_text": False
                        },
                        "options": {"wait_for_model": True}
                    }
                )
                
                if response.status_code == 503:
                    print(f"Model loading... waiting {retry_delay}s")
                    time.sleep(retry_delay)
                    continue
                
                response.raise_for_status()
                result = response.json()
                
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get('generated_text', '0').strip()
                
                return '0'
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Error: {e}. Retrying...")
                    time.sleep(retry_delay)
                else:
                    print(f"Failed after {max_retries} attempts: {e}")
                    return '0'
        
        return '0'
    
    def parse_llm_output(self, llm_response: str) -> int:
        """Parse LLM output to extract label"""
        
        match = re.search(r'\d+', llm_response)
        if match:
            label = int(match.group())
            if label in self.config.EMOTION_LABELS:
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
            time.sleep(0.5)  # Rate limiting
            
        return predictions