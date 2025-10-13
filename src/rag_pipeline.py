# rag_pipeline.py
from typing import List, Dict
import google.generativeai as genai
import re
import time

class RAGEmotionClassifier:
    """Main RAG pipeline for emotion classification using Gemini"""
    
    def __init__(self, vector_store, config):
        self.vector_store = vector_store
        self.config = config
        self.llm_available = self.initialize_gemini()
        
    def initialize_gemini(self):
        """Initialize Gemini API"""
        try:
            # Check if API key is set
            if not self.config.GEMINI_API_KEY or self.config.GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
                print("✗ Gemini API key not set in config.py")
                print("Using majority vote fallback from retrieved examples")
                return False
            
            genai.configure(api_key=self.config.GEMINI_API_KEY)
            self.model = genai.GenerativeModel(self.config.GEMINI_MODEL)
            
            # Test with a simple query
            test_response = self.model.generate_content("Hello")
            
            print(f"✓ Gemini model {self.config.GEMINI_MODEL} is accessible")
            return True
            
        except Exception as e:
            print(f"✗ Cannot access Gemini: {e}")
            print("Using majority vote fallback from retrieved examples")
            return False
    
    def create_prompt(self, query_text: str, retrieved_examples: List[Dict]) -> str:
        """Create few-shot prompt with retrieved examples"""
        
        prompt = """You are an emotion classifier. Classify the given text into ONE of these emotions:
0 = sadness
1 = joy
2 = love
3 = anger
4 = fear
5 = surprise

Here are some examples:

"""
        
        # Add top 3 retrieved examples
        for i, example in enumerate(retrieved_examples[:3], 1):
            emotion_name = self.config.EMOTION_LABELS[example['label']]
            prompt += f"Text: \"{example['text']}\"\nEmotion: {example['label']} ({emotion_name})\n\n"
        
        prompt += f"""Now classify this text:
Text: "{query_text}"
Emotion: 

IMPORTANT: Respond with ONLY the number (0-5). Do not include any explanation."""
        
        return prompt
    
    def call_llm(self, prompt: str) -> str:
        """Call Gemini API with robust response handling"""
        
        try:
            # Configure generation settings
            generation_config = {
                'temperature': 0.1,
                'top_p': 0.95,
                'top_k': 40,
                'max_output_tokens': 10,
            }
            
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            # Handle different response structures
            if response:
                # Try direct text access first
                try:
                    if hasattr(response, 'text') and response.text:
                        return response.text.strip()
                except:
                    pass
                
                # Try parts accessor
                try:
                    if hasattr(response, 'parts') and response.parts:
                        return response.parts[0].text.strip()
                except:
                    pass
                
                # Try candidates accessor
                try:
                    if hasattr(response, 'candidates') and response.candidates:
                        if response.candidates[0].content.parts:
                            return response.candidates[0].content.parts[0].text.strip()
                except:
                    pass
            
            return 'fallback'
            
        except Exception as e:
            error_msg = str(e)
            # Don't print rate limit errors multiple times
            if '429' not in error_msg:
                print(f"Gemini API error: {error_msg}")
            return 'fallback'
    
    def parse_llm_output(self, llm_response: str) -> int:
        """Parse LLM output to extract label"""
        
        # If fallback was used
        if llm_response == 'fallback' or llm_response == 'fallback_majority_vote':
            return 0  # Will be overridden by majority vote in classify()
        
        # Try to find a number 0-5 at the start of response
        match = re.search(r'\b([0-5])\b', llm_response)
        if match:
            label = int(match.group(1))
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
            prompt = None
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
                'prompt': prompt,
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
                time.sleep(0.2)  # Rate limiting - Gemini allows more requests
            
        return predictions