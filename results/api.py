# api.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from src.rag_pipeline import RAGEmotionClassifier
from src.vector_store import WeaviateVectorStore
from src.config import Config
import os

app = FastAPI(
    title="EmotiSense API",
    description="Emotion Classification using RAG",
    version="1.0.0"
)

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production: ["http://localhost:3000", "https://yourdomain.com"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for classifier
config = Config()
vector_store = None
rag_classifier = None

class TextInput(BaseModel):
    text: str

class ClassificationResponse(BaseModel):
    predicted_emotion: str
    predicted_label: int
    confidence: Optional[float] = None

@app.on_event("startup")
async def startup_event():
    """Initialize the RAG classifier on server startup"""
    global vector_store, rag_classifier
    
    print("\n" + "="*60)
    print("🚀 STARTING EMOTISENSE API SERVER")
    print("="*60)
    
    try:
        # Connect to Weaviate
        print("\n📦 Connecting to Weaviate...")
        vector_store = WeaviateVectorStore(config)
        vector_store.connect()
        print("✓ Connected to Weaviate")
        
        # Initialize RAG classifier
        print("\n🤖 Initializing RAG classifier...")
        rag_classifier = RAGEmotionClassifier(vector_store, config)
        print("✓ RAG classifier ready!")
        
        print("\n" + "="*60)
        print("✓ API SERVER READY")
        print("="*60)
        print(f"\n📍 API running at: http://localhost:8000")
        print(f"📖 API docs at: http://localhost:8000/docs")
        print(f"🎨 Frontend at: http://localhost:3000 (or Claude artifact)")
        print("\n")
        
    except Exception as e:
        print(f"\n❌ Error during startup: {str(e)}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up connections on server shutdown"""
    global vector_store
    print("\n🔌 Shutting down...")
    if vector_store:
        vector_store.close()
    print("✓ Connections closed")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "EmotiSense API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "classify": "/classify",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "EmotiSense API",
        "classifier_loaded": rag_classifier is not None,
        "vector_store_connected": vector_store is not None
    }

@app.post("/classify", response_model=ClassificationResponse)
async def classify_emotion(input_data: TextInput):
    """
    Classify emotion from text input
    
    Args:
        input_data: TextInput object containing the text to classify
        
    Returns:
        ClassificationResponse with predicted emotion and label
    """
    try:
        # Validate input
        if not input_data.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        # Check if classifier is initialized
        if rag_classifier is None:
            raise HTTPException(
                status_code=503, 
                detail="Classifier not initialized. Please wait for server startup."
            )
        
        # Classify emotion
        print(f"\n📝 Classifying: '{input_data.text[:50]}...'")
        result = rag_classifier.classify(input_data.text, return_details=True)
        
        print(f"✓ Predicted: {result['predicted_emotion']}")
        
        return ClassificationResponse(
            predicted_emotion=result['predicted_emotion'],
            predicted_label=result['predicted_label']
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("STARTING EMOTISENSE SERVER")
    print("="*60 + "\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )