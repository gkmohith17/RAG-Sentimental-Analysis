# main.py
import os
from src.config import Config
from src.data_processor import DataProcessor
from src.vector_store import WeaviateVectorStore
from src.rag_pipeline import RAGEmotionClassifier
from src.evaluation import RAGEvaluator

def main():
    """Main execution pipeline"""
    
    print("\n🚀 RAG-BASED EMOTION CLASSIFICATION SYSTEM (Cloud + HF)\n")
    
    config = Config()
    os.makedirs(config.RESULTS_PATH, exist_ok=True)
    
    # Step 1: Load data
    print("\n" + "="*60)
    print("STEP 1: DATA LOADING")
    print("="*60)
    
    processor = DataProcessor(config)
    df = processor.load_data(config.DATA_PATH)
    train_df, test_df = processor.create_train_test_split(df, test_size=0.2)
    
    # Step 2: Setup Weaviate Cloud
    print("\n" + "="*60)
    print("STEP 2: WEAVIATE CLOUD SETUP")
    print("="*60)
    
    vector_store = WeaviateVectorStore(config)
    vector_store.connect()
    vector_store.create_schema()
    vector_store.ingest_data(train_df)
    
    # Step 3: Initialize RAG
    print("\n" + "="*60)
    print("STEP 3: RAG PIPELINE INITIALIZATION")
    print("="*60)
    
    rag_classifier = RAGEmotionClassifier(vector_store, config)
    print("✓ RAG classifier ready")
    
    # Step 4: Sample prediction
    print("\n" + "="*60)
    print("STEP 4: SAMPLE PREDICTION")
    print("="*60)
    
    sample_text = test_df.iloc[0]['clean_text']
    result = rag_classifier.classify(sample_text, return_details=True)
    
    print(f"\nInput: {sample_text}")
    print(f"Predicted: {result['predicted_label']} ({result['predicted_emotion']})")
    print(f"\nRetrieved Examples:")
    for i, ex in enumerate(result['retrieved_examples'], 1):
        print(f"  {i}. [{ex['emotion_name']}] {ex['text'][:60]}...")
    
    # Step 5: Evaluate
    print("\n" + "="*60)
    print("STEP 5: EVALUATION (First 50 samples)")
    print("="*60)
    
    test_subset = test_df.head(50)  # Test on subset to save API calls
    predictions = rag_classifier.batch_classify(test_subset['clean_text'].tolist())
    
    evaluator = RAGEvaluator(config)
    metrics = evaluator.generate_report(test_subset['label'].tolist(), predictions)
    
    evaluator.plot_confusion_matrix(
        test_subset['label'].tolist(),
        predictions,
        save_path=os.path.join(config.RESULTS_PATH, 'confusion_matrix.png')
    )
    
    # Step 6: Interactive testing
    print("\n" + "="*60)
    print("STEP 6: INTERACTIVE TESTING")
    print("="*60)
    print("\nType text to classify (or 'quit' to exit)\n")
    
    while True:
        user_input = input("Enter text: ").strip()
        
        if user_input.lower() == 'quit':
            break
            
        if user_input:
            result = rag_classifier.classify(user_input, return_details=True)
            print(f"\n→ Predicted: {result['predicted_emotion']} (label: {result['predicted_label']})\n")
    
    vector_store.close()
    print("\n✓ Pipeline completed!")

if __name__ == "__main__":
    main()