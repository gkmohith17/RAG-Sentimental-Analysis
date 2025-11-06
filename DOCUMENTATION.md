# Project Documentation

## `src/config.py`

This file contains the configuration for the entire project. It uses a `Config` class to store all the settings, which are loaded from environment variables with sensible defaults.

### Weaviate Cloud Configuration

- `WEAVIATE_URL`: The URL of the Weaviate Cloud instance.
- `WEAVIATE_API_KEY`: The API key for the Weaviate Cloud instance.
- `WEAVIATE_CLASS_NAME`: The name of the class in Weaviate where the data is stored.

### Hugging Face Embedding Configuration

- `HF_API_TOKEN`: The API token for the Hugging Face Hub.
- `HF_EMBEDDING_MODEL`: The name of the Hugging Face model to use for generating embeddings.
- `HF_API_URL`: The URL for the Hugging Face Inference API.

### Gemini API Configuration

- `GEMINI_API_KEY`: The API key for the Gemini API.
- `GEMINI_MODEL`: The name of the Gemini model to use for the generative part of the RAG pipeline.

### RAG Parameters

- `TOP_K_RETRIEVAL`: The number of documents to retrieve from the vector store for the RAG pipeline.

### Emotion Labels

- `EMOTION_LABELS`: A dictionary mapping the integer labels in the dataset to their string representations.

### Data paths

- `DATA_PATH`: The path to the emotion dataset CSV file.
- `RESULTS_PATH`: The path to the directory where results (like the confusion matrix) are saved.

## `src/data_processor.py`

This file contains the `DataProcessor` class, which is responsible for loading, cleaning, and preprocessing the emotion dataset.

### `__init__(self, config)`

- The constructor takes a `config` object as input and stores it for later use.

### `clean_text(self, text: str) -> str`

- This method takes a string as input and performs the following cleaning and normalization steps:
  - Converts the text to lowercase.
  - Removes URLs, mentions (`@`), and hashtags (`#`).
  - Replaces multiple whitespace characters with a single space.
  - Strips leading and trailing whitespace.

### `reduce_dataset(self, df: pd.DataFrame, fraction: float = 0.5) -> pd.DataFrame`

- This method reduces the size of the dataset while maintaining the original label distribution. It uses `train_test_split` with stratification to achieve this.

### `load_data(self, filepath: str, reduce_by: float = None) -> pd.DataFrame`

- This method loads the emotion dataset from the specified file path. It performs the following steps:
  - Reads the CSV file into a pandas DataFrame.
  - Handles potential `UnicodeDecodeError` by trying a different encoding.
  - Renames columns to a standard format (`text` and `label`).
  - Applies the `clean_text` method to the `text` column.
  - Removes rows with empty `clean_text`.
  - Optionally reduces the dataset size by calling `reduce_dataset`.

### `create_train_test_split(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]`

- This method splits the DataFrame into training and testing sets. It uses `train_test_split` with stratification to ensure that the label distribution is the same in both sets.

## `src/vector_store.py`

This file contains the `WeaviateVectorStore` class, which manages the Weaviate vector database.

### `__init__(self, config)`

- The constructor takes a `config` object as input and stores it for later use.

### `get_hf_embeddings(self, texts: list[str]) -> list[list[float]]`

- This method gets embeddings from the Hugging Face Inference API for a list of texts. It sends a POST request to the API with the text and returns the embedding.

### `connect(self)`

- This method connects to the Weaviate Cloud instance using the URL and API key from the config.

### `create_schema(self)`

- This method creates the schema for the emotion tweets in Weaviate. It deletes any existing collection with the same name and creates a new one with the specified properties.

### `ingest_data(self, df: pd.DataFrame, batch_size: int = 10)`

- This method ingests the training data into Weaviate. It iterates over the DataFrame in batches, gets the embeddings for the `clean_text`, and adds the data to the Weaviate collection.

### `search(self, query_text: str, limit: int = None) -> List[Dict]`

- This method searches for similar examples in the vector store. It gets the embedding for the query text and uses the `near_vector` method to find the most similar documents.

### `close(self)`

- This method closes the connection to the Weaviate Cloud instance.

## `src/rag_pipeline.py`

This file contains the `RAGEmotionClassifier` class, which is the main RAG pipeline for emotion classification.

### `__init__(self, vector_store, config)`

- The constructor takes a `vector_store` object and a `config` object as input. It also initializes the Gemini model.

### `initialize_gemini(self)`

- This method initializes the Gemini API. It checks if the API key is set and if the model is accessible. If not, it falls back to a majority vote classification.

### `create_prompt(self, query_text: str, retrieved_examples: List[Dict]) -> str`

- This method creates the few-shot prompt for the Gemini model. It includes the task description, the possible emotion labels, and the top 3 retrieved examples.

### `call_llm(self, prompt: str) -> str`

- This method calls the Gemini API with the prompt. It includes robust response handling to handle different response structures and API errors.

### `parse_llm_output(self, llm_response: str) -> int`

- This method parses the output from the Gemini model to extract the predicted label. It looks for a number between 0 and 5, and if it doesn't find one, it looks for the emotion name.

### `classify(self, text: str, return_details: bool = False)`

- This method classifies a single text using the RAG pipeline. It retrieves similar examples from the vector store, creates a prompt, calls the Gemini model, and parses the output. If the Gemini model is not available or fails, it falls back to a majority vote classification.

### `majority_vote_classify(self, retrieved_examples: List[Dict]) -> int`

- This is a fallback method that uses a majority vote from the retrieved examples to classify the text.

### `batch_classify(self, texts: List[str]) -> List[int]`

- This method classifies a list of texts. It iterates over the texts and calls the `classify` method for each one.

## `src/evaluation.py`

This file contains the `RAGEvaluator` class, which is used to evaluate the performance of the RAG emotion classifier.

### `__init__(self, config)`

- The constructor takes a `config` object as input and stores it for later use.

### `compute_metrics(self, y_true: List[int], y_pred: List[int]) -> Dict`

- This method computes the accuracy, precision, recall, and F1-score for the given true and predicted labels.

### `plot_confusion_matrix(self, y_true: List[int], y_pred: List[int], save_path: str = None)`

- This method plots a confusion matrix for the given true and predicted labels. It can also save the plot to a file.

### `generate_report(self, y_true: List[int], y_pred: List[int]) -> Dict`

- This method generates a report of the evaluation metrics. It prints the accuracy, precision, recall, and F1-score to the console.

## `results/main.py`

This is the main script that ties everything together. It runs the entire pipeline, from loading the data to evaluating the model.

### `main()`

- **Step 1: Data Loading**: Initializes the `DataProcessor` and loads the data. It also splits the data into training and testing sets.
- **Step 2: Weaviate Cloud Setup**: Initializes the `WeaviateVectorStore`, connects to the Weaviate Cloud instance, creates the schema, and ingests the training data.
- **Step 3: RAG Pipeline Initialization**: Initializes the `RAGEmotionClassifier`.
- **Step 4: Sample Prediction**: Takes a sample from the test set, classifies it, and prints the results.
- **Step 5: Evaluation**: Evaluates the model on a subset of the test data. It generates a report of the metrics and plots a confusion matrix.
- **Step 6: Keep connection alive for API**: This script is intended to be run as a backend for the API. It keeps the connection to the vector store open so that the API can use it.

## `results/api.py`

This file contains the FastAPI application for serving the model.

### `startup_event()`

- This function is called when the server starts up. It initializes the `WeaviateVectorStore` and the `RAGEmotionClassifier`.

### `shutdown_event()`

- This function is called when the server shuts down. It closes the connection to the Weaviate Cloud instance.

### Endpoints

- **`GET /`**: The root endpoint. Returns a welcome message and a list of available endpoints.
- **`GET /health`**: A health check endpoint. Returns the status of the API and the classifier.
- **`POST /classify`**: The main endpoint for classifying emotions. It takes a JSON object with a `text` field as input and returns a JSON object with the predicted emotion and label.

## `frontend/index.html`

This file contains a simple frontend for interacting with the API. It is built with React and Tailwind CSS.

### UI Flow

1. **Welcome Screen**: A welcome screen is displayed with a "Get Started" button.
2. **Name Input**: The user is prompted to enter their name.
3. **Chat Interface**: A chat interface is displayed where the user can enter text and see the predicted emotion.

### `classifyEmotion(text)`

- This function sends a POST request to the `/classify` endpoint of the API with the user's text. It then returns the JSON response from the API.
