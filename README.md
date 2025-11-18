# RAG-based Emotion Classification System

This project is a RAG-based emotion classification system. It uses a Weaviate vector store to store the training data, and a RAG pipeline with a Gemini model to classify the emotions of new texts.

## Architecture

The project is divided into the following components:

- **`src/config.py`**: Contains the configuration for the project.
- **`src/data_processor.py`**: Loads, cleans, and preprocesses the emotion dataset.
- **`src/vector_store.py`**: Manages the Weaviate vector database.
- **`src/rag_pipeline.py`**: The main RAG pipeline for emotion classification.
- **`src/evaluation.py`**: Evaluates the performance of the RAG emotion classifier.
- **`results/main.py`**: The main script that ties everything together.
- **`results/api.py`**: A FastAPI application for serving the model.
- **`frontend/index.html`**: A simple frontend for interacting with the API.

## Setup

1. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

2. **Install dependencies**:
   ```bash
   pip install -r results/requirements.txt
   ```

3. **Obtain API Keys**:
   - **Weaviate**:
     - Go to the [Weaviate Cloud Console](https://console.weaviate.cloud/).
     - Create a new cluster.
     - Once the cluster is created, copy the `Cluster URL` and `API Key`.
   - **Hugging Face**:
     - Go to [Hugging Face](https://huggingface.co/).
     - Create an account or log in.
     - Go to your profile settings and create a new `Access Token`.
   - **Google AI Studio**:
     - Go to [Google AI Studio](https://aistudio.google.com/).
     - Create a new project or use an existing one.
     - Get your `API Key`.

4. **Set environment variables**:
   - Create a `.env` file in the root of the project and add the following variables, replacing the placeholders with your actual keys:
     ```
     WEAVIATE_URL="your-weaviate-url"
     WEAVIATE_API_KEY="your-weaviate-api-key"
     HF_API_TOKEN="your-hugging-face-api-token"
     GEMINI_API_KEY="your-gemini-api-key"
     ```

5. **Run the application**:
   - **Start the main script**:
     ```bash
     python results/main.py
     ```
   - **Start the API**:
     ```bash
     python results/api.py
     ```
   - **Open the frontend**:
     - Open `frontend/index.html` in your browser.

## Usage

1. Enter your name.
2. Enter a text in the chat interface.
3. The predicted emotion will be displayed in the chat interface.
