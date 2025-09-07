Medical Chatbot Agent - README
Overview
A Medical Chatbot built with LangChain, GROQ LLM, and Streamlit. It processes medical PDFs, retrieves relevant information, and answers user queries with source references.

Features
PDF Processing: Extracts and processes text from PDFs.
Vector Search: Uses FAISS for efficient document retrieval.
GROQ LLM: Provides accurate answers using GROQ models.
Streamlit Interface: User-friendly chat interface.

Installation

1. Clone the repository:
   git clone <repository-url>
   cd medical_chatbot_agent
   
2.Create a virtual environment:
python3 -m venv env
source env/bin/activate  # On macOS/Linux

3. Install dependencies:
pip install -r requirements.txt

4. Set up environment variables in .env:

GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here
TOKENIZERS_PARALLELISM=false

Usage


Prepare PDF Documents: Place your medical PDFs in the data directory.

Create Vector Database: Run python create_memory_for_llm.py to process PDFs and create embeddings.

Test Console Chatbot: Run python connect_memory_with_llm.py to test the chatbot in the console.

Launch Web App: Run streamlit run medibot.py to start the chatbot interface in your browser.

Configuration

Supported GROQ Models: llama3-8b-8192, llama3-70b-8192, llama-3.1-8b-instant.
Customizable Parameters:
chunk_size and chunk_overlap in create_memory_for_llm.py.
temperature and k in medibot.py.
Troubleshooting
Environment Variable Error: Ensure .env file exists with correct API keys.
Vector Store Not Found: Run python create_memory_for_llm.py first.
Model Deprecated Error: Update to a supported GROQ model.
Security Notes
Add .env to .gitignore to prevent sensitive data from being committed.
Use environment variables for API keys and secrets.

License

This project is licensed under the MIT License.
