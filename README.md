# 🩺 Medical Chatbot Agent

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![LangChain](https://img.shields.io/badge/LangChain-Enabled-orange)

A powerful chatbot 💬 built with **LangChain**, **GROQ LLM**, and **Streamlit** that processes 📄 medical PDFs, retrieves 🧠 relevant information, and answers user queries with **source references** 🔍.  

---

## ✨ Features
<details>
  <summary>Click to expand</summary>

- 📚 **PDF Document Processing**: Extracts and processes text from PDFs.  
- 🔍 **Vector Search**: Uses FAISS for efficient document retrieval.  
- 🤖 **GROQ LLM Integration**: Provides accurate answers using GROQ models.  
- 💬 **Interactive Chat Interface**: Built with Streamlit for user-friendly interaction.  
- 📖 **Source Documentation**: Provides references to source documents for transparency.  

</details>

---

## ✅ Prerequisites
- Python **3.8+**  
- GROQ API Key  
- HuggingFace API Key  

---

## ⚙️ Installation

```bash
# 1. Clone the Repository
git clone <repository-url>
cd medical_chatbot_agent

# 2. Create a Virtual Environment
python3 -m venv env
source env/bin/activate   # macOS/Linux
env\Scripts\activate      # Windows

# 3. Install Required Packages
pip install -r requirements.txt

# 4. Create a .env File (add your API keys)
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here
TOKENIZERS_PARALLELISM=false


📂 Project Structure

medical_chatbot_agent/
├── medibot.py                  # Streamlit UI
├── connect_memory_with_llm.py  # Console-based chatbot
├── create_memory_for_llm.py    # Document processing and vector store creation
├── vectorstore/                # FAISS vector database
├── data/                       # PDF documents directory
├── requirements.txt            # Dependencies
└── .env                        # API keys



