# Gemini Multimodal AI Agent

A Python-based conversational AI agent powered by **Google Gemini 2.5 Flash** and **LangChain**. 
It features both a CLI version and a rich Web GUI built with **Streamlit**.

## Features
- **Multimodal Support**: Directly upload and chat about Images (JPG/PNG), PDFs, and Text files.
- **Persistent Memory**: Automatically saves conversation history (including file descriptions) to a structured JSON file.
- **Modern UI**: A complete web interface using Streamlit, featuring drag-and-drop file uploaders and markdown rendering.

## Requirements
- Python 3.9+ 
- A Google / Gemini API Key

## Installation
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install pypdf langchain-community langchain-google-genai streamlit python-dotenv
   ```
3. Create a `.env` file in the root directory and add your API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

## Usage
**Run the Web GUI (Recommended):**
```bash
python -m streamlit run app.py
```

**Run the CLI script:**
```bash
python chat.py
```
