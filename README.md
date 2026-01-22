# Simple RAG Application for PDF Q&A

A command-line RAG (Retrieval-Augmented Generation) application that lets you ask questions about PDF documents in your directory.

## Features

- 📄 Automatically indexes all PDF files in the current directory
- 🔍 Retrieves relevant information using vector similarity search
- 💬 Interactive Q&A interface in the terminal
- 💾 Persistent vector database (no need to re-index every time)
- 🎯 Uses OpenAI's GPT-4 for accurate answers with source citations

## Prerequisites

- Python 3.8 or higher
- OpenAI API key

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file in the project directory:
```bash
cp .env.example .env
```

3. Edit the `.env` file and add your OpenAI API key:
```
OPENAI_API_KEY=sk-your-actual-api-key-here
```

**Important**: The `.env` file is already listed in `.gitignore` so it won't be committed to GitHub.

## Usage

1. Place your PDF files in the same directory as `rag_app.py`

2. Run the application:
```bash
python rag_app.py
```

3. The app will:
   - Scan for PDF files
   - Index them into a vector database (first run only)
   - Start an interactive Q&A session

4. Ask questions about your PDFs:
```
❓ Your question: What are the main topics covered in the document?
```

5. Commands:
   - Type any question to get an answer
   - Type `reindex` to re-process all PDFs
   - Type `quit` or `exit` to exit

## How It Works

1. **PDF Processing**: Extracts text from all PDFs in the directory
2. **Chunking**: Splits documents into manageable chunks (1000 chars with 200 char overlap)
3. **Embedding**: Converts chunks to vector embeddings using OpenAI's text-embedding-3-small
4. **Storage**: Stores embeddings in FAISS (Facebook AI Similarity Search - local vector database)
5. **Retrieval**: When you ask a question, finds the 5 most relevant chunks
6. **Generation**: Sends relevant context to GPT-4o-mini to generate an answer

## File Structure

After running, you'll see:
```
your-directory/
├── rag_app.py           # Main application
├── requirements.txt     # Dependencies
├── .env                 # Your API key (NOT committed to git)
├── .env.example         # Template for .env
├── .gitignore          # Prevents sensitive files from being committed
├── README.md           # This file
├── your_document.pdf    # Your PDF files
└── vector_db/          # FAISS vector database (auto-created, NOT committed)
```

## GitHub Setup

The project is ready for GitHub! The `.gitignore` file ensures:
- ✅ Your `.env` file (with API key) stays private
- ✅ The `vector_db/` folder isn't uploaded
- ✅ Python cache files are excluded

Just initialize git and push:
```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin your-repo-url
git push -u origin main
```

Other users can clone your repo and create their own `.env` file using `.env.example` as a template.

## Customization

You can modify these parameters in the code:

- **Chunk size**: Change `chunk_size=1000` in `RecursiveCharacterTextSplitter`
- **Number of retrieved chunks**: Change `n_results=5` in `retrieve_relevant_chunks`
- **LLM model**: Change `model="gpt-4o-mini"` to another OpenAI model
- **Embedding model**: Change `model="text-embedding-3-small"` to another embedding model

## Cost Considerations

- **Embeddings**: text-embedding-3-small is very cheap (~$0.00002/1K tokens)
- **LLM**: gpt-4o-mini is cost-effective (~$0.15/1M input tokens)
- Indexing is a one-time cost per PDF
- Each question costs a small amount for embedding + LLM generation

## Troubleshooting

**No PDFs found**: Make sure PDF files are in the same directory as the script

**API Key error**: 
- Make sure you created a `.env` file (copy from `.env.example`)
- Check that your API key is correctly set in the `.env` file
- Ensure there are no extra spaces or quotes around the key

**Import errors**: Run `pip install -r requirements.txt`

**Poor answers**: Try increasing `n_results` for more context or use a more powerful model like `gpt-4o`

## License

MIT License - feel free to modify and use as needed!
