#!/usr/bin/env python3
"""
Simple RAG Application for PDF Question Answering
Processes PDFs in the current directory and answers questions based on their content.
"""

import os
import sys
from pathlib import Path
from typing import List

# Load environment variables from .env file
from dotenv import load_dotenv

# PDF processing
from pypdf import PdfReader

# Vector store and embeddings
import chromadb
from chromadb.config import Settings

# OpenAI for embeddings and LLM
from openai import OpenAI

# Text splitting
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()


class RAGApplication:
    def __init__(self, pdf_directory: str = "."):
        """Initialize the RAG application."""
        self.pdf_directory = Path(pdf_directory)
        self.client = OpenAI()  # Uses OPENAI_API_KEY from environment
        
        # Initialize ChromaDB with persistent storage
        self.chroma_client = chromadb.Client(Settings(
            persist_directory="./chroma_db",
            anonymized_telemetry=False
        ))
        
        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection("pdf_documents")
            print("✓ Loaded existing vector database")
        except:
            self.collection = self.chroma_client.create_collection(
                name="pdf_documents",
                metadata={"hnsw:space": "cosine"}
            )
            print("✓ Created new vector database")
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
    
    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """Extract text from a PDF file."""
        try:
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            print(f"✗ Error reading {pdf_path.name}: {e}")
            return ""
    
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using OpenAI."""
        response = self.client.embeddings.create(
            input=text,
            model="text-embedding-3-small"
        )
        return response.data[0].embedding
    
    def index_pdfs(self):
        """Index all PDF files in the directory."""
        pdf_files = list(self.pdf_directory.glob("*.pdf"))
        
        if not pdf_files:
            print("⚠ No PDF files found in the current directory")
            return
        
        print(f"\n📚 Found {len(pdf_files)} PDF file(s)")
        
        # Check if already indexed
        existing_docs = self.collection.get()
        if existing_docs['ids']:
            print(f"✓ Database already contains {len(existing_docs['ids'])} chunks")
            response = input("Do you want to re-index? (y/n): ").strip().lower()
            if response != 'y':
                return
            # Clear collection
            self.chroma_client.delete_collection("pdf_documents")
            self.collection = self.chroma_client.create_collection(
                name="pdf_documents",
                metadata={"hnsw:space": "cosine"}
            )
        
        all_chunks = []
        all_metadatas = []
        all_ids = []
        
        for pdf_file in pdf_files:
            print(f"  Processing: {pdf_file.name}...")
            text = self.extract_text_from_pdf(pdf_file)
            
            if not text.strip():
                print(f"  ✗ No text extracted from {pdf_file.name}")
                continue
            
            # Split into chunks
            chunks = self.text_splitter.split_text(text)
            print(f"    → Created {len(chunks)} chunks")
            
            # Prepare data for this PDF
            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadatas.append({
                    "source": pdf_file.name,
                    "chunk_id": i
                })
                all_ids.append(f"{pdf_file.stem}_{i}")
        
        if all_chunks:
            print(f"\n🔄 Generating embeddings for {len(all_chunks)} chunks...")
            embeddings = [self.get_embedding(chunk) for chunk in all_chunks]
            
            print("💾 Storing in vector database...")
            self.collection.add(
                embeddings=embeddings,
                documents=all_chunks,
                metadatas=all_metadatas,
                ids=all_ids
            )
            print(f"✓ Successfully indexed {len(all_chunks)} chunks from {len(pdf_files)} PDF(s)\n")
        else:
            print("✗ No content to index\n")
    
    def retrieve_relevant_chunks(self, query: str, n_results: int = 5) -> tuple:
        """Retrieve relevant chunks for a query."""
        query_embedding = self.get_embedding(query)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        return results['documents'][0], results['metadatas'][0]
    
    def answer_question(self, question: str) -> str:
        """Answer a question using RAG."""
        # Retrieve relevant context
        documents, metadatas = self.retrieve_relevant_chunks(question)
        
        if not documents:
            return "I couldn't find any relevant information in the PDFs to answer your question."
        
        # Build context from retrieved documents
        context = "\n\n".join([
            f"[From {meta['source']}]\n{doc}" 
            for doc, meta in zip(documents, metadatas)
        ])
        
        # Create prompt for LLM
        prompt = f"""Based on the following context from PDF documents, please answer the question.
If the answer cannot be found in the context, say so.

Context:
{context}

Question: {question}

Answer:"""
        
        # Get answer from LLM
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context from PDF documents. Be concise and cite the source when relevant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        return response.choices[0].message.content
    
    def interactive_loop(self):
        """Run interactive Q&A loop."""
        print("\n" + "="*60)
        print("RAG Q&A System - Ready!")
        print("="*60)
        print("Commands:")
        print("  - Type your question to get an answer")
        print("  - Type 'reindex' to re-index PDFs")
        print("  - Type 'quit' or 'exit' to quit")
        print("="*60 + "\n")
        
        while True:
            try:
                question = input("❓ Your question: ").strip()
                
                if not question:
                    continue
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                if question.lower() == 'reindex':
                    self.index_pdfs()
                    continue
                
                print("\n🤔 Thinking...\n")
                answer = self.answer_question(question)
                print(f"💡 Answer:\n{answer}\n")
                print("-" * 60 + "\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n✗ Error: {e}\n")


def main():
    """Main entry point."""
    print("\n🚀 Starting RAG Application...\n")
    
    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        print("✗ Error: OPENAI_API_KEY not found")
        print("\n📝 Please create a .env file with:")
        print("   OPENAI_API_KEY=your-api-key-here")
        print("\n   (See .env.example for reference)")
        sys.exit(1)
    
    # Initialize RAG app
    app = RAGApplication()
    
    # Index PDFs
    app.index_pdfs()
    
    # Start interactive loop
    app.interactive_loop()


if __name__ == "__main__":
    main()
