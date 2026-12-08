# Personal RAG Assistant

A command-line chatbot that answers questions from your own PDFs, markdown and text files. It remembers the last 10 exchanges, shows the source file and page for each answer, and says "I couldn't find that in your documents" when the answer isn't there.

Built with Python, LangChain, ChromaDB, HuggingFace embeddings (all-MiniLM-L6-v2) and the Groq API.

## Run it
1. Use Python 3.12 and make a virtual environment
2. pip install -r requirements.txt
3. pip install "langchain-groq>=0.3,<0.4" python-dotenv
4. Put a GROQ_API_KEY in a .env file
5. Add your documents to the docs/ folder
6. python rag.py
