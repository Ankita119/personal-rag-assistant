import os
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory


def load_documents():
    loaders = []
    docs_path = "./docs"

    if not os.path.exists(docs_path):
        os.makedirs(docs_path)
        print("Created docs/ folder. Add your PDFs and text files there.")
        return []

    for file in os.listdir(docs_path):
        filepath = os.path.join(docs_path, file)
        if file.endswith(".pdf"):
            loaders.append(PyPDFLoader(filepath))
        elif file.endswith(".txt") or file.endswith(".md"):
            loaders.append(TextLoader(filepath))

    documents = []
    for loader in loaders:
        documents.extend(loader.load())

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)


def create_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory="./chroma_db"
    )
    return vectorstore

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a study assistant. Answer ONLY using the context below, which comes from the user's documents.
If the context does not contain the answer, say: "I couldn't find that in your documents."
Do not use outside knowledge. Keep answers clear and organized.
Context:
{context}

Question: {question}

Answer:""",
)

def build_chain(vectorstore):
    llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3
    )

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
        k=10
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 8}),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": PROMPT},
        verbose=False
    )

    return chain


def main():
    print("Loading documents...")
    documents = load_documents()

    if not documents:
        print("No documents found. Add files to the docs/ folder and try again.")
        return

    print(f"Loaded {len(documents)} documents")

    chunks = split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    vectorstore = create_vectorstore(chunks)
    print("Vector store created")

    chain = build_chain(vectorstore)
    print("\nRAG Assistant ready. Type your questions (type 'quit' to exit):\n")

    while True:
        question = input("You: ")
        if question.lower() in ["quit", "exit", "q"]:
            break

        response = chain.invoke({"question": question})
        print(f"\nAssistant: {response['answer']}\n")
        sources = set()
        for d in response["source_documents"][:3]:
            name = os.path.basename(d.metadata.get("source", "unknown"))
            page = d.metadata.get("page")
            sources.add(f"{name}, p.{page + 1}" if isinstance(page, int) else name)
        print("Sources: " + "; ".join(sorted(sources)) + "\n")


if __name__ == "__main__":
    main()
