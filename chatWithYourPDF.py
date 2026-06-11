from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

# Document Loader

loader = PyPDFLoader(str(BASE_DIR / "PDFs" / "Velarro FAQ’s Deep Research.pdf"))
docs = loader.load()

print(f"Pages Loaded: {len(docs)}")

# Text Splitting into the chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

chunks = text_splitter.split_documents(docs)

print(f"Chunks Created: {len(chunks)}")

# Embeddings the chunks

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
)

# Vector DB

vector_store = InMemoryVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
)

print("Vector Store Created Successfully")

# Retriever

query = input("Ask the PDF: ")
results = vector_store.similarity_search(
    query,
    k=4,
)

context = "\n\n".join(
    f"[Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
    for doc in results
)

print(f"Retrieved Chunks: {len(results)}")

# Gemini LLM

llm = GoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0.2,
)

# Prompt

prompt = PromptTemplate(
    template="""
You are a helpful PDF question-answering assistant.

Answer the question using only the context from the PDF.
If the answer is not present in the context, say that the PDF does not contain enough information.

CONTEXT:
----------------
{context}
----------------

QUESTION:
{question}

ANSWER:
""",
    input_variables=["context", "question"],
)

# RAG Chain

chain = prompt | llm

answer = chain.invoke(
    {
        "context": context,
        "question": query,
    }
)

print("=" * 50)
print("Question:")
print(query)
print("=" * 50)
print("Answer:")
print(answer)
print("=" * 50)
