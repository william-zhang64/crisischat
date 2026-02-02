import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List
import asyncio
import json
from tqdm.asyncio import tqdm
import glob
import asyncio
import json
from tqdm.asyncio import tqdm
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

async def process_pdf(pdf_file, chunk_size, chunk_overlap):
    """
    Process a single PDF file: load, split into chunks, and add metadata.
    Skip files with errors (e.g., EOFError) and log the issue.
    """
    try:
        loader = PyPDFLoader(pdf_file)
        docs = loader.load()
        
        # Add metadata to each document
        for doc in docs:
            doc.metadata["source"] = pdf_file  # Add the PDF filename as metadata
            doc.metadata["page_number"] = doc.metadata.get("page_number", "Unknown")  # Retain page number if available
        
        # Split the documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = text_splitter.split_documents(docs)
        
        return chunks
    except EOFError as e:
        print(f"Skipping file due to EOFError: {pdf_file}. Error: {e}")
        return []
    except Exception as e:
        print(f"Skipping file due to unexpected error: {pdf_file}. Error: {e}")
        return []

async def load_and_split_documents(pdf_directory="data/pdfs/*.pdf", chunk_size=1000, chunk_overlap=200, output_file="chunks.jsonl"):
    """
    Load PDF documents from the specified directory asynchronously, split them into smaller chunks,
    retain metadata, and save the chunks to a JSONL file.
    """
    all_chunks = []
    pdf_files = glob.glob(pdf_directory)
    
    # Use tqdm for progress tracking
    tasks = [process_pdf(pdf_file, chunk_size, chunk_overlap) for pdf_file in pdf_files]
    for chunks in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Processing PDFs"):
        all_chunks.extend(await chunks)
    
    print(f"Loaded and split {len(all_chunks)} chunks from PDFs in '{pdf_directory}'.")
    
    # Save chunks to a JSONL file
    with open(output_file, "w") as f:
        for chunk in all_chunks:
            json.dump({
                "page_content": chunk.page_content,
                "metadata": chunk.metadata
            }, f)
            f.write("\n")
    
    print(f"Saved chunks to '{output_file}'.")
    return all_chunks

# Function to set up a vector store for document retrieval
def setup_vector_store(chunks, model_name="nomic-embed-text:latest", collection_name="faqs_collection"):
    """
    Set up a vector store for document retrieval using Chroma.
    """
    embeddings = OllamaEmbeddings(model=model_name, base_url="http://ollama.g21inference.llan.ll.mit.edu", client_kwargs={"verify": "/etc/ssl/certs/ca-certificates.crt"})
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory="./chroma_db"
    )
    return vector_store

# Define the structured output model
class RAGResponse(BaseModel):
    answer: str = Field(..., description="The answer to the user's question based on the provided documents.")
    sources: List[str] = Field(..., description="List of source documents used to generate the answer.")

# Function to retrieve relevant documents
def retrieve_documents(vector_store, query, k=5):
    """
    Retrieve relevant documents from the vector store based on the user's query.
    """
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
    relevant_docs = retriever.invoke(query)
    print(f"Retrieved {len(relevant_docs)} relevant documents.")
    print("Relevant Documents:", relevant_docs)
    return relevant_docs

def answer_with_llm(relevant_docs, query, model_name="llama3.3:latest"):
    """
    Use the LLM to answer the user's question based on the retrieved documents.
    Map context to sources in a dictionary to ensure accurate source attribution.
    """
    # Create a mapping of sources to their corresponding context
    source_context_map = {}
    for doc in relevant_docs:
        source = doc.metadata.get("source", "Unknown source")
        if source not in source_context_map:
            source_context_map[source] = []
        source_context_map[source].append(doc.page_content)
    
    # Combine context for each source into a single string
    source_context_map = {source: "\n".join(contexts) for source, contexts in source_context_map.items()}
    
    # Construct the overall context and source mapping for the prompt
    context = "\n\n".join([f"Source: {source}\n{content}" for source, content in source_context_map.items()])
    
    # Construct the prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an AI assistant that helps people find information from a set of documents. Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer. Also, return the source document file names that a user can click on to see how you arrived at the answer."),
        ("system", f"Context:\n{context}"),
        ("user", query)
    ])
    
    # Initialize the LLM with structured output
    llm = ChatOllama(model=model_name, base_url="http://ollama.g21inference.llan.ll.mit.edu", client_kwargs={"verify": "/etc/ssl/certs/ca-certificates.crt"})
    wrapped_llm = llm.with_structured_output(RAGResponse)  # Use structured output
    
    # Combine the prompt and LLM into a chain
    chain = prompt | wrapped_llm
    
    # Generate the answer
    result = chain.invoke({"input": query})
    print("LLM Result:", result)
    
    # Parse the structured output
    parsed = RAGResponse.model_validate(result)
    return parsed.answer, parsed.sources

# Main function to encapsulate the workflow
def setup_rag():
    # Step 1: Load and split documents
    if os.path.exists("chunks.jsonl"):
        print("Loading existing chunks from 'chunks.jsonl'...")
        chunks = []
        with open("chunks.jsonl", "r") as f:
            for i, line in enumerate(f):
                data = json.loads(line)
                data['id'] = f"chunk_{i}"
                chunk = type('Document', (object,), data)()  # Create a simple object to mimic Document
                chunks.append(chunk)
        print(f"Loaded {len(chunks)} chunks from 'chunks.jsonl'.")
    else:
        print("Loading and splitting documents...")
        chunks = asyncio.run(load_and_split_documents())
    vector_store = setup_vector_store(chunks)
    return vector_store

