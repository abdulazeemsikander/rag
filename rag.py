from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import hashlib

EXIT_WORDS = {"q", "quit", "exit", "bye", "see you"}

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True})   #relate to linear algebra 

vectorstore = Chroma(
    collection_name = 'medical_data',
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={"hnsw:space": "cosine"}
)


def generate_id(docs):
    return [
        hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs
    ]


def read_pdf_file(file_name):
    docs = []
    pdf_reader = PdfReader(file_name)
    for i, page in enumerate(pdf_reader.pages):
        doc = Document(page_content=page.extract_text() or '', metadata={"source": file_name, "page": i+1})
        docs.append(doc)
    return docs

def main():
    docs = read_pdf_file("symptoms.pdf")
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10
    )

    chunks = splitter.split_documents(docs)

    chunk_ids = generate_id(chunks)  # Generate unique IDs for each chunk based on their content

    vectorstore.add_documents(chunks, ids = chunk_ids) #chroma uses model to create embeddings for each chunk and store them in the vector database

    while True:
        print("\n")
        user_input = input("Ask something (type 'q' to terminate): ")
        command = user_input.strip().lower()
        print("\n")
        if command in EXIT_WORDS:
            print("Terminating the chatbot. Goodbye!")
            break

        retrieved_chunks = vectorstore.similarity_search_with_score(user_input, k=3)  # Retrieve the top 3 most similar chunks based on the user's query

        for i, chunk in enumerate(retrieved_chunks):
            print(f"----- Chunk {i} ------  \n")
            print(f"Content: {chunk[0].page_content}")
            print(f"Score: {chunk[1]:.3f}")
            print("\n")
            print(f"Metadata: Source: {chunk[0].metadata['source']}")
            print(f"Page: {chunk[0].metadata['page']}")
            print(f'{chunk[0].page_content[:200]}\n')  # Print the first 200 characters of the chunk content for a quick preview

if __name__ == "__main__":
    main()

