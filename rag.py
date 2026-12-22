from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True})   #relate to linear algebra 

vectorstore = Chroma(
    collection_name = 'medical_data',
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={"hnsw:space": "cosine"}
)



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

    vectorstore.add_documents(chunks) #chroma uses model to create embeddings for each chunk and store them in the vector database

    vectorstore.add_documents(chunks)  # Add the chunks to the vectorstore

    all_docs = vectorstore.get()

    print(len(all_docs['documents']))  # Print the number of documents in the vectorstore
    print(all_docs['documents'][0])  # Print the first document in the vectorstore




if __name__ == "__main__":
    main()

