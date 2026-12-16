from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def read_pdf_file(file_name):
    docs = []
    pdf_reader = PdfReader(file_name)
    for i, page in enumerate(pdf_reader.pages):
        doc = Document(page_content=page.extract_text() or '', metadata={"source": file_name, "page": i+1})
        docs.append(doc)
    return docs

def main():
    docs = read_pdf_file("symptoms.pdf")
    for doc in docs:
        print(doc.page_content)

if __name__ == "__main__":
    main()

