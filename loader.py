import os
from pypdf import PdfReader
from docx import Document


def load_txt(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
        return file.read()


def load_pdf(file_path):
    text = ""
    reader = PdfReader(file_path)

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()

        if page_text:
            text += f"\n\n[Page {page_number}]\n{page_text}"

    return text


def load_docx(file_path):
    document = Document(file_path)
    text = ""

    for paragraph in document.paragraphs:
        text += paragraph.text + "\n"

    return text


def load_documents(folder_path="data/docs"):
    documents = []

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if filename.endswith(".txt"):
            text = load_txt(file_path)

        elif filename.endswith(".pdf"):
            text = load_pdf(file_path)

        elif filename.endswith(".docx"):
            text = load_docx(file_path)

        else:
            continue

        documents.append({
            "filename": filename,
            "text": text
        })

    return documents