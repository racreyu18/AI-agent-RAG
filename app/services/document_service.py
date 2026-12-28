
from pypdf import PdfReader


# Extract text from PDF while preserving page numbers
def extract_pages_from_pdf(file_path: str) -> list[dict]:

    reader = PdfReader(file_path)

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if page_text and page_text.strip():

            extracted_pages.append({
                "page_number": page_number,
                "text": page_text.strip()
            })

    return extracted_pages


# Extract complete PDF text (backward compatibility)
def extract_text_from_pdf(file_path: str) -> str:

    pages = extract_pages_from_pdf(file_path)

    extracted_text = "\n".join(
        page["text"] for page in pages
    )

    return extracted_text
