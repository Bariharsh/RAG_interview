from fastapi import FastAPI, UploadFile, File
from pypdf import PdfReader

app = FastAPI()

# Doc uploading
@app.post("/upload")
def upload(file: UploadFile = File(...)):

    reader = PdfReader(file.file)

    text = ""

    for page in reader.pages:
        text += page.extract_text() + "\n"

    return {
        "content":text[:100]
    }