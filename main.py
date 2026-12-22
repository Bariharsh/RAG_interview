from fastapi import FastAPI, UploadFile, File, HTTPException
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss 
from pydantic import BaseModel
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()


# LLM Intergration
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

def generate_answer(question,context):
    prompt = f"""context: {context} question: {question}"""

    response = client.interactions.create(
        model = "gemini-2.5-flash",
        system_instruction="You're smart chatbot that takes context from retribed documents treat each document as a context and give answer and remember the strict rules if rag dont retrive any relavent context answer graxcefully that its not in document state ignorance if the answer is not found.",
        input=prompt
    )

    return response.output_text


class Query(BaseModel):
    question: str

app = FastAPI()

#Embedding and Indexing part
model = SentenceTransformer("all-miniLM-l6-v2")
dimension = model.get_sentence_embedding_dimension()
index = faiss.IndexFlatIP(dimension)

stored_chunks = []

# function for Chunking.
def create_chunks(text, chunk_size=500,overlap=100):
    if chunk_size <= 0:
        raise ValueError("Chunk size is zero")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunks.append(text[start:end])

        if end >= len(text):
            break
 
        start += chunk_size - overlap

    return chunks


# Doc uploading
@app.post("/upload")
def upload(files: list[UploadFile] = File(...)):
    try:
        upload_files = []
        
        for file in files:
            if not file.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only PDF Allowed")
        
            reader = PdfReader(file.file)
        
            text = ""
        
            for page in reader.pages:
                text += page.extract_text() + "\n"

            chunks = create_chunks(text)

            #Embedding and Indexing part
            embeddings = model.encode(chunks,normalize_embeddings=True).astype("float32")
            index.add(embeddings)

            stored_chunks.extend(chunks)
        
            upload_files.append({
                "filename": file.filename
            })

        return {
            "files": len(upload_files),
            "chunks": len(chunks),
            "chunks_content": chunks[:500],
            "content":text[:100],
            "embeddings": embeddings.shape,
            "vectors": index.ntotal
        }


    except Exception as e:
        print(e)



#Retrival Mechanism Part
@app.post("/ask")
def ask(query: Query):

    query_embeddings = model.encode([query.question],normalize_embeddings=True).astype("float32")

    k = min(5, index.ntotal)

    scores, indices = index.search(query_embeddings, k)

    results = [
        {
            "text":stored_chunks[i],
            "Score": score
        }
        for i, score in zip(indices[0],scores[0])
        if i>=0
    ]

    context = (result["text"] for result in results)

    # LLM Intergration
    answer = generate_answer(query.question, context)
 
    return {
        "question": query.question,
        "answer": answer,
    }