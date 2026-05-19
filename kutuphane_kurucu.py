import os
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions

#         Chunker
def chunk_text(main_text, size=1500):
    pieces = []
    current_piece = ""
    clean_text = " ".join(main_text.split())
    sentences = clean_text.split(". ")

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence: continue
        if not sentence.endswith("."): sentence += "."

        if len(current_piece) + len(sentence) < size:
            current_piece += sentence + " "
        else:
            pieces.append(current_piece.strip())
            current_piece = sentence + " "
            
    if current_piece:
        pieces.append(current_piece.strip())
    return pieces

#             Reader

PDF_DIR = "./Kitaplik_pdf"
all_law_packets = []

for file_name in os.listdir(PDF_DIR):
    if file_name.endswith(".pdf"):
        _path = os.path.join(PDF_DIR, file_name)
        reader = PdfReader(_path)
        full_document_text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text: 
                full_document_text += page_text + " "
        
        packets = chunk_text(full_document_text, size=1500)
        all_law_packets.extend(packets)


#                       Chromadb


embedding_model = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)

client = chromadb.PersistentClient(path="./vektor_arsivi")

try:
    client.delete_collection(name="law_articles")
except:
    pass

collection = client.create_collection(
    name="law_articles", 
    embedding_function=embedding_model)

_ids = [f"madde_{i}" for i in range(len(all_law_packets))]
collection.add(documents=all_law_packets, ids=_ids)

print("\n Tüm kitaplar başarıyla işlendi!")
