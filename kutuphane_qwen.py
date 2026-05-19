import chromadb
import ollama
from chromadb.utils import embedding_functions



# 1. VERİTABANINA HIZLICA BAĞLAN (Kayıt işlemi yok, sadece okuma)
embedding_model = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)

client = chromadb.PersistentClient(path="./vektor_arsivi")
collection = client.get_collection(
    name="law_articles",
    embedding_function=embedding_model
)

#                  SOHBET DÖNGÜSÜ
while True:
    question = input("👤 SİZ: ")
    
    
    if question.lower() in ['q', 'çıkış', 'exit', 'kapat']:
        break

    if not question.strip():
        continue 
        
    answers = collection.query(
        query_texts=[question],
        n_results=5 
    )
    
    if not answers["documents"][0]:
        print("   Veritabanında hiçbir sonuç bulunamadı. Veritabanına yükleme yapmayı unutmuş olabilirsin ?\n")
        continue

    law_articles = "\n\n".join(answers["documents"][0])

    system_command = f"""Sen uzman ve ciddi bir Türk Hukuk Asistanısın.
Sana aşağıda 'Kanun Maddeleri' verilmiştir. 

KESİN KURALLAR:
1. Vatandaşın sorusunun cevabı aşağıdaki KANUN MADDELERİ İÇİNDE YOKSA, kesinlikle kendi mantığınla cevap uydurma!
2. Eğer cevap metinlerde yoksa SADECE şunu söyle ve başka hiçbir kelime ekleme: "Üzgünüm, mevcut kanun arşivimde bu sorunun net bir cevabı bulunmamaktadır."
3. İnternetteki bilgileri ASLA kullanma. Karşılama, selamlama veya gereksiz sohbet yapma.
4. Sadece sana verdiğim metindeki maddelere dayanarak net bir cevap ver.

--- KANUN MADDELERİ ---
    {law_articles}
-----------------------

Vatandaşın Sorusu: {question}
"""

    
    try:
        response = ollama.chat(
            model='qwen2.5:3b', 
            messages=[{'role': 'user', 'content': system_command}]
        )
        print("-" * 50)
        print("🏛️ LAW-SENSE:", response['message']['content'])
        print("-" * 50 + "\n")
        
    except Exception as e:
        print(f"\n❌ Qwen'e bağlanırken hata oluştu. Ollama açık mı?\nDetay: {e}\n")
