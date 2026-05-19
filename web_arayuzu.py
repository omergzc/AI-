import streamlit as st
import chromadb
import ollama
from chromadb.utils import embedding_functions

# =========================================================
# 🎨 1. SAYFA TASARIMI VE AYARLARI
# =========================================================
# Sayfa sekmesi adını ve ikonunu belirliyoruz
st.set_page_config(page_title="LAW-SENSE Asistanı", page_icon="⚖️", layout="centered")

st.title("🏛️ LAW-SENSE Yapay Zeka Hukuk Asistanı")
st.divider()

# =========================================================
# 🗄️ 2. MOTOR BAĞLANTISI (Önbelleğe Alınmış)
# =========================================================
# Web siteleri her tıklamada kodu baştan okur. 
# Veritabanının sürekli baştan bağlanıp çökmemesi için "@st.cache_resource" hilesini (önbellek) kullanıyoruz.
@st.cache_resource
def veritabanina_baglan():
    cevirmen = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    istemci = chromadb.PersistentClient(path="./vektor_arsivi")
    koleksiyon = istemci.get_collection(name="law_articles", embedding_function=cevirmen)
    return koleksiyon

koleksiyon = veritabanina_baglan()

# =========================================================
# 🧠 3. SOHBET GEÇMİŞİ (HAFIZA)
# =========================================================
# Kullanıcı sayfayı yenilediğinde eski mesajların silinmemesi için bir hafıza listesi oluşturuyoruz
if "mesajlar" not in st.session_state:
    st.session_state.mesajlar = []

# Hafızadaki eski mesajları ekrana ChatGPT gibi baloncuklar halinde çizdiriyoruz
for mesaj in st.session_state.mesajlar:
    with st.chat_message(mesaj["rol"]):
        st.markdown(mesaj["icerik"])

# =========================================================
# 💬 4. SOHBET MOTORU VE QWEN BAĞLANTISI
# =========================================================
# Ekranın en altına şık bir yazı yazma kutusu ekliyoruz
soru = st.chat_input("Hukuki sorunuzu buraya yazın (Örn: Kiracımı nasıl çıkarırım?)...")

if soru:
    # 1. Vatandaşın sorusunu ekrana yazdır ve hafızaya kaydet
    st.session_state.mesajlar.append({"rol": "user", "icerik": soru})
    with st.chat_message("user"):
        st.markdown(soru)

    # 2. Asistanın cevap alanı (Cevap gelirken bekleme animasyonu için)
    with st.chat_message("assistant"):
        cevap_alani = st.empty()
        cevap_alani.markdown("🔍 *Kütüphane taranıyor ve Qwen kanunları inceliyor...*")

        # 3. Arka Planda Semantik Arama (ChromaDB)
        cevaplar = koleksiyon.query(query_texts=[soru], n_results=1)
        bulunan_maddeler = "\n\n".join(cevaplar["documents"][0]) if cevaplar["documents"][0] else ""

        # 4. Demir Yumruk Promptu
        sistem_komutu = f"""Sen uzman ve ciddi bir Türk Hukuk Asistanısın.
Sana aşağıda 'Kanun Maddeleri' verilmiştir. 

KESİN KURALLAR:
1. Vatandaşın sorusunun cevabı KANUN MADDELERİ İÇİNDE YOKSA kendi mantığınla cevap uydurma!
2. Cevap metinde yoksa SADECE şunu söyle: "Üzgünüm, kanun arşivimde bu sorunun net bir cevabı bulunmamaktadır."
3. İnternetteki diğer hukuki bilgileri ASLA kullanma. Karşılama ve selamlama yapma.
4. Sadece sana verdiğim metindeki maddelere dayanarak resmi dille net bir cevap ver.

--- KANUN MADDELERİ ---
{bulunan_maddeler}
-----------------------
Vatandaşın Sorusu: {soru}"""

        # 5. Qwen'i Çağır (Stream=True ile Harf Harf Yazdırma Efekti)
        try:
            akis = ollama.chat(
                model='qwen2.5:3b',
                messages=[{'role': 'user', 'content': sistem_komutu}],
                stream=True # İŞTE SİHİR BURADA: ChatGPT gibi harf harf dökülmesini sağlar!
            )
            
            tam_cevap = ""
            for parca in akis:
                tam_cevap += parca['message']['content']
                cevap_alani.markdown(tam_cevap + "▌") # Yanıp sönen imleç efekti
            
            cevap_alani.markdown(tam_cevap) # Yazı bitince imleci kaldır
            
            # Asistanın nihai cevabını hafızaya kaydet
            st.session_state.mesajlar.append({"rol": "assistant", "icerik": tam_cevap})

        except Exception as e:
            cevap_alani.error(f"❌ Qwen'e bağlanırken hata oluştu. Ollama açık mı? Detay: {e}")