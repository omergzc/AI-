import os
from pypdf import PdfReader
import chromadb
import ollama
from chromadb.utils import embedding_functions # normal chromadb ingilizceye yönelik olduğu için chromadb multilingual versiyona geçiyoruz.

# =========================================================
# ⚙️ MODÜL 1: ANLAMLI METİN PARÇALAMA MOTORU (CHUNKER)
# =========================================================
def metni_anlamli_parcala(saf_metin, hedef_boyut=800):
    """Uzun metinleri, cümle bütünlüğünü bozmadan paketlere ayırır."""
    parcalar = []
    mevcut_parca = ""
    
    # Metni ütüle ve cümlelere ayır
    temiz_metin = " ".join(saf_metin.split())
    cumleler = temiz_metin.split(". ")

    for cumle in cumleler:
        cumle = cumle.strip()
        if not cumle: 
            continue
            
        if not cumle.endswith("."):
            cumle += "."

        # Sınır kontrolü yapıp paketliyoruz
        if len(mevcut_parca) + len(cumle) < hedef_boyut:
            mevcut_parca += cumle + " "
        else:
            parcalar.append(mevcut_parca.strip())
            mevcut_parca = cumle + " "
            
    if mevcut_parca:
        parcalar.append(mevcut_parca.strip())
        
    return parcalar

# =========================================================
# 🚀 ANA SİSTEM: LAW-SENSE BAŞLATICI
# =========================================================
def main():
    print("\n" + "="*50)
    print("🏛️ LAW-SENSE YAPAY ZEKA ASİSTANI BAŞLATILIYOR...")
    print("="*50 + "\n")

    PDF_KLASORU = "./Kitaplik_pdf"
    tum_hukuk_paketleri = []

    # ---------------------------------------------------------
    # AŞAMA 1 VE 2: GÖZLER (OKUMA) VE İŞLEME (CHUNKING)
    # ---------------------------------------------------------
    print("📂 AŞAMA 1 & 2: Kütüphane Taranıyor...")
    
    # Klasör yoksa hata vermemesi için oluşturuyoruz
    if not os.path.exists(PDF_KLASORU):
        os.makedirs(PDF_KLASORU)
        print(f"⚠️ {PDF_KLASORU} klasörü yoktu, oluşturuldu. Lütfen içine PDF ekleyip tekrar çalıştırın.")
        return

    pdf_bulundu = False
    for dosya_adi in os.listdir(PDF_KLASORU):
        if dosya_adi.endswith(".pdf"):
            pdf_bulundu = True
            yol = os.path.join(PDF_KLASORU, dosya_adi)
            print(f"   📖 Okunuyor: {dosya_adi}")
            
            okuyucu = PdfReader(yol)
            tum_kitap_metni = ""
            
            # Sayfaları birleştir
            for sayfa in okuyucu.pages:
                metin = sayfa.extract_text()
                if metin:
                    tum_kitap_metni += metin + " "
            
            # Dev metni parçala ve ana listeye ekle
            paketler = metni_anlamli_parcala(tum_kitap_metni, hedef_boyut=800)
            tum_hukuk_paketleri.extend(paketler)
            
    if not pdf_bulundu:
        print(f"⚠️ {PDF_KLASORU} klasöründe hiç PDF bulunamadı!")
        return

    print(f"   ✅ Kütüphane okundu! Toplam {len(tum_hukuk_paketleri)} adet bilgi paketi oluşturuldu.\n")


    # ---------------------------------------------------------
    # AŞAMA 3: HAFIZA (CHROMADB VEKTÖR UZAYI)
    # ---------------------------------------------------------
    print("🗄️ AŞAMA 3: Vektör Veritabanı Hazırlanıyor...")
    
    # İŞTE YENİ TÜRKÇE DOSTU ÇEVİRMENİMİZ!
    cok_dilli_cevirmen = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    
    istemci = chromadb.PersistentClient(path="./vektor_arsivi")
    # Koleksiyona "Sen bu çevirmeni kullanacaksın" diyoruz:
    koleksiyon = istemci.get_or_create_collection(
        name="hukuk_maddeleri", 
        embedding_function=cok_dilli_cevirmen
    )


    # # ---------------------------------------------------------
    # # AŞAMA 3: HAFIZA (CHROMADB VEKTÖR UZAYI)
    # # ---------------------------------------------------------
    # print("🗄️ AŞAMA 3: Vektör Veritabanı Hazırlanıyor...")
    # # AŞAMA 3'ÜN İÇİ ŞÖYLE OLMALI:
    # istemci = chromadb.PersistentClient(path="./vektor_arsivi")
    # koleksiyon = istemci.get_or_create_collection(name="hukuk_maddeleri")
    
     # Veritabanında zaten veri varsa tekrar kaydetmemek için akıllı kontrol
    mevcut_kayit_sayisi = koleksiyon.count()
    
    if mevcut_kayit_sayisi == 0:
            print("   ⏳ Veriler ilk kez uzaya (vektörlere) dönüştürülüyor. Bu biraz sürebilir...")
            idler = [f"madde_{i}" for i in range(len(tum_hukuk_paketleri))]
            koleksiyon.add(documents=tum_hukuk_paketleri, ids=idler)
            print("   ✅ Veriler hafızaya kalıcı olarak kazındı!")
    else:
         print(f"   ℹ️ Hafızada zaten {mevcut_kayit_sayisi} adet kanun maddesi var, yeniden yazmaya gerek yok.\n")

    # ---------------------------------------------------------
    # AŞAMA 4: BEYİN (QWEN İLE VATANDAŞ SOHBETİ)
    # ---------------------------------------------------------
    print("🧠 AŞAMA 4: Yapay Zeka (Qwen) Devrede...\n")
    
    # 1. VATANDAŞIN SAF SORUSU
    soru = "Kiracı tahliye davası hangi şartlarda açılır ve fesih bildirim süreleri nelerdir?"
    print(f"👤 VATANDAŞ: {soru}")
    
    # 2. DİREKT SEMANTİK ARAMA (n_results = 1'e düşürüldü)
    print("   🔍 Kütüphanedeki en uygun kanun aranıyor...")
    cevaplar = koleksiyon.query(
        query_texts=[soru],
        n_results=5  
    )
    bulunan_maddeler = "\n\n".join(cevaplar["documents"][0])

    # --- RÖNTGEN CİHAZI BAŞLANGIÇ ---
    print("\n" + "-"*30)
    print("🕵️‍♂️ X-RAY: QWEN'İN ÖNÜNE KONAN BELGELER")
    for i, (belge, mesafe) in enumerate(zip(cevaplar["documents"][0], cevaplar["distances"][0])):
        print(f"\n📄 Belge {i+1} (Uzaklık Skoru: {mesafe:.2f}):")
        print(f"\"{belge}\"")
    print("-" * 30 + "\n")
    # --- RÖNTGEN CİHAZI BİTİŞ ---
    
    # 2. Qwen için Sıkı Yönetim Promptu (Visual Prompting)
    sistem_komutu = f"""Sen uzman ve ciddi bir Türk Hukuk Asistanısın.
Sana aşağıda 'Kanun Maddeleri' verilmiştir. 

KESİN KURALLAR:
1. Vatandaşın sorusunun cevabı aşağıdaki KANUN MADDELERİ İÇİNDE YOKSA, kesinlikle kendi mantığınla cevap uydurma!
2. Eğer cevap metinlerde yoksa SADECE şunu söyle ve başka hiçbir kelime ekleme: "Üzgünüm, mevcut kanun arşivimde bu sorunun net bir cevabı bulunmamaktadır."
3. İnternetteki bilgileri ASLA kullanma. Karşılama, selamlama veya gereksiz sohbet yapma.
4. Sadece sana verdiğim metindeki maddelere dayanarak net bir cevap ver.

--- KANUN MADDELERİ ---
    {bulunan_maddeler}
-----------------------

Vatandaşın Sorusu: {soru}
"""
    # 3. Ollama ile Qwen'i çalıştırıyoruz
    print("   ⏳ Qwen yanıtı hazırlıyor...\n")
    try:
        yanit = ollama.chat(
            model='qwen2.5:3b', 
            messages=[{'role': 'user', 'content': sistem_komutu}]
        )
        
        print("=" * 50)
        print("🏛️ LAW-SENSE YANITI:")
        print("=" * 50)
        print(yanit['message']['content'])
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ Qwen'e bağlanırken hata oluştu. Ollama'nın arka planda açık olduğundan emin olun!\nDetay: {e}")

# Kodu direkt çalıştırdığımızda main() fonksiyonunu tetikliyoruz
if __name__ == "__main__":
    main()