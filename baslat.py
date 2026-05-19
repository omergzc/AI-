import sys
import subprocess

print("🚀 LAW-SENSE Web Arayüzü Başlatılıyor...")
# Python'a kendi kendini ve Streamlit'i bulmasını emrediyoruz!
subprocess.run([sys.executable, "-m", "streamlit", "run", "web_arayuzu.py"])