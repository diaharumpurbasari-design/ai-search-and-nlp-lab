# sentiment_analysis_mnb_fixed.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
import re

# ===============================================
# 1. DATASET DUMMY (TERINSPIRASI DARI 10 JURNAL ANDA)
# ===============================================

# Data ini mencakup topik dari jurnal Anda: KIPK, US Airline, Unilever, Kemenkes, Ruangguru, Persija.
data = {
    'text': [
        # Positif (Label 1)
        "Alhamdulillah beasiswa KIPK sangat membantu saya kuliah, sangat bersyukur.",
        "Clash of Champions Ruangguru sangat seru dan keren banget, edukatif!",
        "Pelayanannya bagus sekali, maskapai US Airline ini terbaik.",
        "Kemenkes RI sudah bekerja keras selama pandemi, hasilnya baik dan patut diacungi jempol.",
        "Persija mainnya semangat dan luar biasa, semoga juara! Terbaik!",
        # Negatif (Label 0)
        "Sangat kecewa dengan layanan KIPK, tidak tepat sasaran dan banyak yang hedon.",
        "Unilever boikot produk mereka, sentimen negatif memuncak di Twitter.",
        "Penerbangan ini ditunda 6 jam! Pelayanannya buruk sekali dan mengecewakan.",
        "Format Clash of Champions kurang menarik, durasinya terlalu singkat.",
        "Harus ada evaluasi di tim Persija, performa pemain sangat jelek.",
    ],
    # 1 = Positif, 0 = Negatif
    'label': [1, 1, 1, 1, 1, 0, 0, 0, 0, 0] 
}

df = pd.DataFrame(data)

# ===============================================
# 2. FUNGSI PRA-PEMROSESAN SEDERHANA (Perbaikan SyntaxError ada di sini)
# ===============================================

def preprocess_text(text):
    # Case Folding (Mengubah semua ke huruf kecil)
    text = text.lower()
    # Cleaning Text (Menghapus tanda baca, angka, karakter non-alfanumerik)
    # Regex hanya mempertahankan huruf a-z dan spasi
    text = re.sub(r'[^a-z\s]', '', text) 
    # Menghilangkan spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['cleaned_text'] = df['text'].apply(preprocess_text)

print("--- Data Setelah Pra-pemrosesan Sederhana ---")
print(df[['text', 'cleaned_text', 'label']].head())
print("-" * 50)

# ===============================================
# 3. PEMBAGIAN DATA DAN EKSTRAKSI FITUR (TF-IDF)
# ===============================================

X = df['cleaned_text']
y = df['label']

# Split data: 80% Training (Latih), 20% Testing (Uji)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Inisialisasi TF-IDF Vectorizer
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

# Fit dan Transform pada data training
X_train_vectorized = vectorizer.fit_transform(X_train)

# Transform pada data testing
X_test_vectorized = vectorizer.transform(X_test)

print(f"Data Training: {X_train_vectorized.shape[0]} sampel")
print(f"Data Testing: {X_test_vectorized.shape[0]} sampel")
print("-" * 50)

# ===============================================
# 4. KLASIFIKASI MENGGUNAKAN MULTINOMIAL NAIVE BAYES
# ===============================================

# Inisialisasi Model Multinomial Naive Bayes (MNB)
model_mnb = MultinomialNB(alpha=1.0)

# Melatih model (Fit)
model_mnb.fit(X_train_vectorized, y_train)

# Melakukan prediksi pada data uji
y_pred = model_mnb.predict(X_test_vectorized)

# ===============================================
# 5. EVALUASI HASIL
# ===============================================

print("--- HASIL EVALUASI MODEL MNB ---")

# Akurasi Keseluruhan
accuracy = accuracy_score(y_test, y_pred)
print(f"Akurasi: {accuracy:.4f} (Seperi Jurnal 2, 4, 6, 8)")

# Laporan Klasifikasi (Precision, Recall, F1-Score)
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred, target_names=['Negatif', 'Positif'], zero_division=0))

# Menampilkan prediksi hasil uji (Contoh)
print("-" * 50)
print("Contoh Hasil Prediksi pada Data Uji:")
test_results = pd.DataFrame({
    'Teks Asli': X_test,
    'Label Sebenarnya': y_test,
    'Prediksi Model': y_pred
})
test_results['Label Sebenarnya'] = test_results['Label Sebenarnya'].replace({1: 'Positif', 0: 'Negatif'})
test_results['Prediksi Model'] = test_results['Prediksi Model'].replace({1: 'Positif', 0: 'Negatif'})
print(test_results)