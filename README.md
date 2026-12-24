# 💎 Diamond Price Prediction (Elmas Fiyatı Tahmini)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-diamond-price-prediction.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Diamond_Price_Prediction)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-green)

Elmasların fiziksel ölçüleri (`x`, `y`, `z`, `depth`, `table`), karat ağırlığı (`carat`) ve 4C kalite standartları (`cut`, `color`, `clarity`) kullanılarak piyasa değerini (USD) tahmin eden uçtan uca Makine Öğrenmesi ve Derin Öğrenme projesidir.

🔗 **Canlı Uygulama (Live Demo):** [https://anil-diamond-price-prediction.streamlit.app/](https://anil-diamond-price-prediction.streamlit.app/)

---

## 📌 Proje Özeti ve Özellik Mühendisliği (Feature Engineering)

Veri seti üzerinde model başarısını artırmak ve çarpıklığı gidermek amacıyla kapsamlı ön işleme adımları uygulanmıştır:

- **Hedef Değişken Dönüşümü:** Fiyat dağılımındaki sağa çarpıklığı dengelemek için eğitim aşamasında logaritmik dönüşüm ($\ln(y)$) uygulanmış, tahmin aşamasında üstel dönüşüm ($\exp(\hat{y})$) ile gerçek USD değerine geri çevrilmiştir.
- **Türetilmiş Özellikler:**
  - `volume`: Elmasın yaklaşık hacmi ($x \times y \times z$)
  - `xy_ratio`: Uzunluk / Genişlik simetri oranı ($x / y$)
  - `depth_table_ratio`: Derinlik / Tabla genişliği oranı
  - `density_ratio`: Karat başına düşen hacim yoğunluğu ($\text{carat} / \text{volume}$)
  - `quality_score`: Kesim, renk ve berraklık sınıflarının sıralı (ordinal) çarpım skoru
  - `carat_group`: Karat büyüklüğüne göre kategorik segmentasyon

---

## 🤖 Kullanılan Modeller (11 Farklı Model)

Uygulama içerisinde kullanıcıların anlık olarak seçip karşılaştırabileceği **10 Geleneksel Makine Öğrenmesi** modeli ve **1 Derin Öğrenme (Yapay Sinir Ağı - ANN)** modeli eğitilmiştir:

1. **XGBRegressor**
2. **Random Forest Regressor**
3. **Gradient Boosting Regressor**
4. **Extra Tree Regressor**
5. **Decision Tree Regressor**
6. **K-Neighbors Regressor (KNN)**
7. **Linear Regression**
8. **Ridge Regression**
9. **Lasso Regression**
10. **ElasticNet**
11. **Deep Learning (Keras / TensorFlow ANN)**

> **Mimari Notu:** Eğitilen tüm modeller ve `StandardScaler` nesnesi boyut optimizasyonu ve bulut entegrasyonu amacıyla **Hugging Face Model Hub** üzerinde barındırılmakta, Streamlit uygulaması tarafından `huggingface_hub` aracılığıyla dinamik olarak çekilmektedir.

---

## 📂 Depo Yapısı

```text
├── Diamond_Price_Prediction_Regression_Project_Solution.ipynb  # Veri analizi, FE ve model eğitimi
├── app.py                                             # Streamlit web uygulaması
├── requirements.txt                                   # Gerekli Python kütüphaneleri
└── README.md                                          # Proje dokümantasyonu
```

---

## 🚀 Yerel Kurulum (Local Setup)

Projeyi kendi bilgisayarınızda çalıştırmak için:

```bash
git clone https://github.com/ANIL08BY/Diamond_Price_Prediction_Regression_Project.git
cd Diamond_Price_Prediction_Regression_Project
pip install -r requirements.txt
streamlit run app.py
```
