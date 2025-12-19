# UAS Kapita Selekta (Data Science Project)
Dikembangkan Oleh: Nicholas Vitto Adrianto - 2217051024
Proyek Aplikasi Prediksi Churning Customer (ChurnGuard)

## Business Understanding:
Perusahaan telekomunikasi Telco mengalami tingkat kehilangan pelanggan (churn rate) yang tinggi. Mengakuisisi pelanggan baru 5x lebih mahal daripada mempertahankan pelanggan lama. Perusahaan tidak tahu pelanggan mana yang berisiko pergi. Perusahaan ingin mengidentifikasi pelanggan yang memiliki probabilitas tinggi untuk berhenti berlangganan (churn) bulan depan, sehingga tim marketing dapat memberikan promo retensi khusus. Perusahaan juga ingin mencari tahu faktor apa yang menjadi penyebab utama churn customer rate mereka tinggi. Data historis pelanggan tersedia (demografi, penggunaan layanan, tagihan). Tim memiliki akses ke infrastruktur komputasi standar (Python/Jupyter). Perusahaan ingin membangun model Binary Classification (Churn vs Not Churn) dan men-deploy-nya sebagai website untuk inferensi.

## Data Understanding:
Dataset yang digunakan adalah Telco Customer Churn Dataset dari Kaggle.
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Dilakukan EDA pada link notebook Google Colab berikut:
https://colab.research.google.com/drive/1LTe9MkarryLh_A4h1B0f_ZBf3kDDEtuO?usp=sharing

## Data Preparation
Setelah memahami EDA, dilakukan tahapan preprocessing dengan cara melakukan encoding label untuk fitur kategorik, scaling untuk fitur numerik, penghapusan data kosong (null), pembagian dataset, dan oversampling untuk menyeimbangkan data.

## Modeling
Pemodelan klasifikasi menggunakan Random Forest Classifier.

## Evaluation
Evaluasi model menggunakan classification report dan confusion matrix, dengan akurasi 76%, precision 54%, recall 63%, F1-score 58%, dan ROC-AUC 80,93%

## Deployment
Deployment dilakukan secara lokal menggunakan framework Flask dari Python.