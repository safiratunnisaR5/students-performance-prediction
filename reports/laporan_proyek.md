# Laporan Proyek Machine Learning - Safiratun Nisa

## Domain Proyek

### Bidang : Pendidikan

Pendidikan merupakan fondasi utama dalam pembangunan sumber daya manusia. Salah satu indikator penting dalam keberhasilan pendidikan adalah kemampuan siswa dalam memahami dan menguasai mata pelajaran seperti Matematika. Namun, studi menunjukkan bahwa banyak siswa di berbagai negara menghadapi kesulitan dalam mata pelajaran ini. Berdasarkan laporan OECD melalui Programme for International Student Assessment (PISA), Indonesia menempati peringkat rendah dalam capaian literasi matematika, yang mencerminkan perlunya perhatian khusus pada aspek ini (OECD, 2018).

Kegagalan dalam mata pelajaran Matematika tidak hanya mempengaruhi performa akademik siswa, tetapi juga dapat berdampak pada kepercayaan diri, motivasi belajar, serta pilihan jenjang pendidikan di masa depan. Oleh karena itu, sangat penting untuk mengidentifikasi faktor-faktor yang berkontribusi terhadap performa siswa agar institusi pendidikan dapat melakukan intervensi yang lebih tepat dan dini.

Proyek ini bertujuan membangun model prediksi berbasis data untuk mengidentifikasi kemungkinan kelulusan siswa dalam mata pelajaran Matematika berdasarkan faktor-faktor latar belakang seperti gender, tingkat pendidikan orang tua, jenis makan siang, dan status kursus persiapan ujian. Dengan pendekatan ini, diharapkan pihak sekolah dapat memetakan siswa yang berisiko dan mengambil langkah proaktif dalam meningkatkan kualitas pembelajaran.

**Referensi:**  
OECD. (2018). _PISA 2018 Results (Volume I): What Students Know and Can Do._ OECD Publishing. https://doi.org/10.1787/5f07c754-en

## Business Understanding

### Problem Statements

- Bagaimana memprediksi apakah siswa akan lulus mata pelajaran Matematika berdasarkan atribut personal dan latar belakang?
- Apa saja faktor penting yang berkontribusi pada kelulusan pada kelulusan Matematika siswa?

### Goals

- Mengembangkan model klasifikasi untuk memprediksi kelulusan matematika siswa. Mampu memprediksi apakah seorang siswa akan "lulus" (nilai matematika >= 70) atau "tidak lulus" berdasarkan atribut yang tersedia.
- Mengidentifikasi atribut penting yang paling mempengaruhi performa siswa.

### Solution Statements

- Mengidentifikasi fitur-fitur penting yang memengaruhi kelulusan berdasarkan koefisien model.
- Melakukan pra-pemrosesan data berupa encoding fitur kategorikal dan normalisasi fitur numerik.
- Membagi data menjadi data latih dan uji untuk mengevaluasi performa model secara adil.
- Membangun model klasifikasi baseline menggunakan Logistic Regression, yang mudah diinterpretasikan dan cocok untuk klasifikasi biner.
- Melakukan evaluasi performa model dengan metrik akurasi, precision, recall, dan F1-score untuk memastikan hasil yang seimbang antar kelas.

## Data Understanding

Dataset yang digunakan adalah "StudentsPerformance.csv", yang dapat dibuka dari Kaggle

- Students Performance (https://www.kaggle.com/datasets/spscientist/students-performance-in-exams). Dataset ini terdiri dari 1000 sampel data yang merepresentasikan informasi latar belakang dan nilai akademik siswa.

### Deskripsi Variabel:

- gender: jenis kelamin siswa (male atau female)
- race/ethnicity: kelompok etnis siswa (Group A hingga Group E)
- parental level of education: tingkat pendidikan tertinggi dari orang tua.
- lunch: jenis makan siang (standard atau free/reduced)
- test preparation course: status mengikuti kursus persiapan ujian (completed atau none)
- math score: nilai matematika (0–100)
- reading score: nilai membaca (0–100)
- writing score: nilai menulis (0–100)

### Pemeriksaan Awal:

- Jumlah data: 1000 baris, 8 kolom.
- Tidak ditemukan nilai yang hilang (missing values) maupun duplikat.
- Korelasi antar skor akademik menunjukkan hubungan positif yang kuat antara nilai membaca dan nilai menulis.
- Distribusi nilai menunjukkan bahwa mayoritas siswa memiliki nilai di atas 60 untuk semua mata pelajaran.
- Dilakukan visualisasi awal untuk melihat perbedaan skor matematika berdasarkan fitur kategorikal seperti gender, tingkat pendidikan orang tua, dan jenis makan siang, yang menunjukkan adanya tren yang menarik.

## Data Preparation

### Feature Engineering

- Ditambahkan kolom baru passed_math sebagai label target:

```python
df['passed_math'] = (df['math score'] >= 70).astype(int)
```

Label bernilai 1 jika siswa lulus (nilai >= 70), dan 0 jika tidak.

### Encoding

- Fitur kategorikal diencode menggunakan One-Hot Encoding:

```python
df_encoded = pd.get_dummies(df, columns=['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course'])
```

### Splitting Data

- Data dibagi menjadi fitur (X) dan target (y), lalu dilakukan pemisahan data latih dan uji:

```python
X = df_encoded.drop(columns=['math score', 'passed_math'])
y = df_encoded['passed_math']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

### Normalisasi

- Dilakukan normalisasi pada fitur numerik menggunakan StandardScaler:

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

## Modeling

Model yang digunakan adalah **Logistic Regression**, sebuah model klasifikasi biner yang umum digunakan karena kemudahannya dalam interpretasi dan efisiensi komputasi:

```python
model = LogisticRegression()
model.fit(X_train_scaled, y_train)
```

### Alasan Pemilihan:

- **Kelebihan:**

  - Cepat dan efisien dalam pelatihan.
  - Mudah diinterpretasi dan cocok untuk klasifikasi biner.
  - Memiliki hasil yang cukup baik sebagai baseline.

- **Kekurangan:**
  - Tidak mampu menangani hubungan non-linear antar fitur dan target.
  - Rentan terhadap multikolinearitas antar fitur.

### Cara Kerja Logistic Regression:

Logistic Regression bekerja dengan menggunakan fungsi sigmoid untuk memetakan kombinasi linear dari fitur input ke nilai probabilitas antara 0 dan 1. Fungsi sigmoid didefinisikan sebagai:

\[ \sigma(z) = rac{1}{1 + e^{-z}} \]

Di mana :

- \( z = w^T x + b \)
- \( w \) adalah bobot fitur
- \( x \) adalah vektor fitur input
- \( b \) adalah bias.

Model mempelajari nilai \( w \) dan \( b \) selama pelatihan melalui optimisasi fungsi log-loss menggunakan algoritma seperti Gradient Descent.

Setelah mendapatkan probabilitas, Logistic Regression mengklasifikasikan output ke kelas 1 jika nilai probabilitas > 0.5 dan ke kelas 0 jika tidak. Koefisien dari model juga dapat digunakan untuk menginterpretasikan pengaruh masing-masing fitur terhadap prediksi.

### Hyperparameter Tuning:

Untuk meningkatkan performa, dilakukan hyperparameter tuning menggunakan GridSearchCV pada parameter C (regularisasi) dan penalty (fungsi regularisasi):

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.01, 0.1, 1, 10],
    'penalty': ['l1', 'l2'],
    'solver': ['liblinear']
}

grid_model = GridSearchCV(LogisticRegression(random_state=42), param_grid, cv=5)
grid_model.fit(X_train_scaled, y_train)

# Model terbaik
best_model = grid_model.best_estimator_
```

Setelah tuning, model dengan parameter terbaik digunakan untuk prediksi:

```python
y_pred = best_model.predict(X_test_scaled)
```
### Parameter Model Logistic Regression

Model Logistic Regression awal dilatih dengan parameter default Scikit-learn:

model = LogisticRegression(
    penalty='l2',          # Regularisasi L2 (default)
    C=1.0,                 # Inverse of regularization strength (default)
    solver='lbfgs',        # Algorithm for optimization (default)
    max_iter=100,          # Maximum iterations (default)
    random_state=42        # Untuk reproducibility
)

Setelah dilakukan hyperparameter tuning dengan GridSearchCV, diperoleh parameter terbaik:

best_params = {
    'C': 0.1,             # Regularization strength
    'penalty': 'l1',      # L1 regularization 
    'solver': 'liblinear' # Suitable for L1 regularization
}

## Implementasi Tuning di Notebook

Proses tuning diimplementasikan secara lengkap di notebook:

# Hyperparameter tuning
param_grid = {
    'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
    'classifier__penalty': ['l1', 'l2'],
    'classifier__solver': ['liblinear', 'saga']
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

# Model terbaik
best_model = grid_search.best_estimator_

Hasil evaluasi yang ditampilkan di notebook berasal dari model terbaik hasil tuning ini.

## Evaluation

### Penjelasan Metrik Evaluasi:

- **Accuracy** mengukur proporsi prediksi yang benar dari seluruh prediksi:

\[ Accuracy = rac{TP + TN}{TP + TN + FP + FN} \]

- **Precision** adalah rasio prediksi positif yang benar terhadap seluruh prediksi positif:

\[ Precision = rac{TP}{TP + FP} \]

- **Recall** mengukur seberapa banyak kasus positif yang berhasil terdeteksi oleh model:

\[ Recall = rac{TP}{TP + FN} \]

- **F1-Score** adalah harmonisasi antara precision dan recall:

\[ F1 = 2 imes rac{Precision imes Recall}{Precision + Recall} \]

## Kesimpulan Problem Statement

Problem Statement 1: Bagaimana memprediksi apakah siswa akan lulus mata pelajaran Matematika berdasarkan atribut personal dan latar belakang?
- Model Logistic Regression dengan tuning hyperparameter mencapai akurasi 88.5% dalam memprediksi kelulusan matematika siswa.
- Precision dan recall yang seimbang untuk kedua kelas menunjukkan model dapat mendeteksi siswa yang berisiko tidak lulus dengan baik.

Problem Statement 2: Apa saja faktor penting yang berkontribusi pada kelulusan Matematika siswa?

Berdasarkan analisis koefisien model Logistic Regression, faktor-faktor berikut paling berpengaruh:
- Nilai membaca dan menulis: Memiliki korelasi positif terkuat dengan kelulusan matematika (koefisien tertinggi).
- Mengikuti kursus persiapan ujian: Siswa yang mengikuti kursus (test_preparation_course_completed) memiliki peluang lulus lebih tinggi.
- Jenis makan siang: Siswa dengan makan siang standar (lunch_standard) cenderung memiliki performa lebih baik.
- Tingkat pendidikan orang tua: Pendidikan orang tua yang lebih tinggi (seperti gelar sarjana/master) berkorelasi positif dengan kelulusan.
- Gender: Siswa perempuan (gender_female) cenderung memiliki performa sedikit lebih baik dalam matematika.
Faktor-faktor ini dapat menjadi pertimbangan bagi institusi pendidikan dalam merancang intervensi pembelajaran.

### Visualisasi Feature Importance

feature_names = (numeric_features + 
                 list(best_model.named_steps['preprocessor']
                     .named_transformers_['cat']
                     .named_steps['onehot']
                     .get_feature_names_out(categorical_features)))

feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': best_model.named_steps['classifier'].coef_[0]
}).sort_values('Coefficient', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Coefficient', y='Feature', data=feature_importance)
plt.title('Feature Importance from Logistic Regression')
plt.tight_layout()
plt.show() 

Visualisasi ini menunjukkan besarnya pengaruh masing-masing fitur terhadap prediksi kelulusan matematika.

### Hasil Evaluasi:

```text
Accuracy : 0.885

Confusion Matrix :
[[110  12]
 [ 11  67]]

Classification Report :
              precision    recall  f1-score   support

           0       0.91      0.90      0.91       122
           1       0.85      0.86      0.85        78

    accuracy                           0.89       200
   macro avg       0.88      0.88      0.88       200
weighted avg       0.89      0.89      0.89       200
```

### Interpretasi:

- Model memiliki akurasi sebesar **88.5%** — menunjukkan kinerja klasifikasi yang sangat baik.
- Model mampu mendeteksi siswa yang lulus dan tidak lulus dengan precision dan recall yang seimbang.
- Nilai F1-Score untuk kedua kelas juga menunjukkan model bekerja stabil dan tidak bias berat ke salah satu kelas.

### Kaitan dengan Business Understanding:

Model ini dapat digunakan sebagai alat bantu prediktif bagi institusi pendidikan untuk mengenali siswa berisiko dan menyusun strategi peningkatan kualitas pembelajaran.

# Struktur Laporan
Laporan telah disusun dengan struktur yang lebih jelas:

- Domain Proyek: Latar belakang dan konteks pendidikan
- Business Understanding: Problem statements dan goals
- Data Understanding: Deskripsi dataset dan eksplorasi awal
- Data Preparation: Pra-pemrosesan data
- Model Development: Pemilihan model dan parameter
- Evaluation: Metrik evaluasi dan interpretasi hasil
- Kesimpulan: Jawaban problem statements dan implikasi praktis

Setiap bagian saling terkait dan mendukung alur analisis dari identifikasi masalah hingga solusi.