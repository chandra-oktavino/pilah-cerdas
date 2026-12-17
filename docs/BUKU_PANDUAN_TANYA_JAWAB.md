# Panduan Singkat Tanya-Jawab Individu (Bobot 15 Poin)

Siapkan pemahaman untuk pertanyaan umum dosen saat demo 10 menit:

1. **Mengapa memakai Transfer Learning (MobileNetV2) daripada CNN buatan sendiri?**
   Dataset hanya 2.527 citra. Jika melatih CNN dari nol, model mudah *overfitting* dan butuh epoch/GPU besar. MobileNetV2 sudah terlatih pada ImageNet sehingga fitur visual dasar (tepi, tekstur, bentuk) langsung bisa dimanfaatkan, dan ukurannya ringan untuk *deployment* web CPU.

2. **Kenapa dataset dibagi menjadi 3 (Train, Validation, Test) dan secara *stratified*?**
   - *Train (70%)*: untuk mempelajari bobot model.
   - *Validation (15%)*: untuk memantau *overfitting* dan memilih *checkpoint*/hyperparameter terbaik saat training.
   - *Test (15%)*: data yang benar-benar belum pernah dilihat untuk mengukur performa akhir secara jujur.
   - *Stratified*: memastikan kelas minoritas (`trash`, hanya 137 gambar) tetap punya proporsi yang sama di ketiga subset.

3. **Apa fungsi `class_weight='balanced'` di proyek ini?**
   Karena `paper` punya 594 gambar sementara `trash` hanya 137 gambar (*imbalanced*), tanpa bobot kelas model cenderung bias menebak kelas mayoritas. Dengan `class_weight`, kesalahan pada kelas minoritas diberi penalti lebih besar.

4. **Mengapa augmentasi hanya dilakukan pada *training set*?**
   Augmentasi bertujuan memperkaya variasi data latih agar model tidak menghafal gambar. Data *validation* dan *test* harus tetap berupa gambar asli agar evaluasi mencerminkan kondisi nyata.

5. **Bagaimana cara membaca *overfitting* vs *underfitting* pada kurva?**
   - *Overfitting*: `train_accuracy` sangat tinggi tetapi `val_accuracy` stagnan/turun dan `val_loss` naik menjauh dari `train_loss`. Solusi: `Dropout`, augmentasi, *EarlyStopping*, dan bobot *fine-tuning*.
   - *Underfitting*: `train_accuracy` dan `val_accuracy` sama-sama rendah. Solusi: tambah epoch, buka lebih banyak layer saat *fine-tuning*, atau sesuaikan *learning rate*.

6. **Apa beda Precision dan Recall pada studi kasus sampah?**
   - *Precision*: seberapa akurat tebakan model saat berkata sebuah objek adalah misal "Plastik".
   - *Recall*: seberapa lengkap model berhasil menangkap seluruh sampah "Trash/Residu" asli tanpa lolos dianggap daur ulang.
