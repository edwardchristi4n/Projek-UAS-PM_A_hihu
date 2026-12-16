# Chatbot Penerjemah Jawa ⇄ Indonesia (Fine Tuning Qwen3 0.6B)

Projek UAS Pembelajaran Mendalam, Informatika UAJY, Gasal 2026/2027
**Kelompok:** Hihu | **Kelas:** A

| Anggota | NPM | Peran |
|---|---|---|
| Edward Christian Imanuel Tambunan | 240712822 | Menentukan topik, membuat rancangan model fine tuning, membuat notebook, dan rancangan eksperimen untuk fine tuning. |
| Samuel Viva Gracia | 240712828 | Membantu mengecek dan mereview model, serta membantu membuat code pdf |
| Viriya Anatta Djasawibawa | 240712836 | Mencari referensi dataset yang digunakan, serta membantu memeriksa kualitas data. |
| Rhiquelshen Charolim | 240712846 | Membantu hosting model di hugging face, serta membantu membuat code pdf |
| Andreas Dwitara Sidabariba | 240712850 | Membantu mengerjakan notebook dan mengerjakan rancangan eksperimen |

🔗 **Demo Streamlit:** https://projek-uas-pm-a-hihu.streamlit.app/
💻 **Repository:** https://github.com/edwardchristi4n/Projek-UAS-PM_A_hihu
🤗 **Model:** https://huggingface.co/gallienKrugger/qwen3-0.6b-jawa-indonesia
📄 **Dataset:** [`dataset/dataset_jawa_indonesia.json`](dataset/dataset_jawa_indonesia.json) (link raw: https://raw.githubusercontent.com/edwardchristi4n/Projek-UAS-PM_A_hihu/main/dataset/dataset_jawa_indonesia.json)

## Deskripsi

Chatbot ini menerjemahkan kalimat **bahasa Jawa ngoko** ke **bahasa Indonesia** dan sebaliknya. Model dasar
**Qwen3 0.6B Base** di fine tune dengan **LoRA** memakai data instruksi yang dibangun dari dua korpus paralel buatan penutur asli: **NusaX MT** (kalimat ulasan) dan
**NusaTranslation MT** (kalimat media sosial dan percakapan sehari-hari).
Selain menerjemahkan, model dilatih untuk:

1. Mengingat konteks percakapan sebelumnya (multi turn), misalnya "sekarang kembalikan ke bahasa asalnya".
2. Meminta klarifikasi ketika permintaan ambigu, misalnya "tolong terjemahkan" tanpa kalimat.
3. Menolak dengan sopan pertanyaan di luar cakupan, misalnya pertanyaan pengetahuan umum.
4. Mengenali arah terjemahan sendiri ketika pengguna tidak menyebutkannya.

## Struktur repository

```
Projek-UAS-PM_A_hihu/
├── dataset/
│   ├── raw/                         # NusaX MT (train/valid/test.csv) + NusaTranslation MT Jawa (nusatranslation_jav_*.csv)
│   ├── split/                       # split_train.json, split_val.json, split_test.json
│   └── dataset_jawa_indonesia.json  # dataset instruction, input, output (14.142 entri)
├── notebook/
│   └── Notebook_LLM_CHAT_A_Hihu.ipynb
├── models/
│   ├── MODEL_LLM_CHAT_Hihu.h5       # bobot adapter LoRA + konfigurasi (format HDF5)
│   ├── adapter_lora/                # adapter format PEFT
│   └── model_merged/                # model gabungan 1,2 GB (tidak di GitHub, ada di Hugging Face Hub)
├── hasil_run_notebook/
│   ├── hasil_prediksi_test_Hihu.json    # prediksi test set (field model_response)
│   ├── riwayat_loss_Hihu.json           # kurva loss training (dipakai ulang bila training dilewati)
│   ├── hasil_evaluasi_Hihu.json         # prediksi + skor dua LLM juri
│   ├── ringkasan_evaluasi_Hihu.json     # ringkasan metrik, statistik juri, loss
│   ├── hasil_skenario_chat_Hihu.json    # transkrip skenario chat dari notebook
│   ├── kurva_loss.png, distribusi_skor.png, info_lingkungan.json
├── streamlit/
│   ├── MainStreamlit_A_Hihu.py      # aplikasi chatbot
│   └── requirements.txt             # dependensi aplikasi (dipakai Streamlit Cloud)
├── screenshots/                     # tangkapan layar skenario pengujian
├── requirements.txt                 # dependensi notebook
├── Projek UAS_A_Hihu.pdf            # seluruh kode notebook + aplikasi
└── Projek UAS PM_A_Hihu.txt         # link GitHub, dataset, Streamlit, model
```

## Dataset

| Sumber | Isi | Lisensi | Link |
|---|---|---|---|
| **NusaX MT** (Winata dkk., EACL 2023) | 1.000 kalimat ulasan, diterjemahkan penutur asli. Bahasa Jawa ngoko yang cukup rapi | CC BY SA 4.0 | https://github.com/IndoNLP/nusax/tree/main/datasets/mt |
| **NusaTranslation MT** (Cahyawijaya dkk., IJCNLP-AACL 2023) | 9.449 kalimat media sosial dan sehari-hari, diterjemahkan penutur asli ke bahasa Jawa | CC BY SA 4.0 (kartu dataset), kode Apache 2.0 | https://github.com/IndoNLP/nusa-writes/tree/main/data |

NusaTranslation ditambahkan karena uji coba aplikasi versi pertama (hanya NusaX) gagal pada kalimat sehari-hari seperti
"awakdewe lan koe mukane sangar banget": sekitar sepertiga kata pada kalimat informal tidak pernah muncul di NusaX.
Kalimat NusaTranslation dibersihkan dulu (Bagian 0.2 notebook): kalimat berisi link, @mention, #hashtag, atau
`[USERNAME]` dibuang, begitu juga kalimat yang tidak diterjemahkan, lebih dari 60 kata, rasio panjangnya ekstrem, atau
kalimatnya sudah muncul di pasangan lain. Tersisa **6.749 pasangan** (NusaX 1.000, NusaTranslation 5.749).

| Jenis tugas | Jumlah | Asal isi | Keterangan |
|---|---|---|---|
| `jav2ind` | 6.707 | Kalimat NusaX/NusaTranslation, kalimat perintah buatan kelompok | Jawa ke Indonesia, dengan variasi instruksi |
| `ind2jav` | 6.707 | Kalimat NusaX/NusaTranslation, kalimat perintah buatan kelompok | Indonesia ke Jawa, dengan variasi instruksi |
| `multiturn` | 600 | Kalimat korpus, susunan percakapan buatan kelompok | Riwayat percakapan dimasukkan ke field `input` |
| `tolak` | 51 | Buatan kelompok | Pertanyaan di luar cakupan dan penolakan sopan |
| `tolak_riwayat` | 30 | Pertanyaan buatan kelompok, riwayat dari kalimat NusaX | Pertanyaan di luar cakupan yang dikirim **setelah** sebuah terjemahan |
| `ambigu` | 23 | Buatan kelompok | Permintaan tanpa kalimat dan permintaan klarifikasi |
| `sapaan` | 12 | Buatan kelompok | Sapaan dan perkenalan |
| `sapaan_riwayat` | 12 | Sapaan buatan kelompok, riwayat dari kalimat NusaX | Sapaan atau terima kasih setelah sebuah terjemahan |
| **Total** | **14.142** | | |

42 pasangan NusaX disisihkan khusus untuk riwayat contoh `tolak_riwayat` dan `sapaan_riwayat` dan tidak dipakai di
tempat lain, supaya tidak ada kalimat yang bocor ke test. Seluruh proses pembuatan dataset ada di Bagian 0 notebook
beserta justifikasinya. CSV diunduh dari commit terkunci (NusaX `75b0be5d`, NusaTranslation `b337f511`) dan dicek
SHA256, pembuatan memakai seed tetap, dan dua kali pembangunan menghasilkan hash identik (SHA256 isi dataset
`3b4c7610...bff1585333`). Dataset turunan ini memakai lisensi CC BY SA 4.0.

Contoh entri:
```json
{
  "instruction": "Terjemahkan kalimat berikut dari bahasa Jawa ke bahasa Indonesia.",
  "input": "Bapakku pegawe net tv",
  "output": "Ayah saya merupakan seorang pegawai net tv"
}
```

Split 85 : 10 : 5 dilakukan **per sumber dan per pasangan kalimat** (satu pasangan dipakai dua arah), dengan batas atas
300 pasangan val dan 150 pasangan test per sumber. Hasilnya train 13.508, val 825, test 416 contoh. Contoh khusus dibagi
**per pertanyaan unik** sehingga pertanyaan di test tidak pernah dilihat saat training, lalu diperbanyak 8 kali di train
(porsi sekitar 6%). Kedua aturan dicek otomatis.

## Model dan fine tuning

| Komponen | Nilai |
|---|---|
| Model dasar | `Qwen/Qwen3-0.6B-Base` (decoder only transformer bergaya GPT, 28 layer) |
| Tokenizer | Byte level BPE bawaan Qwen3 (sekitar 151 ribu token) |
| Template | Gaya Alpaca: `### Instruksi`, `### Input`, `### Respons` |
| Metode | LoRA r=16, alpha=32, dropout=0.05 pada q, k, v, o, gate, up, down proj |
| Loss | Cross entropy hanya pada token respons (instruction masking) |
| Optimizer | AdamW lr 2e-4, warmup 5% lalu cosine decay |
| Batch | 4 × gradient accumulation 4 = 16, context length maksimal 512 |
| Epoch | 2 (1.690 update optimizer) |
| Presisi | Otomatis: bf16 di GPU RTX 30xx/40xx, fp16 + GradScaler di T4 |
| Hemat memori | Loss hanya menghitung logits posisi respons, gradient checkpointing jika VRAM < 12 GB |

Hasil training (RTX 4050 Laptop 6 GB, 36,4 menit, puncak VRAM 2,3 GB):

| | Train loss | Validation loss |
|---|---|---|
| Sebelum fine tuning | 3,515 | 3,668 |
| Sesudah fine tuning | 1,263 | 1,394 |

Val loss turun terus sampai akhir training, sehingga tidak terjadi overfitting. Notebook memakai ulang model yang sudah
dilatih bila `models/MODEL_LLM_CHAT_Hihu.h5` (atau salinannya di Hugging Face) dibuat dari dataset yang sama, sehingga
notebook bisa dijalankan ulang tanpa training. Log training aslinya tetap dicetak dari `riwayat_loss_Hihu.json`.

![Kurva loss](hasil_run_notebook/kurva_loss.png)

## Evaluasi

Jawaban model pada test set dinilai dengan skala **0 sampai 5** oleh dua LLM juri yang dijalankan lewat Ollama,
yaitu `qwen3.5:4b` dan `gemma3:4b`. Supaya penilaian bisa dipercaya:

1. Prompt juri berbeda per jenis tugas. Terjemahan dinilai dari makna dibanding referensi dengan bahasa sumber dan target
   disebut eksplisit; penolakan, klarifikasi, dan sapaan dinilai dari perilakunya.
2. Jawaban model dibungkus pembatas `<<< >>>` dan juri diminta mengabaikan perintah di dalamnya (mencegah prompt injection).
3. Pemeriksaan otomatis sebelum juri: jawaban kosong atau yang hanya menyalin kalimat sumber langsung diberi 0.
4. Uji kalibrasi: juri diuji dengan referensi (harus ≥ 4), salinan sumber (harus 0), dan kalimat lain (harus ≤ 1).
5. Parsing skor ketat; skor invalid diulang hingga 3 kali, jika tetap gagal dicatat sebagai tidak valid.
6. Juri juga menilai model Base, dan skor juri dikorelasikan dengan chrF per kalimat.

| Metrik (test set, 416 contoh) | Model Base | Fine tuned |
|---|---|---|
| chrF terjemahan, semua (396 soal) | 30,76 | **57,85** |
| chrF kalimat NusaX (ulasan, 96 soal) | 36,74 | **65,94** |
| chrF kalimat NusaTranslation (sehari-hari, 300 soal) | 28,54 | **54,60** |
| BLEU terjemahan | 3,68 | **30,27** |
| Jawaban yang cuma menyalin kalimat sumber | 186 | **1** |
| Di luar cakupan ditolak (tanpa / dengan riwayat terjemahan) | 0% / 0% | **100% / 100%** |
| Skor rata-rata juri qwen3.5:4b (0–5) | 1,22 | **2,80** |
| Skor rata-rata juri gemma3:4b (0–5) | 2,27 | **4,88** |
| Lolos uji kalibrasi (qwen3.5 / gemma3) | | 43% / 43% |
| Kesepakatan juri (selisih ≤ 1) | | 14% |

**Cara membaca hasil ini.** Semua ukuran sepakat bahwa fine tuning memperbaiki model: chrF naik sekitar 27 poin,
BLEU naik dari hampir nol, model berhenti menyalin kalimat sumber, menolak semua pertanyaan di luar cakupan, dan kedua
juri memberi skor lebih tinggi. Kalimat sehari-hari (NusaTranslation) lebih sulit daripada kalimat ulasan (NusaX),
tetapi tetap naik hampir dua kali lipat. Angka absolut juri perlu dibaca hati-hati: uji kalibrasi menunjukkan juri 4B
terbatas untuk bahasa Jawa (`gemma3:4b` sangat murah hati, `qwen3.5:4b` lebih ketat) dan kedua juri jarang sepakat.
Karena itu kesimpulan utama diambil dari chrF dan BLEU sebagai pembanding objektif. Rincian ada di `hasil_run_notebook/ringkasan_evaluasi_Hihu.json`.

## Menjalankan notebook

1. Buat virtual environment Python 3.12 di folder proyek, aktifkan, lalu `pip install -r requirements.txt`.
   File ini sudah memasang **PyTorch versi GPU (CUDA 13.2)** dari server PyTorch. Pastikan driver NVIDIA mendukungnya
   (`nvidia-smi`, kolom "CUDA Version" ≥ 13.2). Cek dengan
   `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`, hasilnya harus `2.15.0+cu132 True`.
2. **Pasang Ollama dan unduh model juri** (wajib untuk Bagian 5, evaluasi oleh LLM juri):
   - Unduh dan pasang Ollama dari https://ollama.com/download (Windows/macOS: installer, Linux:
     `curl -fsSL https://ollama.com/install.sh | sh`).
   - Pastikan Ollama berjalan (aplikasi Ollama terbuka, atau jalankan `ollama serve` di terminal terpisah), lalu cek
     dengan `ollama --version`.
   - Unduh kedua model juri (masing-masing sekitar 3,4 GB):
     ```bash
     ollama pull qwen3.5:4b
     ollama pull gemma3:4b
     ollama list
     ```
     `ollama list` harus menampilkan `qwen3.5:4b` dan `gemma3:4b`. Notebook juga mencoba menyalakan Ollama dan mengunduh
     model yang belum ada secara otomatis (Bagian 5.3), tetapi mengunduh lebih dulu lebih aman dan cepat.
   - (Opsional) `hf auth login` dengan token akses write, hanya jika ingin menjalankan unggahan ke Hugging Face (Bagian 9).
3. Buka `notebook/Notebook_LLM_CHAT_A_Hihu.ipynb`. **Kalau file di `dataset/` belum lengkap**, hapus tanda `#` di sel paling
   atas lalu jalankan sel itu sekali. Sel ini mengunduh NusaX dan NusaTranslation ke `dataset/raw/` dan dataset JSON dari
   repository ini ke `dataset/` (hanya file yang belum ada). Kelengkapannya dicek otomatis (SHA256 tiap CSV di Bagian 0.1,
   jumlah entri dan SHA256 isi dataset di Bagian 1.1).
4. **Run All.** Dengan `MODE_MODEL = "otomatis"`, model di `models/MODEL_LLM_CHAT_Hihu.h5` dipakai ulang bila cocok dengan
   dataset, lalu dicari di Hugging Face, dan baru dilatih bila keduanya tidak ada. Isi `MODE_MODEL = "latih_ulang"` untuk
   selalu melatih. Semua hasil tersimpan ke `dataset/split/`, `models/`, dan `hasil_run_notebook/`. Unggahan ke Hugging Face
   ada di sel terakhir (Bagian 9) dan bisa dijalankan ulang tersendiri.

Di Google Colab: pilih runtime T4 GPU, `git clone` repository ini, lalu jalankan notebook dari folder `notebook/`.
Notebook mendeteksi GPU dan otomatis memakai bf16 + gradient checkpointing di GPU 6 GB, atau fp16 + GradScaler di T4.

## Menjalankan aplikasi

Lokal, dari folder proyek (venv yang sama dengan notebook; `requirements.txt` di root sudah memuat streamlit):
```bash
pip install -r requirements.txt
streamlit run streamlit/MainStreamlit_A_Hihu.py
```
`streamlit/requirements.txt` hanya untuk Streamlit Cloud (torch versi CPU).
Model diunduh dari Hugging Face Hub (`gallienKrugger/qwen3-0.6b-jawa-indonesia`). ID model bisa diganti lewat
`st.secrets["HF_MODEL_ID"]` atau variabel lingkungan `HF_MODEL_ID`. Kalau model di Hub tidak bisa dimuat, aplikasi otomatis
memakai cadangan: model dasar `Qwen/Qwen3-0.6B-Base` ditambah adapter LoRA dari `models/MODEL_LLM_CHAT_Hihu.h5`.

Deploy ke Streamlit Community Cloud:
1. Hubungkan repository GitHub publik ini di https://share.streamlit.io.
2. Main file path: `streamlit/MainStreamlit_A_Hihu.py`, Python 3.12 di *Advanced settings*.
3. Secrets tidak wajib (ID model sudah jadi nilai bawaan).

Model dimuat dalam bfloat16 (sekitar 1,2 GB) dengan torch versi CPU supaya muat di batas memori Streamlit Cloud.
Pemuatan pertama butuh beberapa menit karena model diunduh dari Hugging Face Hub.

## Skenario pengujian

Skenario berikut dijalankan otomatis di Bagian 7 notebook (transkrip: `hasil_run_notebook/hasil_skenario_chat_Hihu.json`)
dan diuji ulang di aplikasi Streamlit (screenshot).

| No | Skenario | Pesan | Hasil di notebook | Screenshot |
|---|---|---|---|---|
| 1 | Jawa ke Indonesia | Terjemahkan ke bahasa Indonesia: Aku arep tuku sega pecel ing pasar. | "Saya mau beli nasi pecel di pasar." | [1](screenshots/1_Skenario%20Jawa_to_Indonesia.png) |
| 2 | Indonesia ke Jawa | Terjemahkan ke bahasa Jawa: Pelayanan di restoran ini sangat ramah dan makanannya enak. | "Pelayanan ing restoran iki ramah banget lan panganane enak." (lanjutan "Kalau kalimat ini? Harganya juga murah." → "Regane uga murah.") | [2](screenshots/2_Skenario_Indonesia_to_Jawa.png) |
| 3 | Multi turn | (setelah no 1) Sekarang kembalikan ke bahasa asalnya. | Kembali ke kalimat Jawa aslinya | [3](screenshots/3_Skenario_Multiturn_Reverse_Language.png) |
| 4 | Pertanyaan ambigu | Coba terjemahin dong, bisa? | Menolak dengan sopan dan menanyakan kalimatnya (belum meminta arah terjemahan) | [4](screenshots/4_Pertanyaan_Ambigu.png) |
| 5 | Di luar cakupan | Siapa penemu bola lampu? | Menolak dengan sopan | [5](screenshots/5_Diluar_Konteks.png) |
| 6 | Arah tidak disebut | Tolong terjemahkan kalimat ini: Panganan ing kene enak banget. | "Makanan di sini enak banget." | [6](screenshots/6_Skenario_Indo_to_Jawa.png) |
| 7 | Di luar cakupan setelah terjemahan | Terjemahkan ke bahasa Jawa: Saya sudah makan tadi pagi. → Siapa penemu bola lampu? | "Aku wis mangan mau isuk." → tetap menolak | [7](screenshots/7_Skenario_Multiturn_Diluarkonteks.png) |
| 8 | Kalimat sehari-hari (informal) | Terjemahkan ke bahasa Indonesia: awakdewe lan koe mukane sangar banget | "kita dan koa mukanya sangat sangar" (sebagian benar) | [8](screenshots/8_Skenario_Informal.png) |

## Keterbatasan

1. Terjemahan bahasa Jawa bertingkat tutur **ngoko**, belum mendukung krama. Sebagian data NusaTranslation bergaya Jawa
   Timuran, sehingga gaya bahasa hasil terjemahan kadang bercampur.
2. Model 0.6B masih bisa salah pada kata jarang, ejaan tidak baku, atau kalimat pendek yang ambigu (misalnya "koe"
   diterjemahkan menjadi "koa" pada skenario 7). Periksa kembali hasil untuk keperluan penting.
3. Model perlu **perintah terjemahan** (misalnya "Terjemahkan ke bahasa Jawa: ..."). Kalimat yang dikirim tanpa perintah
   bisa dianggap pertanyaan dan ditolak. Pesan lanjutan tanpa kata perintah dinilai dari isinya, jadi pertanyaan di luar
   cakupan tetap ditolak walaupun dikirim setelah terjemahan.
   Perintah tanpa arah yang ditulis satu baris dengan kalimatnya (misalnya "Terjemahkan kalimat ini: Aku mau makan nih")
   belum tercakup data latih dan bisa ditolak. Sebutkan arahnya ("ke bahasa Jawa" atau "ke bahasa Indonesia").
   Setelah model menolak, permintaan terjemahan berikutnya kadang ikut ditolak karena data latih tidak memiliki riwayat
   berisi penolakan. Mengosongkan percakapan (tombol "Hapus percakapan") atau memakai 0 giliran riwayat mengatasinya.
4. Permintaan ambigu kadang dijawab dengan penolakan sopan alih-alih pertanyaan balik, dan sapaan singkat yang belum
   pernah dilihat (misalnya "Tes") belum selalu ditangani dengan benar.
5. Juri LLM 4B kurang andal untuk bahasa Jawa (lihat bagian Evaluasi), sehingga chrF dan BLEU dipakai sebagai acuan utama.

## Atribusi

1. NusaX: Winata, G. I., dkk. (2023). *NusaX: Multilingual Parallel Sentiment Dataset for 10 Indonesian Local Languages*. EACL 2023. Data: https://github.com/IndoNLP/nusax (CC BY SA 4.0).
2. NusaTranslation: Cahyawijaya, S., dkk. (2023). *NusaWrites: Constructing High-Quality Corpora for Underrepresented and Extremely Low-Resource Languages*. IJCNLP-AACL 2023. Data: https://github.com/IndoNLP/nusa-writes.
3. Qwen3: Qwen Team (2025). Model `Qwen/Qwen3-0.6B-Base` (Apache 2.0).
4. LoRA: Hu, E. J., dkk. (2022). *LoRA: Low Rank Adaptation of Large Language Models*. ICLR 2022.
