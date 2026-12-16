"""
Aplikasi chatbot penerjemah bahasa Jawa ⇄ bahasa Indonesia (Projek UAS Pembelajaran Mendalam, Kelas A, kelompok Hihu).

Ringkasan cara kerja
--------------------
1. Model  : Qwen3 0.6B Base yang di fine tune dengan LoRA di notebook
            (notebook/Notebook_LLM_CHAT_A_Hihu.ipynb), dijalankan di CPU dalam bfloat16.
2. Prompt : template gaya Alpaca yang SAMA PERSIS dengan fungsi `format_input` di notebook.
            Pesan terbaru menjadi "### Instruksi", riwayat percakapan terakhir masuk ke "### Input".
            Dengan cara ini chatbot bisa multi turn (misalnya "Sekarang kembalikan ke bahasa asalnya").
3. Jawaban: ditampilkan bertahap (streaming) dan dipotong di penanda "###" berikutnya.

Sumber model (urutan prioritas)
-------------------------------
1. Model gabungan (LoRA sudah di-merge) di Hugging Face Hub.
   ID repo diambil dari Streamlit secrets `HF_MODEL_ID`, lalu variabel lingkungan `HF_MODEL_ID`,
   dan kalau keduanya kosong memakai DEFAULT_MODEL_ID di bawah. Jadi secrets TIDAK wajib diisi.
2. Cadangan: model dasar Qwen3 0.6B Base + bobot LoRA dari file models/MODEL_LLM_CHAT_Hihu.h5
   di repository ini (dipakai kalau Hub tidak bisa diakses).

Cara menjalankan
----------------
Lokal (dari folder proyek, venv aktif):
    pip install -r requirements.txt
    streamlit run streamlit/MainStreamlit_A_Hihu.py

Streamlit Community Cloud:
    Main file path : streamlit/MainStreamlit_A_Hihu.py
    Dependensi     : streamlit/requirements.txt (dibaca otomatis karena satu folder dengan file ini)
"""
import json
import os
import threading
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# =============================================================================
# 1. KONFIGURASI
# =============================================================================
# ID repo model di Hugging Face Hub. Ganti DI SINI saja kalau nama repo berubah.
# Catatan: "HF_MODEL_ID" di fungsi ambil_model_id() adalah NAMA KUNCI secrets/variabel lingkungan,
# bukan tempat menulis ID repo, jadi jangan diubah.
DEFAULT_MODEL_ID = "gallienKrugger/qwen3-0.6b-jawa-indonesia"
NAMA_KUNCI_MODEL = "HF_MODEL_ID"

ROOT = Path(__file__).resolve().parent.parent          # folder proyek (file ini ada di streamlit/)
H5_PATH = ROOT / "models" / "MODEL_LLM_CHAT_Hihu.h5"    # cadangan: bobot LoRA hasil notebook
MAKS_TOKEN_PROMPT = 1024                                # batas panjang prompt (sama dengan context training)

# Batasi thread CPU agar tidak berebut resource di server gratis Streamlit Cloud
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

st.set_page_config(page_title="Penerjemah Jawa Indonesia", page_icon="🗣️", layout="centered")


def ambil_model_id():
    """Menentukan ID model Hugging Face yang dipakai.

    Urutan prioritas: Streamlit secrets `HF_MODEL_ID` → variabel lingkungan `HF_MODEL_ID` → DEFAULT_MODEL_ID.
    Secrets dibungkus try/except karena st.secrets melempar error kalau file secrets.toml tidak ada (saat lokal).
    """
    try:
        if NAMA_KUNCI_MODEL in st.secrets:
            return st.secrets[NAMA_KUNCI_MODEL]
    except Exception:
        pass
    return os.environ.get(NAMA_KUNCI_MODEL, DEFAULT_MODEL_ID)


MODEL_ID = ambil_model_id()


# =============================================================================
# 2. TEMPLATE PROMPT (harus identik dengan notebook training)
# =============================================================================
def format_input(entry):
    """Template gaya Alpaca, disalin dari notebook Bagian 2.2.

    Kalau template di sini berbeda satu karakter saja dengan saat training, kualitas jawaban model turun,
    karena model hanya pernah melihat pola prompt ini.
    """
    instruction_text = (
        "Di bawah ini adalah instruksi yang menjelaskan sebuah tugas. "
        "Tulis respons yang menyelesaikan permintaan tersebut dengan tepat."
        f"\n\n### Instruksi:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


def format_prompt(entry):
    """Menambahkan penanda '### Respons:' tempat model mulai menulis jawaban."""
    return format_input(entry) + "\n\n### Respons:\n"


def bangun_prompt_chat(riwayat, pesan, maks_giliran=1):
    """Menyusun prompt multi turn (sama dengan notebook Bagian 7).

    - `pesan` (pesan terbaru pengguna) menjadi instruction.
    - `maks_giliran` giliran terakhir dari `riwayat` (1 giliran = 1 pesan pengguna + 1 jawaban asisten)
      ditulis ke field input dengan format "Pengguna: ... / Asisten: ...".
    Model dilatih dengan 1 giliran riwayat, jadi nilai 1 paling stabil.
    """
    entry = {"instruction": pesan, "input": ""}
    if riwayat and maks_giliran > 0:
        baris = ["Riwayat percakapan:"]
        for m in riwayat[-2 * maks_giliran:]:
            peran = "Pengguna" if m["role"] == "user" else "Asisten"
            baris.append(f"{peran}: {m['content']}")
        entry["input"] = "\n".join(baris)
    return format_prompt(entry)


def ekstrak_respons(teks):
    """Mengambil jawaban saja: potong di '###' berikutnya dan buang token akhir teks."""
    return teks.split("###")[0].replace("<|endoftext|>", "").strip()


def susun_prompt_aman(tokenizer, riwayat, pesan, maks_giliran):
    """Menyusun prompt; kalau melebihi MAKS_TOKEN_PROMPT, jumlah giliran riwayat dikurangi satu per satu."""
    giliran = maks_giliran
    while True:
        prompt = bangun_prompt_chat(riwayat, pesan, giliran)
        if giliran == 0 or len(tokenizer.encode(prompt)) <= MAKS_TOKEN_PROMPT:
            return prompt
        giliran -= 1


# =============================================================================
# 3. MEMUAT MODEL
# =============================================================================
def muat_dari_h5(path_h5):
    """Cadangan: membangun ulang model fine tuned dari model dasar + bobot LoRA di file .h5.

    Isi file .h5 (dibuat di notebook Bagian 6):
    - attrs["base_model"]  : nama model dasar di Hugging Face (Qwen/Qwen3-0.6B-Base)
    - attrs["lora_config"] : konfigurasi LoRA dalam JSON (r, lora_alpha, bias, target_modules)
    - dataset per tensor   : bobot LoRA (lora_A dan lora_B) dengan nama sesuai state_dict PEFT
    """
    import h5py
    from peft import LoraConfig, get_peft_model

    with h5py.File(path_h5, "r") as f:
        cfg = json.loads(f.attrs["lora_config"])
        nama_base = f.attrs["base_model"]
        state = {k: torch.tensor(f[k][()]) for k in f.keys()}

    # Dropout 0 karena hanya inferensi
    konfigurasi = LoraConfig(r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, bias=cfg["bias"],
                             task_type="CAUSAL_LM", target_modules=list(cfg["target_modules"]))
    tokenizer = AutoTokenizer.from_pretrained(nama_base)
    base = AutoModelForCausalLM.from_pretrained(nama_base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    peft_model = get_peft_model(base, konfigurasi)

    # strict=False karena state hanya berisi bobot LoRA; bobot model dasar sudah dimuat di atas
    hasil = peft_model.load_state_dict(state, strict=False)
    hilang = [k for k in hasil.missing_keys if "lora_" in k]
    if hilang:
        raise RuntimeError(f"Bobot LoRA tidak lengkap di {path_h5.name}: {hilang[:3]}")

    # Gabungkan LoRA ke bobot dasar supaya inferensi secepat model biasa
    model = peft_model.merge_and_unload().to(torch.bfloat16)
    return tokenizer, model, f"{nama_base} + adapter {path_h5.name}"


@st.cache_resource(show_spinner="Memuat model, pemuatan pertama butuh beberapa menit...")
def muat_model(model_id):
    """Memuat tokenizer dan model sekali saja (di-cache Streamlit untuk semua pengguna dan rerun).

    Mengembalikan (tokenizer, model, keterangan_sumber). Mencoba Hugging Face Hub dulu, lalu file .h5.
    """
    galat = None
    if model_id:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True)
            model.eval()
            return tokenizer, model, f"Hugging Face Hub: {model_id}"
        except Exception as e:  # Hub gagal (jaringan / repo privat), lanjut ke cadangan .h5
            galat = e
    if H5_PATH.exists():
        tokenizer, model, sumber = muat_dari_h5(H5_PATH)
        model.eval()
        return tokenizer, model, sumber
    raise RuntimeError(f"Model tidak bisa dimuat dari `{model_id}` ({galat}) dan file {H5_PATH.name} tidak ditemukan.")


# =============================================================================
# 4. GENERATE JAWABAN (streaming)
# =============================================================================
def stream_jawaban(tokenizer, model, prompt, max_new_tokens, temperature):
    """Generator yang mengeluarkan potongan teks jawaban satu per satu.

    model.generate dijalankan di thread terpisah, sementara TextIteratorStreamer mengirim token
    yang sudah jadi ke antarmuka, sehingga pengguna melihat jawaban muncul bertahap.
    - temperature 0  → greedy decoding (paling konsisten, sama dengan evaluasi di notebook)
    - temperature >0 → sampling dengan top_p 0.9
    - stop_strings "###" menghentikan generate saat model mulai menulis bagian prompt baru.
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=300)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
        stop_strings=["###"],
        tokenizer=tokenizer,          # wajib diberikan agar stop_strings bisa dipakai
        repetition_penalty=1.05,      # sedikit mencegah pengulangan kata
    )
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        kwargs.update(do_sample=False)

    def jalankan():
        try:
            with torch.inference_mode():
                model.generate(**kwargs)
        except Exception as e:
            # Pastikan streamer tetap berhenti supaya aplikasi tidak menggantung
            streamer.on_finalized_text(f"\n[Galat saat generate: {e}]", stream_end=True)

    thread = threading.Thread(target=jalankan)
    thread.start()
    for potongan in streamer:
        yield potongan
    thread.join()


# =============================================================================
# 5. STATE PERCAKAPAN (disimpan per sesi browser)
# =============================================================================
# messages        : riwayat chat [{"role": "user"/"assistant", "content": ...}] → dasar multi turn
# pesan_tertunda  : pesan dari tombol skenario yang akan dikirim pada rerun berikutnya
# prompt_terakhir : prompt lengkap terakhir yang dikirim ke model (ditampilkan untuk transparansi)
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pesan_tertunda" not in st.session_state:
    st.session_state.pesan_tertunda = None
if "prompt_terakhir" not in st.session_state:
    st.session_state.prompt_terakhir = ""

# Contoh pesan untuk skenario pengujian (sama dengan simulasi di notebook Bagian 7)
SKENARIO = {
    "Jawa ke Indonesia": "Terjemahkan ke bahasa Indonesia: Aku arep tuku sega pecel ing pasar.",
    "Indonesia ke Jawa": "Terjemahkan ke bahasa Jawa: Pelayanan di restoran ini sangat ramah dan makanannya enak.",
    "Lanjutan multi turn": "Sekarang kembalikan ke bahasa asalnya.",
    "Pertanyaan ambigu": "Coba terjemahin dong, bisa?",
    "Di luar cakupan": "Siapa penemu bola lampu?",
    "Arah tidak disebut": "Tolong terjemahkan kalimat ini: Panganan ing kene enak banget.",
}

# =============================================================================
# 6. SIDEBAR: pengaturan generate dan tombol skenario
# =============================================================================
with st.sidebar:
    st.header("⚙️ Pengaturan")
    max_new_tokens = st.slider("Panjang jawaban maksimal (token)", 32, 256, 128, 16)
    temperature = st.slider("Temperature (0 = paling konsisten)", 0.0, 1.0, 0.0, 0.1)
    maks_giliran = st.slider("Jumlah giliran riwayat yang diingat", 0, 3, 1,
                             help="Model dilatih dengan 1 giliran riwayat, nilai 1 paling stabil.")
    if st.button("🗑️ Hapus percakapan", width="stretch"):
        st.session_state.messages = []
        st.session_state.prompt_terakhir = ""
        st.rerun()

    st.divider()
    st.subheader("🧪 Skenario pengujian")
    st.caption("Klik untuk mengirim contoh pesan. Coba 'Lanjutan multi turn' setelah skenario terjemahan.")
    for label, teks in SKENARIO.items():
        if st.button(label, width="stretch"):
            st.session_state.pesan_tertunda = teks
            st.rerun()

    st.divider()
    if "sumber_model" in st.session_state:
        st.caption(f"Model: `{st.session_state.sumber_model}`")
    st.caption("Basis: Qwen3 0.6B Base + LoRA. Data: NusaX MT (CC BY SA 4.0).")

# =============================================================================
# 7. HALAMAN UTAMA: memuat model, menampilkan riwayat, memproses pesan baru
# =============================================================================
st.title("🗣️ Penerjemah Jawa ⇄ Indonesia")
st.write(
    "Chatbot hasil fine tuning untuk menerjemahkan **bahasa Jawa ngoko** ke **bahasa Indonesia** "
    "dan sebaliknya. Sebutkan arah terjemahannya, misalnya *Terjemahkan ke bahasa Jawa: ...*"
)

try:
    tokenizer, model, sumber_model = muat_model(MODEL_ID)
    st.session_state.sumber_model = sumber_model
except Exception as e:
    st.error(f"Model gagal dimuat. Periksa HF_MODEL_ID atau file .h5. Detail: {e}")
    st.stop()

# Tampilkan ulang seluruh riwayat (Streamlit menjalankan ulang skrip dari atas pada setiap interaksi)
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# Pesan bisa datang dari kotak chat atau dari tombol skenario di sidebar
pesan_baru = st.chat_input("Tulis kalimat yang ingin diterjemahkan...")
if st.session_state.pesan_tertunda:
    pesan_baru = st.session_state.pesan_tertunda
    st.session_state.pesan_tertunda = None

if pesan_baru:
    pesan_baru = pesan_baru.strip()
    with st.chat_message("user"):
        st.markdown(pesan_baru)

    # Riwayat sebelum pesan ini dipakai sebagai konteks multi turn
    riwayat = list(st.session_state.messages)
    prompt = susun_prompt_aman(tokenizer, riwayat, pesan_baru, maks_giliran)
    st.session_state.prompt_terakhir = prompt

    with st.chat_message("assistant"):
        wadah = st.empty()
        teks = ""
        for potongan in stream_jawaban(tokenizer, model, prompt, max_new_tokens, temperature):
            teks += potongan
            wadah.markdown(ekstrak_respons(teks) + " ▌")   # kursor tanda jawaban masih ditulis
        jawaban = ekstrak_respons(teks) or "Maaf, saya belum bisa menjawab. Coba tulis ulang kalimatnya."
        wadah.markdown(jawaban)

    # Simpan giliran ini ke riwayat agar pesan berikutnya bisa merujuk ke sini
    st.session_state.messages.append({"role": "user", "content": pesan_baru})
    st.session_state.messages.append({"role": "assistant", "content": jawaban})

# Transparansi: tampilkan prompt persis yang dikirim ke model
if st.session_state.prompt_terakhir:
    with st.expander("🔍 Lihat prompt terakhir yang dikirim ke model"):
        st.code(st.session_state.prompt_terakhir, language="text")
