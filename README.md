# OpenThai2.1 ASR Offline on AMD ROCm (Windows / RDNA 4)

Run [**iApp OpenThai2.1-ASR-Offline-20261212**](https://huggingface.co/iapp/OpenThai2.1-ASR-Offline-20261212) (809M, fine-tuned from `openai/whisper-large-v3-turbo`) at **17.19x real-time** on **AMD Radeon RX 9070 XT (RDNA 4 / `gfx1201`) on Windows 11** using a lightweight **ROCm Hybrid Dispatch** fix.

> **ภาษาไทย:** สคริปต์และวิธีรันโมเดลถอดเสียงภาษาไทย `OpenThai2.1-ASR-Offline-20261212` บนการ์ดจอ **AMD (RX 9070 XT / RDNA 4) บน Windows 11** ด้วยเทคนิค ROCm Hybrid (แก้คอขวด MIOpen + AOTriton + hipBLASLt) พร้อมผลทดสอบความเร็วและความแม่นยำเทียบกับ `OpenAI Whisper large-v3`

---

## Why This Fix Is Needed (ทำไมต้องโมบน AMD Windows?)

Running Hugging Face Whisper-based models directly on **AMD ROCm for Windows (RDNA 4 / `gfx1201`)** hits three known bottlenecks:

1. **MIOpen 1D Convolution Bottleneck (`conv1`, `conv2`)**: Whisper's encoder starts with two small `Conv1d` layers. On Windows ROCm, MIOpen's workspace-0 / kernel search fallback causes severe cold-start stalls (10+ seconds) and extra overhead.
2. **AOTriton Missing `gfx1201` Kernels**: Flash / memory-efficient SDPA triggers JIT issues or hangs on RDNA 4.
3. **hipBLASLt Instability on RDNA 4**: Can cause GPU hangs or driver resets unless disabled.

### The ROCm Hybrid Fix (`transcribe_rocm.py`)

| Component | Device | Fix |
|---|---|---|
| `model.model.encoder.conv1` & `conv2` (`Conv1d`) | **CPU** (`float32`) | Runs in milliseconds via CPU, eliminating MIOpen 1D conv stalls |
| Transformer Encoder + Decoder (~99% compute) | **AMD GPU** (`float16`) | Full GPU acceleration on RX 9070 XT |
| Scaled Dot-Product Attention (SDPA) | **Native Math SDP** | Disables `flash_sdp` & `mem_efficient_sdp` |
| BLAS Backend | **hipBLAS** | Sets `TORCH_BLAS_PREFER_HIPBLASLT=0` before Python starts |

---

## Benchmarks

**Test Machine:**
- **GPU:** AMD Radeon RX 9070 XT (RDNA 4, `gfx1201`)
- **CPU:** AMD Ryzen 9 9950X3D (16-Core)
- **RAM:** 64 GB
- **OS:** Windows 11 Pro
- **Stack:** Python 3.12 · PyTorch `2.9.1+rocm7.2.1` · `transformers` `5.20.2`

### 1. Speed Benchmark

#### A) Long Real-World Thai Vlog Clip (285.38s / 4 min 45 sec, `beams=5`, `batch_size=4`)

| Runner / Backend | Inference Time | Speed | RTF | Notes |
|---|---:|---:|---:|---|
| **OpenThai2.1 — ROCm Hybrid (`--conv-cpu`)** | **16.61 s** | **17.19x RT** | **0.058** | Model load 2.73s · Fastest & no MIOpen cold-start stall |
| OpenThai2.1 — Raw ROCm (`--no-conv-cpu`, warm cache) | 19.04 s | 14.99x RT | 0.067 | After MIOpen cache warmed up |
| Whisper `large-v3` (`whisper-cli.exe` Vulkan GPU) | 56.25 s | 5.07x RT | 0.197 | 11 × 28s chunks, no cross-chunk batching |
| OpenThai2.1 — CPU only (`torch-rocm` wheel) | >600 s (aborted) | <0.23x RT | >4.3 | Even a 28s greedy (`beams=1`) chunk exceeded 120s* |

#### B) Short Clip Cold-Start Test (5.89s audio, `beams=1`)

| Mode | Inference Time | Speed | Speedup |
|---|---:|---:|---:|
| OpenThai2.1 — Raw ROCm (`--no-conv-cpu`, cold) | 12.30 s | 0.48x RT | 1.0x |
| **OpenThai2.1 — ROCm Hybrid (`--conv-cpu`)** | **1.63 s** | **3.61x RT** | **7.5x faster** |

*\*Note on CPU benchmark: Executed using the `torch+rocm7.2.1` Windows wheel (which lacks full MKL/oneDNN CPU optimizations compared to standard CPU-only PyTorch wheels).*

---

### 2. Accuracy Comparison vs. Whisper `large-v3` (Raw Output, No Prompt)

Evaluated on **1 real-world Thai conversational/fitness vlog clip** (285.38s, 3,412 reference characters without spaces, Thai with English loanwords). Both models ran **raw without `initial_prompt` or post-processing**:

| Model (Raw, No Prompt) | Edit Distance | CER (↓ lower is better) | Severe Context / Gender Errors |
|---|---:|---:|---:|
| **OpenThai2.1 ASR Offline** | **58** | **1.70%** | **0** |
| Whisper `large-v3` (OpenAI) | 212 | 6.21% | 8 |

- **3.65x lower Character Error Rate** than raw Whisper `large-v3` on this clip.
- **Examples of Whisper `large-v3` raw errors that OpenThai2.1 got right:**
  - `กล้ามเนื้อขาหนีบ` → Whisper: `กามเนื้อขาหนีบ` ❌ · OpenThai2.1: `กล้ามเนื้อขาหนีบ` ✅
  - `เหลือเกินนะครับ` (male speaker) → Whisper: `เรื่อยเกินนะคะ` ❌ (wrong gender) · OpenThai2.1: `เหลือเกินนะครับ` ✅
  - `ท่าต่อไปจะเป็น Cable RDL` → Whisper: `ถ้าต่อไปจะเป็นเคเบิล RDL` ⚠️ · OpenThai2.1: `ท่าต่อไปจะเป็น Cable RDL` ✅
  - `ความเสี่ยงต่อหลังล่าง` → Whisper: `ความเสี่ยงต่อหลัง ๆ` ❌ · OpenThai2.1: `ความเสี่ยงต่อหลังล่าง` ✅
  - `ขยับข้อสะโพก` / `หุบขา` → Whisper: `ขยับคอสะโพก` / `พุบขา` ❌ · OpenThai2.1: `ขยับข้อสะโพก` / `หุบขา` ✅
- **Shared remaining errors (both models still need a glossary/proofread):** Thai homophones (`ท่า` ↔ `ถ้า`, `โค้ช` → `โค้ด`) and niche gym loanwords (`Range` → `เลนส์/เลนซ์`, `Calf Raise` → `คาฟเลส`).

> **Note on Subtitle Timestamps:** `OpenThai2.1-ASR-Offline-20261212` is trained for text transcription (`return_timestamps: false`). Forcing `return_timestamps=True` does not emit sub-segment timestamps. If you need millisecond-accurate SRT/ASS subtitles, pair OpenThai2.1 with a VAD/forced aligner or use Whisper `large-v3` for timing.

---

## Setup (AMD ROCm on Windows 11, Python 3.12)

1. **Install Python 3.12** and create a virtual environment:
   ```powershell
   py -3.12 -m venv .venv_rocm
   .\.venv_rocm\Scripts\activate
   ```
2. **Install AMD ROCm 7.2.1 PyTorch wheels for Windows** from [AMD ROCm Windows Repo](https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/):
   - `rocm_sdk_core`, `rocm_sdk_devel`, `rocm_sdk_libraries_custom`, `rocm-7.2.1.tar.gz`
   - `torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl`
   - `torchaudio-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl`
3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Ensure `ffmpeg` is in your `PATH`** (needed for `.mp4`, `.m4a`, `.aac`, etc.).

---

## Usage

```powershell
# Default (RX 9070 XT ROCm Hybrid, beams=5, downloads model from Hugging Face on first run)
.\run_transcribe.bat "path\to\video.mp4"

# Faster greedy decoding (beams=1)
.\run_transcribe.bat "path\to\audio.wav" --beams 1

# Use a custom Python venv path
set OPENTHAI_PYTHON=C:\path\to\.venv_rocm\Scripts\python.exe
.\run_transcribe.bat "path\to\video.mp4"

# Benchmark comparison: disable Conv1d CPU offload (Raw ROCm)
.\run_transcribe.bat "path\to\audio.wav" --no-conv-cpu

# Force CPU only
.\run_transcribe.bat "path\to\audio.wav" --device cpu
```

---

## Credits & Licenses

- **Model:** [`iapp/OpenThai2.1-ASR-Offline-20261212`](https://huggingface.co/iapp/OpenThai2.1-ASR-Offline-20261212) by **iApp Technology**, released under the **OpenThai Community License 1.1**. Model weights are not distributed in this repository and are downloaded directly from Hugging Face.
- **Wrapper & ROCm Hybrid Script:** MIT License (see [LICENSE](LICENSE)).
