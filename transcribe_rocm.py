#!/usr/bin/env python
"""Run iapp/OpenThai2.1-ASR-Offline-20261212 on AMD ROCm (RDNA 4 / RX 9070 XT) on Windows.

Applies Windows ROCm Hybrid fixes:
  1. TORCH_BLAS_PREFER_HIPBLASLT=0 (set before Python starts in run_transcribe.bat)
  2. Disable mem_efficient_sdp & flash_sdp, force native Math SDP (avoids AOTriton gfx1201 JIT bug)
  3. Route Whisper encoder Conv1d frontend (conv1, conv2) to CPU to bypass MIOpen 1D conv workspace-0 bottleneck

Usage:
  run_transcribe.bat <audio_or_video_file> [--beams 5|1] [--language th|en] [--batch-size 4]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

HF_REPO = "iapp/OpenThai2.1-ASR-Offline-20261212"
LOCAL_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "OpenThai2.1-ASR-Offline-20261212")
SR = 16000
MAX_PIECE_S = 28.0


def resolve_default_model():
    return LOCAL_DEFAULT if os.path.isdir(LOCAL_DEFAULT) else HF_REPO


def apply_rocm_fixes():
    if os.name == "nt" and getattr(torch.version, "hip", None) is not None:
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def patch_encoder_conv_to_cpu(model):
    """Route Whisper encoder Conv1d frontend (conv1, conv2) to CPU to avoid MIOpen 1D conv slow fallback."""
    import torch.nn.functional as F

    enc = model.model.encoder

    def make_cpu_conv(conv_mod):
        w_cpu = conv_mod.weight.detach().to("cpu", dtype=torch.float32).contiguous()
        b_cpu = conv_mod.bias.detach().to("cpu", dtype=torch.float32).contiguous() if conv_mod.bias is not None else None
        stride = conv_mod.stride
        padding = conv_mod.padding
        dilation = conv_mod.dilation
        groups = conv_mod.groups

        def cpu_forward(x):
            dev, dt = x.device, x.dtype
            out = F.conv1d(x.to("cpu", dtype=torch.float32), w_cpu, b_cpu, stride, padding, dilation, groups)
            return out.to(dev, dtype=dt)

        return cpu_forward

    enc.conv1.forward = make_cpu_conv(enc.conv1)
    enc.conv2.forward = make_cpu_conv(enc.conv2)


def read_audio(path):
    """Load audio/video as 16 kHz mono float32 via soundfile or ffmpeg."""
    import soundfile as sf

    if not os.path.isfile(path):
        sys.exit(f"File not found: {path}")
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        if not shutil.which("ffmpeg"):
            sys.exit("ffmpeg not found in PATH (required for mp4/m4a/aac/etc.)")
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
            capture_output=True,
        )
        if r.returncode or not r.stdout:
            sys.exit(f"ffmpeg failed on {path}: {r.stderr.decode(errors='replace').strip()[:300]}")
        return np.frombuffer(r.stdout, dtype=np.float32).copy()
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        import librosa

        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype(np.float32)


def split_at_pauses(x, max_s=MAX_PIECE_S, pause_s=0.25):
    min_s = max_s * 0.6
    hop, win = int(0.01 * SR), int(0.025 * SR)
    n = max(1 + (len(x) - win) // hop, 1)
    e = np.array([np.sqrt(np.mean(x[i * hop : i * hop + win] ** 2) + 1e-12) for i in range(n)])
    db = 20 * np.log10(e + 1e-9)
    quiet = db < max(np.percentile(db, 10) + 8.0, np.percentile(db, 95) - 35.0)
    cuts, t0 = [], 0
    while (n - t0) * 0.01 > max_s:
        lo, hi = t0 + int(min_s * 100), t0 + int(max_s * 100)
        best, best_len, run = None, 0, 0
        for i in range(lo, hi):
            if quiet[i]:
                run += 1
                if run > best_len:
                    best_len, best = run, i - run // 2
            else:
                run = 0
        if best is None or best_len < int(pause_s * 100):
            sm = np.convolve(db[lo:hi], np.ones(20) / 20, mode="valid")
            best = lo + int(sm.argmin()) + 10
        cuts.append(best * hop)
        t0 = best
    return cuts


def collapse_loops(t, min_repeats=5, keep=2):
    return re.sub(r"(.{1,20}?)\1{%d,}" % (min_repeats - 1), lambda m: m.group(1) * keep, t)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", help="Audio or video file(s)")
    ap.add_argument("--model", default=resolve_default_model(), help="Hugging Face repo or local model directory")
    ap.add_argument("--language", default="th", choices=["th", "en"])
    ap.add_argument("--beams", type=int, default=5, help="Beam width (5=accurate, 1=greedy/faster)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    ap.add_argument("--conv-cpu", dest="conv_cpu", action="store_true", default=None, help="Route encoder conv1/conv2 to CPU (auto on Windows ROCm)")
    ap.add_argument("--no-conv-cpu", dest="conv_cpu", action="store_false", help="Force encoder conv1/conv2 on GPU")
    a = ap.parse_args()

    apply_rocm_fixes()

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_win_rocm = os.name == "nt" and getattr(torch.version, "hip", None) is not None and dev == "cuda"
    if a.conv_cpu is None:
        a.conv_cpu = is_win_rocm

    dtype = torch.float16 if dev == "cuda" else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    print(f"[OpenThai2.1 ROCm] device={dev} ({gpu_name}) dtype={dtype} beams={a.beams} conv_cpu={a.conv_cpu}", file=sys.stderr)

    t0 = time.perf_counter()
    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, dtype=dtype).to(dev).eval()
    if a.conv_cpu and dev == "cuda":
        patch_encoder_conv_to_cpu(model)
    model.generation_config.num_beams = a.beams
    t_load = time.perf_counter() - t0
    print(f"[OpenThai2.1 ROCm] Model loaded in {t_load:.2f}s", file=sys.stderr)

    for f in a.files:
        x = read_audio(f)
        dur = len(x) / SR
        cuts = [0] + (split_at_pauses(x) if len(x) > MAX_PIECE_S * SR else []) + [len(x)]
        pieces = [x[s:e] for s, e in zip(cuts, cuts[1:]) if e - s > SR // 10]

        t_inf0 = time.perf_counter()
        all_texts = []
        for b in range(0, len(pieces), a.batch_size):
            batch = pieces[b : b + a.batch_size]
            feats = proc(batch, sampling_rate=SR, return_tensors="pt").input_features.to(dev, dtype)
            with torch.no_grad():
                out = model.generate(feats, language=a.language, task="transcribe", max_new_tokens=440)
            if dev == "cuda":
                torch.cuda.synchronize()
            for txt in proc.batch_decode(out, skip_special_tokens=True):
                clean = collapse_loops(txt.strip())
                if clean:
                    all_texts.append(clean)

        t_inf = time.perf_counter() - t_inf0
        rtf = t_inf / dur if dur > 0 else 0
        speed_x = dur / t_inf if t_inf > 0 else 0
        print(f"[OpenThai2.1 ROCm] {os.path.basename(f)}: audio={dur:.2f}s infer={t_inf:.2f}s ({speed_x:.2f}x real-time, RTF={rtf:.3f})", file=sys.stderr)
        print(f"{f}\t{' '.join(all_texts)}")


if __name__ == "__main__":
    main()
