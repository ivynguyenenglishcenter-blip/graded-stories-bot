"""One-off (Ivy 2026-12-05): find more natural, human-like FREE open-source voices than Kokoro.
Same A1 passage read by: Orpheus 3B (Apache-2.0, llama.cpp on CPU), Qwen3-TTS 0.6B CustomVoice (Apache-2.0),
and Kokoro (current, baseline). Scored with UTMOS22 (open-source naturalness predictor, 1-5) and Whisper WER.
Writes tools/voice_samples2/*.mp3 + scores.csv (committed back by the workflow). No keys needed."""
import os, sys, time, csv, subprocess, traceback
import numpy as np, soundfile as sf
OUT = "tools/voice_samples2"; os.makedirs(OUT, exist_ok=True)
TEXT = ("Every morning, Milo sleeps on Sara's bed. But today, Milo is not there, and the window is open! "
        "\"Milo? Where are you?\" Sara looks under the bed. She looks in the kitchen. "
        "\"Oh no,\" she says quietly. \"My cat is lost.\"")
res = []

def save(name, wav, sr, secs):
    p = f"{OUT}/{name}.wav"; sf.write(p, wav, sr)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", p, "-b:a", "96k", f"{OUT}/{name}.mp3"])
    res.append({"voice": name, "secs_to_make": round(secs, 1), "audio_s": round(len(wav) / sr, 1)})
    print("made", name, round(secs, 1), "s", flush=True)

# 1) Kokoro baseline (current engine)
try:
    from kokoro_onnx import Kokoro
    base = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
    for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        if not os.path.exists(f):
            subprocess.run(["curl", "-sSL", "-o", f, f"{base}/{f}"])
    k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
    for v in ("af_sarah", "am_adam"):
        t = time.time(); wav, sr = k.create(TEXT, voice=v, speed=0.8, lang="en-us"); save(f"kokoro_{v}", wav, sr, time.time() - t)
except Exception:
    traceback.print_exc()

# 2) Orpheus 3B, Q4 GGUF on CPU (orpheus-cpp)
try:
    from orpheus_cpp import OrpheusCpp
    orp = OrpheusCpp(verbose=False, lang="en")
    for v in ("tara", "leah", "jess", "leo", "dan", "zac"):
        t = time.time()
        sr, wav = orp.tts(TEXT, options={"voice_id": v})
        wav = np.asarray(wav).squeeze().astype(np.float32)
        if wav.dtype != np.float32 or np.abs(wav).max() > 2: wav = wav / 32768.0
        save(f"orpheus_{v}", wav, sr, time.time() - t)
except Exception:
    traceback.print_exc()

# 3) Qwen3-TTS 0.6B CustomVoice (English speakers) on CPU
try:
    import torch
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", device_map="cpu", dtype=torch.float32)
    print("qwen speakers:", m.get_supported_speakers(), flush=True)
    for v in ("Aiden", "Ryan"):
        t = time.time()
        wavs, sr = m.generate_custom_voice(text=TEXT, language="English", speaker=v,
                                           instruct="Read slowly and warmly, like telling a story to children.")
        save(f"qwen3_{v}", np.asarray(wavs[0], dtype=np.float32), sr, time.time() - t)
except Exception:
    traceback.print_exc()

# scores: UTMOS22 (naturalness 1-5) + Whisper word error rate
try:
    import torch, librosa, jiwer, re
    from faster_whisper import WhisperModel
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    wm = WhisperModel("small.en", device="cpu", compute_type="int8")
    norm = lambda s: re.sub(r"[^a-z' ]", " ", s.lower()).split()
    for r in res:
        y, _ = librosa.load(f"{OUT}/{r['voice']}.wav", sr=16000)
        r["utmos"] = round(float(utmos(torch.tensor(y).unsqueeze(0), 16000).item()), 3)
        seg, _ = wm.transcribe(f"{OUT}/{r['voice']}.wav")
        r["wer"] = round(jiwer.wer(" ".join(norm(TEXT)), " ".join(norm(" ".join(s.text for s in seg)))), 3)
        os.remove(f"{OUT}/{r['voice']}.wav")
except Exception:
    traceback.print_exc()
res.sort(key=lambda r: -r.get("utmos", 0))
with open(f"{OUT}/scores.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["voice", "utmos", "wer", "audio_s", "secs_to_make"]); w.writeheader()
    for r in res: w.writerow({k: r.get(k, "") for k in w.fieldnames})
print(open(f"{OUT}/scores.csv").read())
