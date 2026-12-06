"""One-off (Ivy 2026-12-05): 10 NEW natural storyteller voices, all original (no real person's voice is copied).
Step 1 (this file, --design): Qwen3-TTS 1.7B VoiceDesign (Apache-2.0) makes each voice from a text description.
Step 2 (--chatterbox, separate venv): Chatterbox (MIT) re-reads the same text using each designed clip as the
voice reference, with its "exaggeration" knob turned up for a more expressive storytelling tone.
Step 3 (--score): UTMOS22 naturalness (1-5) + Whisper word error rate. No keys needed.
Writes tools/voice_samples3/*.mp3 + scores.csv (committed back by the workflow)."""
import os, sys, time, csv, subprocess, traceback, json, glob
import numpy as np, soundfile as sf
OUT = "tools/voice_samples3"; os.makedirs(OUT, exist_ok=True)
TEXT = ("Every morning, Milo sleeps on Sara's bed. But today, Milo is not there, and the window is open! "
        "\"Milo? Where are you?\" Sara looks under the bed. She looks in the kitchen. "
        "\"Oh no,\" she says quietly. \"My cat is lost.\"")
STYLE = (" She reads slowly and clearly for young English learners, with natural pauses between sentences, "
         "real feeling in her voice, a little surprise at the open window and gentle worry at the end.")
VOICES = {   # all American English (Ivy's rule); descriptions only, no reference to any real person
    "f_warm_mom":       "A warm, gentle American woman in her thirties reading a bedtime story to young children, soft and smiling.",
    "f_bright_teacher": "A cheerful young American female kindergarten teacher, bright and lively, very clear pronunciation.",
    "f_grandma":        "A kind elderly American grandmother telling a fairy tale by the fireplace, slow, soft, slightly husky and very warm.",
    "f_calm_narrator":  "A calm, soothing American woman audiobook narrator in her twenties, smooth and even, with gentle emotion.",
    "f_playful":        "A playful, animated young American woman telling a story with a sense of wonder, lively and expressive.",
    "f_classic":        "A confident, warm American woman in her forties with a rich, slightly low voice, a classic fairy-tale narrator.",
    "m_warm_dad":       "A friendly American man in his thirties reading a bedtime story to his kids, warm, relaxed and gentle.",
    "m_grandpa":        "A kind old American grandfather with a deep, slow, cozy storytelling voice.",
    "m_young_teacher":  "An energetic young American male teacher, clear and friendly, expressive and fun.",
    "m_deep_narrator":  "A calm American man audiobook narrator with a deep, smooth voice and a measured pace.",
}
LIMIT_S = float(os.environ.get("LIMIT_MIN", "110")) * 60
T0 = time.time()


def mp3(name):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{OUT}/{name}.wav", "-b:a", "96k", f"{OUT}/{name}.mp3"])


def log(row):
    with open(f"{OUT}/made.jsonl", "a") as f: f.write(json.dumps(row) + "\n")


def design():
    import torch
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.bfloat16)
    only = os.environ.get("VOICE")
    for name, desc in VOICES.items():
        if only and name != only: continue
        if time.time() - T0 > LIMIT_S:
            print("time limit reached, stop designing", flush=True); break
        try:
            t = time.time()
            st = STYLE if name.startswith("f_") else STYLE.replace(" She ", " He ").replace("her voice", "his voice")
            wavs, sr = m.generate_voice_design(text=TEXT, language="English", instruct=desc + st)
            wav = np.asarray(wavs[0], dtype=np.float32)
            sf.write(f"{OUT}/qwen_{name}.wav", wav, sr); mp3(f"qwen_{name}")
            log({"voice": f"qwen_{name}", "secs_to_make": round(time.time() - t, 1), "audio_s": round(len(wav) / sr, 1)})
            print("made", name, round(time.time() - t), "s", flush=True)
        except Exception:
            traceback.print_exc()


def chatterbox():
    import torch, torchaudio as ta
    from chatterbox.tts import ChatterboxTTS
    m = ChatterboxTTS.from_pretrained(device="cpu")
    for name in VOICES:
        ref = f"{OUT}/qwen_{name}.wav"
        if not os.path.exists(ref) or time.time() - T0 > LIMIT_S:
            continue
        try:
            t = time.time()
            wav = m.generate(TEXT, audio_prompt_path=ref, exaggeration=0.65, cfg_weight=0.35)
            ta.save(f"{OUT}/cbx_{name}.wav", wav, m.sr); mp3(f"cbx_{name}")
            log({"voice": f"cbx_{name}", "secs_to_make": round(time.time() - t, 1), "audio_s": round(wav.shape[-1] / m.sr, 1)})
            print("made cbx", name, round(time.time() - t), "s", flush=True)
        except Exception:
            traceback.print_exc()


def score():
    import torch, librosa, jiwer, re
    from faster_whisper import WhisperModel
    rows = [json.loads(l) for l in open(f"{OUT}/made.jsonl")] if os.path.exists(f"{OUT}/made.jsonl") else []
    # Kokoro baseline (current voice) for comparison, made once
    try:
        if os.environ.get("VOICE", "f_warm_mom") != "f_warm_mom": raise RuntimeError("baseline made by another job")
        from kokoro_onnx import Kokoro
        base = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
        for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
            if not os.path.exists(f): subprocess.run(["curl", "-sSL", "-o", f, f"{base}/{f}"])
        k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
        wav, sr = k.create(TEXT, voice="af_sarah", speed=0.8, lang="en-us")
        sf.write(f"{OUT}/kokoro_af_sarah.wav", wav, sr); mp3("kokoro_af_sarah")
        rows.append({"voice": "kokoro_af_sarah", "secs_to_make": 0, "audio_s": round(len(wav) / sr, 1)})
    except Exception:
        traceback.print_exc()
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True, skip_validation=True)
    wm = WhisperModel("small.en", device="cpu", compute_type="int8")
    norm = lambda s: re.sub(r"[^a-z' ]", " ", s.lower()).split()
    for r in rows:
        try:
            y, _ = librosa.load(f"{OUT}/{r['voice']}.wav", sr=16000)
            r["utmos"] = round(float(utmos(torch.tensor(y).unsqueeze(0), 16000).item()), 3)
            seg, _ = wm.transcribe(y.astype(np.float32), language="en")
            r["wer"] = round(jiwer.wer(" ".join(norm(TEXT)), " ".join(norm(" ".join(s.text for s in seg)))), 3)
        except Exception:
            traceback.print_exc()
    rows.sort(key=lambda r: -r.get("utmos", 0))
    with open(f"{OUT}/scores_{os.environ.get('VOICE', 'all')}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["voice", "utmos", "wer", "audio_s", "secs_to_make"]); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in w.fieldnames})
    with open(f"{OUT}/voices.json", "w") as f: json.dump(VOICES, f, indent=1)
    for f in glob.glob(f"{OUT}/*.wav"): os.remove(f)


if __name__ == "__main__":
    {"--design": design, "--chatterbox": chatterbox, "--score": score}[sys.argv[1]]()
