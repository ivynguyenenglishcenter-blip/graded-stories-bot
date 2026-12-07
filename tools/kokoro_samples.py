"""Same A1 text with every Kokoro voice the pipeline uses (for Ivy's review page)."""
import os, subprocess, soundfile as sf
from kokoro_onnx import Kokoro
TEXT = ("Every morning, Milo sleeps on Sara's bed. But today, Milo is not there, and the window is open! "
        "\"Milo? Where are you?\" Sara looks under the bed. She looks in the kitchen. "
        "\"Oh no,\" she says quietly. \"My cat is lost.\"")
V = ["af_sarah", "af_kore", "am_adam", "am_fenrir", "af_bella", "af_aoede", "af_alloy", "af_nova", "af_sky", "af_jessica",
     "af_river", "af_nicole", "am_michael", "am_echo", "am_eric", "am_liam", "am_puck", "am_santa", "am_onyx"]
base = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
    if not os.path.exists(f): subprocess.run(["curl", "-sSL", "-o", f, f"{base}/{f}"], check=True)
k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin"); os.makedirs("listen/kokoro", exist_ok=True)
for v in V:
    w, sr = k.create(TEXT, voice=v, speed=0.8, lang="en-us")
    sf.write(f"listen/kokoro/{v}.wav", w, sr)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"listen/kokoro/{v}.wav", "-b:a", "64k", f"listen/kokoro/{v}.mp3"])
    os.remove(f"listen/kokoro/{v}.wav")
print("kokoro samples:", len(V))
