"""Rank narrator voices by clarity, open source only:
faster-whisper (medium.en) word error rate vs the script, and torchaudio SQUIM objective (estimated STOI = how
intelligible, PESQ = how clean). Output: voice_eval.csv"""
import json, re, csv, glob, os
import torch, torchaudio
from faster_whisper import WhisperModel
import jiwer
D = "tools/voice_samples"
m = json.load(open(f"{D}/meta.json")); ref = m["text"]
norm = lambda s: " ".join(re.sub(r"[^a-z' ]", " ", s.lower()).split())
wm = WhisperModel("medium.en", device="cpu", compute_type="int8")
sq = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model()
rows = []
for f in sorted(glob.glob(f"{D}/*.mp3")):
    v = os.path.basename(f)[:-4]
    import subprocess, numpy as np
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", f, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    audio = np.frombuffer(pcm, dtype=np.float32)
    segs, _ = wm.transcribe(audio, beam_size=5, temperature=0)
    hyp = " ".join(s.text for s in segs)
    w = jiwer.wer(norm(ref), norm(hyp))
    wav = torch.from_numpy(audio.copy()).unsqueeze(0)
    with torch.no_grad():
        stoi, pesq, sisdr = sq(wav[:, :16000 * 20])
    rows.append({"voice": v, "wer_pct": round(w * 100, 1), "stoi": round(stoi.item(), 3), "pesq": round(pesq.item(), 2),
                 "si_sdr": round(sisdr.item(), 1), "seconds": m["dur"].get(v), "heard": hyp})
    print(rows[-1], flush=True)
rows.sort(key=lambda r: (r["wer_pct"], -r["stoi"], -r["pesq"]))
with open("voice_eval.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
