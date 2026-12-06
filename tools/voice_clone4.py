"""One-off (Ivy 2026-12-05): clone the voices of IEC teachers who AGREED to have their voice cloned for
Graded Stories. Their recordings live only in Ivy's Drive (pipeline/voice_refs); nothing is committed to git.
--scan   : Whisper finds the language and the cleanest 10-15 s stretch of English speech in each recording
--qwen   : Qwen3-TTS 1.7B Base (Apache-2.0) clones each voice from that clip (+ its transcript)
--cbx    : Chatterbox (MIT) clones each voice from the same clip (run in its own venv)
--score  : UTMOS22 naturalness (1-5), Whisper word error rate, English-likeness of the output
Everything is written to ./vc_out, which the workflow copies to Drive (pipeline/voice_clone_samples)."""
import os, sys, json, glob, time, subprocess, traceback, csv
import numpy as np, soundfile as sf
REF, OUT = "vc_refs", "vc_out"; os.makedirs(OUT, exist_ok=True)
TEXT = ("Every morning, Milo sleeps on Sara's bed. But today, Milo is not there, and the window is open! "
        "\"Milo? Where are you?\" Sara looks under the bed. She looks in the kitchen. "
        "\"Oh no,\" she says quietly. \"My cat is lost.\"")


def mp3(base):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{base}.wav", "-b:a", "96k", f"{base}.mp3"])


def scan():
    from faster_whisper import WhisperModel
    wm = WhisperModel("small", device="cpu", compute_type="int8")
    info_all = {}
    only = os.environ.get("TEACHER")
    for src in sorted(glob.glob(f"{REF}/*.m4a")):
        name = os.path.splitext(os.path.basename(src))[0]
        if only and name != only: continue
        wav = f"{REF}/{name}_16k.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000", wav], check=True)
        y, sr = sf.read(wav); y = y.astype(np.float32); dur = len(y) / sr
        langs = []
        for st in np.linspace(20, max(20, dur - 40), 6).astype(int):
            _, inf = wm.transcribe(y[st * sr:(st + 30) * sr], beam_size=1, without_timestamps=True)
            langs.append([int(st), inf.language, round(inf.language_probability, 2)])
        segs, _ = wm.transcribe(y, language="en", vad_filter=True, word_timestamps=False)
        segs = [s for s in segs]
        # 2026-12-06: one recording can hold several teachers (narrator + character voices). Ivy: the file is named
        # after the NARRATOR = the main voice. Cluster speakers (SpeechBrain ECAPA, Apache-2.0); narrator = most speech.
        spk = [0] * len(segs); narr_share = 1.0
        try:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
            from sklearn.cluster import AgglomerativeClustering
            enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="/tmp/ecapa")
            idx = [i for i, sg in enumerate(segs) if sg.end - sg.start >= 1.0]
            if len(idx) >= 3:
                embs = []
                for i in idx:
                    a = y[int(segs[i].start * sr):int(segs[i].end * sr)]
                    e = enc.encode_batch(torch.tensor(a).unsqueeze(0)).squeeze().numpy()
                    embs.append(e / np.linalg.norm(e))
                lab = AgglomerativeClustering(n_clusters=None, distance_threshold=0.75, metric="cosine",
                                              linkage="average").fit_predict(np.array(embs))
                dur = {}
                for i, l in zip(idx, lab): dur[l] = dur.get(l, 0) + segs[i].end - segs[i].start
                narr = max(dur, key=dur.get); narr_share = dur[narr] / sum(dur.values())
                spk = [-1] * len(segs)
                for i, l in zip(idx, lab): spk[i] = 0 if l == narr else 1
        except Exception:
            traceback.print_exc()
        # best window: consecutive English segments, 9-16 s, highest mean log-prob, no long gaps
        best, cand = None, []
        for i in range(len(segs)):
            if spk[i] != 0: continue
            j, txt, lp = i, [], []
            while j < len(segs) and segs[j].end - segs[i].start <= 16:
                if j > i and segs[j].start - segs[j - 1].end > 1.2: break
                if spk[j] != 0: break                      # narrator only
                txt.append(segs[j].text.strip()); lp.append(segs[j].avg_logprob); j += 1
                L = segs[j - 1].end - segs[i].start
                if L >= 9 and max(s.no_speech_prob for s in segs[i:j]) < 0.3:
                    cand.append((float(np.mean(lp)), segs[i].start, segs[j - 1].end, " ".join(txt)))
        cand.sort(reverse=True)
        if cand:
            lp, a, b, t = cand[0]
            a, b = max(0, a - 0.15), min(dur, b + 0.25)
            hi = f"{REF}/{name}_hi.wav"
            # 2026-12-05: several recordings have music under the voice -> Demucs (MIT) keeps only the vocals
            raw = f"{REF}/{name}_raw.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ss", f"{a:.2f}", "-to", f"{b:.2f}",
                            "-ar", "44100", raw], check=True)
            voc = raw
            try:
                subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", f"{REF}/sep", raw], check=True)
                voc = f"{REF}/sep/htdemucs/{name}_raw/vocals.wav"
            except Exception:
                traceback.print_exc()
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", voc,
                            "-ac", "1", "-ar", "24000", "-af", "highpass=f=70,loudnorm=I=-20:TP=-2", hi], check=True)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", hi, "-b:a", "96k", f"{OUT}/ref_{name}.mp3"])
            best = {"start": round(a, 2), "end": round(b, 2), "logprob": round(lp, 3), "text": t}
        fr = y[: len(y) // 800 * 800].reshape(-1, 800); fr = np.sqrt((fr ** 2).mean(1))
        snr = 20 * np.log10(np.percentile(fr, 90) / max(np.percentile(fr, 5), 1e-6))
        speech = sum(s.end - s.start for s in segs)
        info_all[name] = {"minutes": round(dur / 60, 1), "speech_min": round(speech / 60, 1), "snr_db": round(float(snr), 1), "narrator_share": round(narr_share, 2),
                          "languages_by_window": langs, "ref": best,
                          "transcript_head": " ".join(s.text.strip() for s in segs[:25])[:900]}
        print(name, "scanned:", round(dur / 60, 1), "min", flush=True)
    json.dump(info_all, open(f"{OUT}/scan_{only or 'all'}.json", "w"), indent=1, ensure_ascii=False)


def refs():
    info = {}
    for f in glob.glob(f"{OUT}/scan_*.json"): info.update(json.load(open(f)))
    return [(n, f"{REF}/{n}_hi.wav", v["ref"]["text"]) for n, v in info.items() if v.get("ref")]


def qwen():
    import torch
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.bfloat16)
    for name, ref, rtxt in refs():
        try:
            t = time.time()
            wavs, sr = m.generate_voice_clone(text=TEXT, language="English", ref_audio=ref, ref_text=rtxt)
            sf.write(f"{OUT}/qwen_{name}.wav", np.asarray(wavs[0], dtype=np.float32), sr); mp3(f"{OUT}/qwen_{name}")
            print("qwen", name, round(time.time() - t), "s", flush=True)
        except Exception:
            traceback.print_exc()


def cbx():
    import torchaudio as ta
    from chatterbox.tts import ChatterboxTTS
    m = ChatterboxTTS.from_pretrained(device="cpu")
    for name, ref, _ in refs():
        for tag, ex, cfg in (("cbx_expr", 0.7, 0.35),):
            try:
                t = time.time()
                wav = m.generate(TEXT, audio_prompt_path=ref, exaggeration=ex, cfg_weight=cfg)
                ta.save(f"{OUT}/{tag}_{name}.wav", wav, m.sr); mp3(f"{OUT}/{tag}_{name}")
                print(tag, name, round(time.time() - t), "s", flush=True)
            except Exception:
                traceback.print_exc()


def score():
    import torch, librosa, jiwer, re
    from faster_whisper import WhisperModel
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True, skip_validation=True)
    wm = WhisperModel("small", device="cpu", compute_type="int8")
    norm = lambda s: re.sub(r"[^a-z' ]", " ", s.lower()).split()
    rows = []
    for p in sorted(glob.glob(f"{OUT}/*.wav")):
        y, _ = librosa.load(p, sr=16000)
        r = {"file": os.path.basename(p)[:-4], "audio_s": round(len(y) / 16000, 1)}
        try:
            r["utmos"] = round(float(utmos(torch.tensor(y).unsqueeze(0), 16000).item()), 3)
            seg, inf = wm.transcribe(y.astype(np.float32))
            r["english_prob"] = round(inf.language_probability if inf.language == "en" else 0.0, 2)
            r["wer"] = round(jiwer.wer(" ".join(norm(TEXT)), " ".join(norm(" ".join(s.text for s in seg)))), 3)
        except Exception:
            traceback.print_exc()
        rows.append(r); os.remove(p)
    with open(f"{OUT}/scores_{os.environ.get('TEACHER', 'all')}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "utmos", "wer", "english_prob", "audio_s"]); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print("scored", len(rows), "files", flush=True)


if __name__ == "__main__":
    {"--scan": scan, "--qwen": qwen, "--cbx": cbx, "--score": score}[sys.argv[1]]()
