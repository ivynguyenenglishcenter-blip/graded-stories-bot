"""Measure what the most-watched English-story Shorts do (open source only, no key, no login):
yt-dlp (find + download low resolution), PySceneDetect (picture changes), faster-whisper (speech speed),
Tesseract OCR (words on screen), ffmpeg (loudness). Output: bench/shorts.csv + bench/summary.json."""
import os, re, sys, json, csv, glob, subprocess, statistics as st, collections

OUT = "bench"; os.makedirs(f"{OUT}/v", exist_ok=True)
SEEDS = ["learn english through story shorts", "english story for beginners shorts", "short english story shorts",
         "english listening practice story shorts", "graded reader english shorts", "easy english story shorts",
         "english story for kids shorts", "english vocabulary story shorts"]
KNOWN = ["https://www.youtube.com/@EnglishAvenuee/shorts"]
N_VIDEOS = int(os.environ.get("N_VIDEOS", "40"))


def ytj(args, t=240):
    r = subprocess.run([sys.executable, "-m", "yt_dlp", "-J", "--no-warnings", "--quiet", *args],
                       capture_output=True, text=True, timeout=t)
    if r.returncode:
        print("yt-dlp:", r.stderr.strip()[-200:], flush=True)
        return {}
    return json.loads(r.stdout or "{}")


cands, chans = {}, collections.Counter()
for q in SEEDS:
    for e in (ytj(["--flat-playlist", f"ytsearch40:{q}"]).get("entries") or []):
        u = e.get("url") or ""
        if "/shorts/" in u or (e.get("duration") or 999) <= 75:
            cands[e["id"]] = e; chans[e.get("channel_id")] += 1
print("search shorts:", len(cands), flush=True)
urls = KNOWN + [f"https://www.youtube.com/channel/{c}/shorts" for c, _ in chans.most_common(10) if c]
for u in urls:
    d = ytj(["--flat-playlist", "--playlist-end", "60", u])
    for e in d.get("entries") or []:
        e.setdefault("channel", d.get("channel") or d.get("title")); cands[e["id"]] = e
print("all candidates:", len(cands), flush=True)
top = sorted([e for e in cands.values() if (e.get("view_count") or 0) >= 10000], key=lambda e: -(e.get("view_count") or 0))
# at most 6 per channel so one channel does not decide everything
per, pick = collections.Counter(), []
for e in top:
    k = e.get("channel") or e.get("channel_id")
    if per[k] < 6:
        pick.append(e); per[k] += 1
    if len(pick) >= N_VIDEOS:
        break
print("picked:", len(pick), flush=True)

from scenedetect import detect, AdaptiveDetector, ContentDetector
from faster_whisper import WhisperModel
import pytesseract
from PIL import Image
wm = WhisperModel("base.en", device="cpu", compute_type="int8")
rows = []
for e in pick:
    vid = e["id"]; f = f"{OUT}/v/{vid}.mp4"
    if not os.path.exists(f):
        subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f", "worst[height>=360][ext=mp4]/worst[ext=mp4]/worst",
                        "-o", f, f"https://www.youtube.com/shorts/{vid}"], timeout=300)
    if not os.path.exists(f):
        continue
    try:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f],
                                   capture_output=True, text=True).stdout.strip())
        cuts = [s[0].get_seconds() for s in detect(f, AdaptiveDetector())][1:]
        cuts_c = [s[0].get_seconds() for s in detect(f, ContentDetector(threshold=22))][1:]
        cuts = sorted(set(round(c, 1) for c in cuts + cuts_c))
        segs, _ = wm.transcribe(f, beam_size=1, vad_filter=True)
        segs = list(segs)
        words = sum(len(s.text.split()) for s in segs)
        speech = sum(s.end - s.start for s in segs) or 1
        first_word = segs[0].start if segs else None
        ocr = []
        for t in range(1, int(dur), 3):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(t), "-i", f, "-frames:v", "1", f"{OUT}/fr.png"])
            if os.path.exists(f"{OUT}/fr.png"):
                txt = pytesseract.image_to_string(Image.open(f"{OUT}/fr.png").convert("L"))
                ocr.append(len(re.findall(r"[A-Za-z]{2,}", txt)))
        loud = subprocess.run(["ffmpeg", "-hide_banner", "-i", f, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
        m = re.findall(r"I:\s+(-?[\d.]+) LUFS", loud)
        gaps = [b - a for a, b in zip([0] + cuts, cuts + [dur])]
        rows.append({"id": vid, "channel": e.get("channel"), "title": (e.get("title") or "")[:80], "views": e.get("view_count"),
                     "duration_s": round(dur, 1), "picture_changes": len(cuts),
                     "avg_shot_s": round(dur / (len(cuts) + 1), 1), "longest_shot_s": round(max(gaps), 1),
                     "first_change_s": round(cuts[0], 1) if cuts else None,
                     "words_per_min": round(words / speech * 60), "first_word_s": round(first_word, 1) if first_word is not None else None,
                     "words_on_screen": round(st.median(ocr), 0) if ocr else None,
                     "loudness_lufs": float(m[-1]) if m else None})
        print(rows[-1], flush=True)
    except Exception as ex:
        print("skip", vid, ex, flush=True)
    try: os.remove(f)
    except Exception: pass

with open(f"{OUT}/shorts.csv", "w", newline="", encoding="utf-8") as fh:
    if rows:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = {"n": len(rows)}
for k in ("duration_s", "picture_changes", "avg_shot_s", "longest_shot_s", "first_change_s", "words_per_min",
          "first_word_s", "words_on_screen", "loudness_lufs"):
    v = sorted(r[k] for r in rows if r.get(k) is not None)
    if v:
        summ[k] = {"p25": v[len(v) // 4], "median": st.median(v), "p75": v[3 * len(v) // 4]}
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
