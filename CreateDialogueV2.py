import os
import io
import re
import json
import time
import random
import platform
import subprocess
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.exceptions import RequestException
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

from pydub import AudioSegment

# ============================
# CONFIG
# ============================
# Prefer env var for safety; fallback if needed
api_key = os.getenv("ELEVENLABS_API_KEY", "YourElevenLabAPIKeyGoesHere")  # <-- put your key or set env var
output_base_dir = "."        # root for saving audio (AudioPath is relative to this)
max_concurrent_calls = 5     # parallel calls (5 is a stable sweet spot)
target_dBFS = -18.0          # target average loudness
force_ogg_output = True      # if JSON path isn't .ogg, force saving to .ogg (doesn't edit JSON)

# HTTP & retry
ELEVEN_URL_TMPL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
REQUEST_TIMEOUT = (10, 300)  # (connect, read) -> allow long synth responses
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 2.0
BACKOFF_BASE = 1.6
BACKOFF_JITTER = 0.25

# Ask for MP3 and will later convert to ogg 
headers = {
    "xi-api-key": api_key,
    "Content-Type": "application/json",
    "Accept": "audio/mpeg"
}
voice_settings = {
    "stability": 0.5,
    "similarity_boost": 0.75
}
# Set your voice model
model_id = "eleven_v3"

# ============================
# SESSION (keep-alive + retries)
# ============================
def make_session(total_retries=5, backoff_factor=0.6, pool_connections=50, pool_maxsize=50):
    s = requests.Session()
    retry = Retry(
        total=total_retries,
        connect=total_retries,
        read=total_retries,
        status=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(['GET', 'POST']),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=pool_connections, pool_maxsize=pool_maxsize)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"Connection": "keep-alive"})
    return s

SESSION = make_session()

# ============================
# HELPERS
# ============================
def verify_ogg(path):
    """Quick OGG sanity check (magic header + optional ffprobe Vorbis stream check)."""
    try:
        with open(path, "rb") as f:
            head = f.read(4)
        if head != b"OggS":
            return False
    except Exception:
        return False

    if not shutil.which("ffprobe"):
        return True  # header looks fine; accept
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_name,channels,sample_rate",
             "-of", "json", path],
            capture_output=True, text=True, check=True
        )
        info = json.loads(proc.stdout or "{}")
        st = (info.get("streams") or [{}])[0]
        return st.get("codec_name") == "vorbis"
    except Exception:
        return False

def atomic_write_bytes(target_path, data_bytes):
    """Write to a temp file in the same folder, then move atomically into place."""
    folder = os.path.dirname(target_path) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=folder, prefix=".part_", suffix=".ogg")
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(data_bytes)
        shutil.move(tmp_path, target_path)  # atomic on same filesystem
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass

def flush_dns():
    """Windows-only best-effort DNS flush, used on failures before retry."""
    try:
        if platform.system().lower().startswith("win"):
            print("🔄 Flushing DNS (Windows)...")
            subprocess.run(["ipconfig", "/flushdns"], capture_output=True, text=True, check=False)
    except Exception as e:
        print(f"⚠️ DNS flush failed: {e}")

_stage_dir_pat = re.compile(r"\*[^\*]+\*")   # *sigh*, *sniff*, etc.
_brace_meta_pat = re.compile(r"\{[^{}]*\}")  # {Portrait:...}, {Farmer_Name}, tokens
_space_before_punct = re.compile(r"\s+([,!.?;:])")
_percent_token_pat = re.compile(r"(?<!\d)%(?:[A-Za-z_][A-Za-z0-9_]*)(?:'s)?")

def clean_display_text(s):
    """Strip stage directions, metadata, and %tokens; squish whitespace; tidy punctuation spacing."""
    if not s:
        return ""
    s = _brace_meta_pat.sub("", s)     # { ... }
    s = _stage_dir_pat.sub("", s)      # * ... *
    s = _percent_token_pat.sub("", s)  # %farm, %noun, %kid1, %adj, etc.
    s = s.replace("…", "...")
    s = _space_before_punct.sub(r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def match_target_amplitude(seg, target_dbfs):
    """Gain-match to target dBFS; guard against -inf for silent clips."""
    if seg.duration_seconds == 0:
        return seg
    current = seg.dBFS if seg.dBFS != float("-inf") else -90.0
    change = target_dbfs - current
    return seg.apply_gain(change)

def ensure_ogg_path(path):
    root, _ = os.path.splitext(path)
    return root + ".ogg"

def load_audio_from_bytes(b):
    """Try MP3 first (per Accept), then WAV as fallback."""
    bio = io.BytesIO(b)
    try:
        return AudioSegment.from_file(bio, format="mp3")
    except Exception:
        bio.seek(0)
        return AudioSegment.from_file(bio, format="wav")

def backoff_sleep(attempt, retry_after):
    """Respect Retry-After, else exponential backoff with jitter."""
    if retry_after is not None:
        try:
            ra = float(retry_after)
        except Exception:
            ra = 1.0
        time.sleep(min(max(ra, 0.5), 20.0))
    else:
        delay = (BACKOFF_BASE ** attempt) + (BACKOFF_JITTER * (2 * random.random() - 1))
        time.sleep(min(max(delay, 0.75), 8.0))

# ============================
# ELEVENLABS CALL (atomic saves; only on success)
# ============================
FAILED_ITEMS = []  # list of tuples: (out_ogg_path, voice_id, text)

def synth_to_ogg(text, out_ogg_path, voice_id):
    """ElevenLabs TTS → normalize → OGG. Only save if fully successful (atomic)."""
    if os.path.exists(out_ogg_path):
        print(f"⏩ Skipping (already exists): {out_ogg_path}")
        return True

    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": voice_settings
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = SESSION.post(
                ELEVEN_URL_TMPL.format(voice_id=voice_id),
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )
        except RequestException as e:
            print(f"⚠️ Network error (attempt {attempt}/{MAX_RETRIES}): {e}")
            if attempt < MAX_RETRIES:
                flush_dns()
                time.sleep(RETRY_SLEEP_SECONDS)
                continue
            print("❌ Giving up after retries.")
            FAILED_ITEMS.append((out_ogg_path, voice_id, text))
            return False

        # Success path
        if resp.status_code == 200 and resp.content:
            try:
                seg = load_audio_from_bytes(resp.content)
                seg = seg.set_channels(1).set_sample_width(2).set_frame_rate(44100)
                seg = match_target_amplitude(seg, target_dBFS)

                # Export to memory, then atomic write
                bio = io.BytesIO()
                seg.export(bio, format="ogg", codec="libvorbis", parameters=["-q:a", "5"])
                data = bio.getvalue()
                atomic_write_bytes(out_ogg_path, data)

                # Verify container/codec
                if not verify_ogg(out_ogg_path):
                    print(f"❌ Verification failed (not valid OGG/Vorbis): {out_ogg_path}")
                    try:
                        os.remove(out_ogg_path)
                    except Exception:
                        pass
                    FAILED_ITEMS.append((out_ogg_path, voice_id, text))
                    return False

                print(f"✅ Saved OGG: {out_ogg_path}")
                return True

            except Exception as e:
                print(f"❌ Decode/export failed for '{out_ogg_path}': {e}")
                try:
                    if os.path.exists(out_ogg_path):
                        os.remove(out_ogg_path)
                except Exception:
                    pass
                FAILED_ITEMS.append((out_ogg_path, voice_id, text))
                return False

        # Handle server errors
        retry_after = resp.headers.get("Retry-After")
        if resp.status_code in (429, 500, 502, 503, 504):
            if attempt < MAX_RETRIES:
                print(f"⏳ Server {resp.status_code}; retrying (attempt {attempt}/{MAX_RETRIES})...")
                flush_dns()
                backoff_sleep(attempt, retry_after)
                continue
        else:
            # Other non-200s
            sample = (resp.text or "")[:400]
            print(f"❌ ElevenLabs error {resp.status_code}: {sample}")

        if attempt < MAX_RETRIES:
            flush_dns()
            time.sleep(RETRY_SLEEP_SECONDS)
            continue

        print("❌ Giving up after retries.")
        FAILED_ITEMS.append((out_ogg_path, voice_id, text))
        return False

    FAILED_ITEMS.append((out_ogg_path, voice_id, text))
    return False

# ============================
# VOICE CONFIG (Character → voice_id → json file)
# ============================
voice_config = [
     {"character": "Alex", "voice_id": "VOICEIDGOESHERE", "json": "Alex_es-ES.json"},
    {"character": "Elliott", "voice_id": "VOICEIDGOESHERE", "json": "Elliott_es-ES.json"},
    {"character": "Harvey", "voice_id": "VOICEIDGOESHERE", "json": "Harvey_es-ES.json"},
    {"character": "Sam", "voice_id": "VOICEIDGOESHERE", "json": "Sam_es-ES.json"},
    {"character": "Sebastian", "voice_id": "VOICEIDGOESHERE", "json": "Sebastian_es-ES.json"},
    {"character": "Shane", "voice_id": "VOICEIDGOESHERE", "json": "Shane_es-ES.json"},
    {"character": "Abigail", "voice_id": "VOICEIDGOESHERE", "json": "Abigail_es-ES.json"},
    {"character": "Emily", "voice_id": "VOICEIDGOESHERE", "json": "Emily_es-ES.json"},
    {"character": "Haley", "voice_id": "VOICEIDGOESHERE", "json": "Haley_es-ES.json"},
    {"character": "Leah", "voice_id": "VOICEIDGOESHERE", "json": "Leah_es-ES.json"},
    {"character": "Maru", "voice_id": "VOICEIDGOESHERE", "json": "Maru_es-ES.json"},
    {"character": "Penny", "voice_id": "VOICEIDGOESHERE", "json": "Penny_es-ES.json"},
    {"character": "Caroline", "voice_id": "VOICEIDGOESHERE", "json": "Caroline_es-ES.json"},
    {"character": "Clint", "voice_id": "VOICEIDGOESHERE", "json": "Clint_es-ES.json"},
    {"character": "Demetrius", "voice_id": "VOICEIDGOESHERE", "json": "Demetrius_es-ES.json"},
    {"character": "Dwarf", "voice_id": "VOICEIDGOESHERE", "json": "Dwarf_es-ES.json"},
    {"character": "Evelyn", "voice_id": "VOICEIDGOESHERE", "json": "Evelyn_es-ES.json"},
    {"character": "George", "voice_id": "VOICEIDGOESHERE", "json": "George_es-ES.json"},
    {"character": "Gus", "voice_id": "VOICEIDGOESHERE", "json": "Gus_es-ES.json"},
    {"character": "Jas", "voice_id": "VOICEIDGOESHERE", "json": "Jas_es-ES.json"},
    {"character": "Jodi", "voice_id": "VOICEIDGOESHERE", "json": "Jodi_es-ES.json"},
    {"character": "Kent", "voice_id": "VOICEIDGOESHERE", "json": "Kent_es-ES.json"},
    {"character": "Krobus", "voice_id": "VOICEIDGOESHERE", "json": "Krobus_es-ES.json"},
    {"character": "Leo", "voice_id": "VOICEIDGOESHERE", "json": "Leo_es-ES.json"},
    {"character": "LeoMainLand", "voice_id": "VOICEIDGOESHERE", "json": "LeoMainland_es-ES.json"},
    {"character": "Lewis", "voice_id": "VOICEIDGOESHERE", "json": "Lewis_es-ES.json"},
    {"character": "Linus", "voice_id": "VOICEIDGOESHERE", "json": "Linus_es-ES.json"},
    {"character": "Marnie", "voice_id": "VOICEIDGOESHERE", "json": "Marnie_es-ES.json"},
    {"character": "Pam", "voice_id": "VOICEIDGOESHERE", "json": "Pam_es-ES.json"},
    {"character": "Pierre", "voice_id": "VOICEIDGOESHERE", "json": "Pierre_es-ES.json"},
    {"character": "Robin", "voice_id": "VOICEIDGOESHERE", "json": "Robin_es-ES.json"},
    {"character": "Sandy", "voice_id": "VOICEIDGOESHERE", "json": "Sandy_es-ES.json"},
    {"character": "Vincent", "voice_id": "VOICEIDGOESHERE", "json": "Vincent_es-ES.json"},
    {"character": "Willy", "voice_id": "VOICEIDGOESHERE", "json": "Willy_es-ES.json"},
    {"character": "Wizard", "voice_id": "VOICEIDGOESHERE", "json": "Wizard_es-ES.json"},
    {"character": "Birdie", "voice_id": "VOICEIDGOESHERE", "json": "Birdie_es-ES.json"},
    {"character": "Bouncer", "voice_id": "VOICEIDGOESHERE", "json": "Bouncer_es-ES.json"},
    {"character": "Fizz", "voice_id": "VOICEIDGOESHERE", "json": "Fizz_es-ES.json"},
    {"character": "Gil", "voice_id": "VOICEIDGOESHERE", "json": "Gil_es-ES.json"},
    {"character": "Governor", "voice_id": "VOICEIDGOESHERE", "json": "Governor_es-ES.json"},
    {"character": "Grandpa", "voice_id": "VOICEIDGOESHERE", "json": "Grandpa_es-ES.json"},
    {"character": "Gunther", "voice_id": "VOICEIDGOESHERE", "json": "Gunther_es-ES.json"},
    {"character": "Henchman", "voice_id": "VOICEIDGOESHERE", "json": "Henchman_es-ES.json"},
    {"character": "Marlon", "voice_id": "VOICEIDGOESHERE", "json": "Marlon_es-ES.json"},
    {"character": "Morris", "voice_id": "VOICEIDGOESHERE", "json": "Morris_es-ES.json"},
    {"character": "Mister_Qi_es-ES", "voice_id": "VOICEIDGOESHERE", "json": "Mister_Qi_es-ES.json"},
    {"character": "Mr. Qi", "voice_id": "VOICEIDGOESHERE", "json": "MrQi_es-ES.json"},
    {"character": "Professor Snail", "voice_id": "VOICEIDGOESHERE", "json": "ProfessorSnail_es-ES.json"},

]

# ============================
# MAIN LOOP
# ============================
def process_json(json_path, voice_id):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"⚠️ Failed to load {json_path}: {e}")
        return 0, 0

    packs = data.get("VoicePacks", [])
    if not packs:
        print(f"🚫 No VoicePacks[] in {json_path}")
        return 0, 0

    submitted = 0
    completed = 0
    futures = []

    with ThreadPoolExecutor(max_workers=max_concurrent_calls) as executor:
        for pack in packs:
            for entry in pack.get("Entries", []):
                raw_text = entry.get("DialogueText") or ""
                text = clean_display_text(raw_text)
                if not text:
                    continue

                rel_audio = entry.get("AudioPath") or ""
                if not rel_audio:
                    continue

                target_rel = ensure_ogg_path(rel_audio) if force_ogg_output else rel_audio
                out_path = os.path.join(output_base_dir, target_rel)

                if os.path.exists(out_path):
                    print(f"⏩ Skipping (already exists): {out_path}")
                    continue

                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                futures.append(executor.submit(synth_to_ogg, text, out_path, voice_id))
                submitted += 1

        for fut in as_completed(futures):
            ok = False
            try:
                ok = bool(fut.result())
            except Exception as e:
                print(f"❌ Worker failed: {e}")
            if ok:
                completed += 1

    return submitted, completed


if __name__ == "__main__":
    total_sub = total_done = 0
    for cfg in voice_config:
        json_file = cfg["json"]
        voice_id = cfg["voice_id"]
        character = cfg["character"]

        print(f"\n🎙️ Processing {character} (voice {voice_id}) from {json_file}")
        sub, done = process_json(json_file, voice_id)
        total_sub += sub
        total_done += done
        print(f"   → Submitted: {sub}, Completed: {done}")

    # One re-queue pass for transient failures
    if FAILED_ITEMS:
        print(f"\n🔁 Re-queueing {len(FAILED_ITEMS)} failed items once...")
        to_retry = FAILED_ITEMS[:]
        FAILED_ITEMS.clear()
        for out_ogg_path, voice_id, text in to_retry:
            synth_to_ogg(text, out_ogg_path, voice_id)
            time.sleep(0.25 + random.random() * 0.25)

    # Final report
    print(f"\n✅ All done. Submitted: {total_sub}, Completed: {total_done}")
    if FAILED_ITEMS:
        print(f"❌ Still failed: {len(FAILED_ITEMS)}")
        with open("_failed.tsv", "w", encoding="utf-8") as f:
            for out_ogg_path, voice_id, text in FAILED_ITEMS:
                f.write(f"{out_ogg_path}\t{voice_id}\t{text}\n")
        print("   → Wrote _failed.tsv")
