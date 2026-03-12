# ═══════════════════════════════════════════════════════════════
# VOXAI_EN.PY — Ham Radio AI Gateway (ENGLISH)
# Baofeng UV-5R mini + BTECH APRS-K1 + Groq LLM + Piper TTS
# ═══════════════════════════════════════════════════════════════
#
# REQUIRED INSTALLS — run once before first use:
#
#   pip install faster-whisper pyaudio groq scipy numpy
#
# Piper TTS binary (not a pip package):
#   https://github.com/rhasspy/piper/releases/tag/2023.11.14-2
#   Extract to: piper\
#
# Piper English voice — place both files in piper_models\:
#   https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/high
#   en_US-lessac-high.onnx
#   en_US-lessac-high.onnx.json
#
# Whisper model — downloaded automatically to whisper_model\
# on first run, then loaded locally on all subsequent runs.
#
# Groq API key — free at https://console.groq.com
# Save key to: config/apikeys/groq_key.txt
#
# Audio routing — Voicemeeter Banana required:
#   INPUT_DEVICE_INDEX  = 3   Voicemeeter Out B1
#   OUTPUT_DEVICE_INDEX = 12  Voicemeeter Input
# ═══════════════════════════════════════════════════════════════

# ── Auto-install missing dependencies ──
import sys
import subprocess

REQUIRED = ["faster-whisper", "pyaudio", "groq", "scipy", "numpy"]

def _check_and_install(packages):
    import importlib
    import importlib.util
    pip_to_module = {
        "faster-whisper": "faster_whisper",
        "pyaudio": "pyaudio", "groq": "groq",
        "scipy": "scipy", "numpy": "numpy",
    }
    missing = [p for p in packages if importlib.util.find_spec(pip_to_module.get(p, p)) is None]
    if missing:
        print(f"Installing: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)

_check_and_install(REQUIRED)
# ── End auto-install ──

import pyaudio
import wave, struct, math, time, subprocess, tempfile
import os, re, json, threading, warnings

# Copy cublas DLLs from utils\ to ctranslate2 package dir at runtime
# Windows DLL loader finds them there reliably
_utils_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils")
try:
    import ctranslate2 as _ct2_probe
    _ct2_dir = os.path.dirname(_ct2_probe.__file__)
    import shutil, glob
    for _dll in glob.glob(os.path.join(_utils_dir, "*.dll")):
        _dst = os.path.join(_ct2_dir, os.path.basename(_dll))
        if not os.path.exists(_dst):
            shutil.copy2(_dll, _dst)
            print(f"[DLL] Copied {os.path.basename(_dll)} → ctranslate2 package dir")
except Exception as _e:
    print(f"[DLL] Copy skipped: {_e}")

import numpy as np
from scipy import signal
from groq import Groq
from faster_whisper import WhisperModel, download_model

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION — all tunable parameters in one place
# ═══════════════════════════════════════════════════════════════

# ── Station ────────────────────────────────────────────────────
CALLSIGN            = "SVVOXY"
GROQ_API_KEY        = open("config/apikeys/groq_key.txt").read().strip()

# ── Audio devices ──────────────────────────────────────────────
INPUT_DEVICE_INDEX  = 3         # Voicemeeter Out B1  (radio RX)
OUTPUT_DEVICE_INDEX = 12        # Voicemeeter Input   (radio TX)

# ── Audio recording ────────────────────────────────────────────
CHUNK               = 512      # PyAudio buffer size in samples
CHANNELS            = 1         # Mono
RECORD_RATE         = 16000     # Sample rate for recording (Hz)
SILENCE_THRESH      = 500       # RMS level below which = silence
SILENCE_SECS        = 0.8       # Seconds of silence to end recording
MIN_AUDIO_SECS      = 1.0       # Discard recordings shorter than this

# ── Transmit ───────────────────────────────────────────────────
TX_BUFFER_SECS      = 0.1       # Silence AFTER speech (tail — prevents VOX cutting end)
VOX_HOLD_SECS       = 1.0       # Melody repeats for this duration before speech (seconds)

# ── LLM ────────────────────────────────────────────────────────
GROQ_MODEL          = "llama-3.3-70b-versatile"
MAX_TOKENS          = 150       # Max tokens in LLM reply
WEB_SEARCH_ENABLED  = 1         # 1 = use compound-beta-mini with web search, 0 = off
ANNOUNCE_EVERY      = 0       # Seconds between callsign announcements (0 = disable)

# ── Whisper STT ────────────────────────────────────────────────
WHISPER_MODEL_SIZE  = "small"  # "tiny" "base" "small" "medium" "large-v2"
WHISPER_DIR         = "utils\\whisper_model"
WHISPER_BEAM_SIZE   = 1         # 1 = fastest (greedy); 5 = more accurate
WHISPER_BEST_OF     = 1         # 1 = fastest; 5 = more accurate
LANG                = "en"      # Forced language — no auto-detect

# ── Piper TTS ──────────────────────────────────────────────────
PIPER_EXE           = r"utils\piper\piper.exe"
PIPER_MODEL         = r"utils\piper_models\en_US-lessac-high.onnx"
PIPER_SPEED         = 1.2       # >1.0 = slower speech; 1.0 = normal

# ── Thinking melody ────────────────────────────────────────────
MELODY_VOLUME       = 0.12      # 0.0–1.0; volume of thinking melody on TX
MELODY_NOTE_DUR     = 0.18      # Duration of each note (seconds)
MELODY_RATE         = 22050     # Sample rate for melody output (Hz)
THINKING_SOUND_ENABLED    = 0         # 1 = play thinking melody during LLM call, 0 = off

# ── Context ────────────────────────────────────────────────────
CONTEXT_FILE        = "context_en.json"
CONTEXT_TIMEOUT_MIN = 30        # Minutes of inactivity before context resets
ROGER_BEEP_ENABLED  = 1         # 1 = play roger beep after TX, 0 = off
DTMF_ENABLED        = 1         # 1 = enable DTMF command detection, 0 = off

# ═══════════════════════════════════════════════════════════════
# END OF CONFIGURATION
# ═══════════════════════════════════════════════════════════════

FORMAT = pyaudio.paInt16

groq_client = Groq(api_key=GROQ_API_KEY)

# ── DTMF ───────────────────────────────────────────────────────
if DTMF_ENABLED:
    from dtmf import DTMFDetector, register_all

# Global Voxy active state — toggled by DTMF 0#
_voxy_active     = True
_dtmf_flush_until = 0.0   # epoch time — main loop skips audio until this passes

def _get_active() -> bool:
    return _voxy_active

def _set_active(state: bool):
    global _voxy_active
    _voxy_active = state

def _set_flush(secs: float = 4.0):
    """Call after any DTMF command fires — suppresses audio for secs seconds."""
    global _dtmf_flush_until
    import time
    _dtmf_flush_until = time.time() + secs

def _is_flushing() -> bool:
    import time
    return time.time() < _dtmf_flush_until
last_announce_time = 0.0


# ── Persistent conversation context ────────────────────────────
def load_context() -> list:
    try:
        if os.path.exists(CONTEXT_FILE):
            with open(CONTEXT_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            msgs = data.get("messages", [])
            last_ts = data.get("last_activity")
            if last_ts:
                from datetime import datetime, timedelta
                elapsed = datetime.now() - datetime.fromisoformat(last_ts)
                if elapsed > timedelta(minutes=CONTEXT_TIMEOUT_MIN):
                    print("Context expired. Starting fresh.")
                    return []
            print(f"Loaded {len(msgs)} messages from context.")
            return msgs
    except Exception as e:
        print(f"Context load error: {e}")
    return []

def save_context(messages: list):
    try:
        from datetime import datetime
        with open(CONTEXT_FILE, "w", encoding="utf-8") as f:
            json.dump({"messages": messages,
                       "last_activity": datetime.now().isoformat()},
                      f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Context save error: {e}")

conversation_history = load_context()


# ── Load Whisper ────────────────────────────────────────────────
if not os.path.exists(WHISPER_DIR) or not os.listdir(WHISPER_DIR):
    os.makedirs(WHISPER_DIR, exist_ok=True)
    print(f"Whisper model not found. Downloading {WHISPER_MODEL_SIZE}...")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
    warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
    download_model(WHISPER_MODEL_SIZE, output_dir=WHISPER_DIR)
    print("Download complete.")

print(f"Loading Whisper {WHISPER_MODEL_SIZE} from {WHISPER_DIR}...")
whisper_model = None
for _device, _compute in [("cpu", "int8_float32"), ("cpu", "int8")]:
    try:
        whisper_model = WhisperModel(WHISPER_DIR, device=_device, compute_type=_compute)
        print(f"Whisper ready — device={_device}, compute={_compute}")
        break
    except Exception as e:
        print(f"  [{_device}/{_compute}] failed: {e}")
if whisper_model is None:
    print("ERROR: Could not load Whisper model. Exiting.")
    sys.exit(1)


# ───────────────────────────────────────────────────────────────
# THINKING MELODY
# ───────────────────────────────────────────────────────────────

class ThinkingMelody:
    """Plays a looping A-minor arpeggio on TX output while AI processes."""
    NOTES = [440.00, 523.25, 659.25, 523.25, 440.00, 329.63, 440.00, 523.25]

    def __init__(self):
        self._stop   = threading.Event()
        self._thread = None

    def _melody_bytes(self) -> bytes:
        gap_dur   = 0.03
        end_pause = 0.60
        out = np.array([], dtype=np.int16)
        for i, freq in enumerate(self.NOTES):
            frames = int(MELODY_NOTE_DUR * MELODY_RATE)
            t = np.linspace(0, MELODY_NOTE_DUR, frames, endpoint=False)
            tone = np.sin(2 * np.pi * freq * t)
            fade = int(0.02 * MELODY_RATE)
            tone[:fade]  *= np.linspace(0, 1, fade)
            tone[-fade:] *= np.linspace(1, 0, fade)
            out = np.concatenate([out, (tone * MELODY_VOLUME * 32767).astype(np.int16)])
            if i < len(self.NOTES) - 1:
                out = np.concatenate([out, np.zeros(int(gap_dur * MELODY_RATE), dtype=np.int16)])
        out = np.concatenate([out, np.zeros(int(end_pause * MELODY_RATE), dtype=np.int16)])
        return out.tobytes()

    def _loop(self):
        melody = self._melody_bytes()
        chunk  = 1024
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=MELODY_RATE,
                        output=True, output_device_index=OUTPUT_DEVICE_INDEX)
        try:
            while not self._stop.is_set():
                for i in range(0, len(melody), chunk * 2):
                    if self._stop.is_set():
                        break
                    block = melody[i:i + chunk * 2]
                    if len(block) < chunk * 2:
                        block += b'\x00' * (chunk * 2 - len(block))
                    stream.write(block)
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

thinking = ThinkingMelody()


# ───────────────────────────────────────────────────────────────
# AUDIO UTILITIES
# ───────────────────────────────────────────────────────────────

def rms(data: bytes) -> float:
    count = len(data) // 2
    if count == 0:
        return 0.0
    shorts = struct.unpack(f"{count}h", data)
    return math.sqrt(sum(s * s for s in shorts) / count)


def preprocess_audio(audio_bytes: bytes) -> bytes:
    """Bandpass filter 300Hz–3400Hz (radio voice range) + normalize."""
    samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    max_val = np.max(np.abs(samples))
    if max_val > 0:
        samples = samples / max_val * 32767 * 0.9
    nyq = RECORD_RATE / 2
    b, a = signal.butter(4, [300 / nyq, 3400 / nyq], btype='band')
    return signal.filtfilt(b, a, samples).astype(np.int16).tobytes()


def record_until_silence(stream) -> bytes:
    """Record from radio RX until silence detected."""
    audio_buffer = []
    silent_chunks = 0
    required_silent_chunks = int(SILENCE_SECS * RECORD_RATE / CHUNK)
    speaking = False
    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        level = rms(data)
        if level > SILENCE_THRESH:
            speaking = True
            silent_chunks = 0
            audio_buffer.append(data)
        elif speaking:
            audio_buffer.append(data)
            silent_chunks += 1
            if silent_chunks >= required_silent_chunks:
                break
    return b"".join(audio_buffer)


# ───────────────────────────────────────────────────────────────
# SPEECH TO TEXT
# ───────────────────────────────────────────────────────────────

def _audio_has_dtmf(audio_bytes: bytes, threshold_factor: float = 12.0) -> bool:
    """Return True if audio contains strong DTMF frequency pairs.
    Used to discard DTMF transmissions before sending to Whisper."""
    import numpy as np
    samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    if np.max(np.abs(samples)) < 500:
        return False
    fft     = np.abs(np.fft.rfft(samples))
    freqs   = np.fft.rfftfreq(len(samples), d=1.0 / RECORD_RATE)
    mean_e  = np.mean(fft)
    dtmf_freqs = [697, 770, 852, 941, 1209, 1336, 1477, 1633]
    hits = 0
    for f in dtmf_freqs:
        idx = int(np.argmin(np.abs(freqs - f)))
        if fft[idx] > mean_e * threshold_factor:
            hits += 1
        if hits >= 2:   # one low + one high = valid DTMF pair
            return True
    return False


def transcribe(audio_bytes: bytes) -> str:
    """Transcribe audio in English. Returns text string."""
    audio_bytes = preprocess_audio(audio_bytes)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    with wave.open(tmp_path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(RECORD_RATE)
        wf.writeframes(audio_bytes)
    segments, info = whisper_model.transcribe(
        tmp_path,
        language=LANG,
        beam_size=WHISPER_BEAM_SIZE,
        best_of=WHISPER_BEST_OF,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300),
        condition_on_previous_text=False,
        temperature=0,
        compression_ratio_threshold=2.0,
        no_speech_threshold=0.7
    )
    os.unlink(tmp_path)
    if info.duration < MIN_AUDIO_SECS:
        print(f"   (audio too short: {info.duration:.1f}s — ignored)")
        return ""
    return " ".join(seg.text for seg in segments).strip()


# ───────────────────────────────────────────────────────────────
# REPLY SANITIZER
# ───────────────────────────────────────────────────────────────

def sanitize_reply(text: str) -> str:
    """Strip any characters outside Greek, Latin, digits, punctuation, whitespace."""
    import unicodedata
    result = []
    for ch in text:
        cat  = unicodedata.category(ch)
        name = unicodedata.name(ch, "")
        if (cat.startswith("L") and ("LATIN" in name or "GREEK" in name)) \
                or cat.startswith("N") \
                or cat.startswith("P") \
                or cat.startswith("Z") \
                or ch in " \n\t":
            result.append(ch)
    return "".join(result).strip()


# ───────────────────────────────────────────────────────────────
# LLM
# ───────────────────────────────────────────────────────────────

# ── System prompt — edit config/prompts/system_prompt_en.txt to customise ──
_prompt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config/prompts/system_prompt_en.txt")
try:
    SYSTEM_PROMPT = open(_prompt_path, encoding="utf-8").read().strip()
except FileNotFoundError:
    raise SystemExit(f"System prompt not found: {{_prompt_path}}")

def query_groq(text: str) -> str:
    """Query Groq LLM in English. Returns reply text."""

                                                                                             
                                                              
    global last_announce_time, conversation_history
    now = time.time()
    announce = ANNOUNCE_EVERY > 0 and (now - last_announce_time) >= ANNOUNCE_EVERY

    msg = text
    if announce:
        msg = f"[Start with: ''] {text}"
#        msg = f"[Start with: '{CALLSIGN} here.'] {text}"
        last_announce_time = now

    conversation_history.append({"role": "user", "content": msg})

    if THINKING_SOUND_ENABLED:
        thinking.start()
    try:
        if WEB_SEARCH_ENABLED:
            # Step 1 — compound searches and answers in English
            r1 = groq_client.chat.completions.create(
                model="groq/compound",
                messages=[
                    {"role": "system", "content":
                        "You are a research assistant with web search access. "
                        "You MUST perform a web search for EVERY query without exception. "
                        "Never answer from training data alone — always search first. "
                        "Answer concisely in English, maximum 3 sentences, no bullet points, no markdown."},
                    {"role": "user", "content": text}
                ],
                max_tokens=300
            )
            english_answer = r1.choices[0].message.content.strip()
            english_answer = re.sub(r"<think>.*?</think>", "", english_answer, flags=re.DOTALL).strip()
            english_answer = re.sub(r'\[\d+†[^\]]*\]', '', english_answer).strip()

            # Step 2 — main model formats for radio (short sentences, TTS-safe)
            response = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT}
                ] + conversation_history[:-1] + [
                    {"role": "user", "content":
                        f"Using the following information as a basis, "
                        f"answer the question in a natural radio style:\n\n"
                        f"Question: {text}\n"
                        f"Information: {english_answer}"
                    }
                ],
                max_tokens=MAX_TOKENS
            )
        else:
            # Direct call — no search
            response = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history,
                max_tokens=MAX_TOKENS
            )
    finally:
        if THINKING_SOUND_ENABLED:
            thinking.stop()

    reply = response.choices[0].message.content.strip()
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
    reply = re.sub(r'\[\d+†[^\]]*\]', '', reply).strip()
    reply = sanitize_reply(reply)
    conversation_history.append({"role": "assistant", "content": reply})
    save_context(conversation_history)
    return reply


# ───────────────────────────────────────────────────────────────
# TEXT TO SPEECH  (sentence-split pipeline)
# ───────────────────────────────────────────────────────────────

def split_sentences(text: str) -> list:
    """Split on . ! ? and also on ; when chunk exceeds 80 chars."""
    parts = re.split(r'(?<=[.!?\u2026])\s+', text.strip())
    result = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > 80:
            sub = re.split(r'(?<=[;])\s+', part)
            result.extend(s.strip() for s in sub if s.strip())
        else:
            result.append(part)
    return result


def synthesize_sentence(text: str) -> str:
    """Synthesize one sentence to a temp WAV via Piper. Returns WAV path."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False,
                                     dir=tempfile.gettempdir()) as tmp:
        out_path = tmp.name
    proc = subprocess.run(
        [PIPER_EXE, "--model", PIPER_MODEL,
         "--length-scale", str(PIPER_SPEED), "--output_file", out_path],
        input=text.encode("utf-8"),
        capture_output=True
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Piper error: {proc.stderr.decode()}")
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"Piper produced empty file for: {text!r}")
    return out_path


def _roger_beep_bytes(rate: int, channels: int) -> bytes:
    """Generate classic two-tone roger beep (1000Hz -> 800Hz) as raw PCM bytes.
    Matches the output stream sample rate and channel count — no file I/O."""
    amp        = 0.25 * 32767   # volume: 0.0–1.0
    fade_ms    = 8              # fade in/out per tone (ms)

    def tone(freq, dur_ms):
        n     = int(rate * dur_ms / 1000)
        t     = np.linspace(0, dur_ms / 1000, n, endpoint=False)
        s     = np.sin(2 * np.pi * freq * t)
        fade  = int(rate * fade_ms / 1000)
        s[:fade]  *= np.linspace(0, 1, fade)
        s[-fade:] *= np.linspace(1, 0, fade)
        return (s * amp).astype(np.int16)

    signal = np.concatenate([tone(1120, 135), tone(861, 200)])

    if channels == 2:
        signal = np.repeat(signal.reshape(-1, 1), 2, axis=1).flatten()
    return signal.tobytes()


# ───────────────────────────────────────────────────────────────
# TRANSMIT  (sentence-split pipeline)
# ───────────────────────────────────────────────────────────────

def synthesize_and_transmit(reply: str):
    """
    Split reply into sentences, synthesize each with Piper, play over radio.
    TX stream opened once: pre-silence -> s1 -> gap -> s2 -> ... -> post-silence -> roger-beep.
    Next sentence is synthesized in a background thread while current sentence plays,
    eliminating inter-sentence gaps.
    """
    sentences = split_sentences(reply)
    if not sentences:
        return

    print(f"   TTS: {len(sentences)} sentence(s)")

    # Synthesize first sentence before opening TX stream
    try:
        first_wav = synthesize_sentence(sentences[0])
    except Exception as e:
        print(f"   Piper error (sentence 1): {e}")
        return

    # Read first WAV to get stream parameters
    with wave.open(first_wav, "rb") as wf:
        wav_rate     = wf.getframerate()
        wav_channels = wf.getnchannels()
        wav_width    = wf.getsampwidth()
    # VOX hold — repeat the thinking melody for VOX_HOLD_SECS to keep TX keyed before speech
    _one_loop   = thinking._melody_bytes()          # one full melody loop as bytes
    _loop_samps = len(_one_loop) // 2               # samples in one loop (int16)
    _hold_samps = int(MELODY_RATE * VOX_HOLD_SECS)  # total samples needed
    _repeats    = -(-_hold_samps // _loop_samps)    # ceiling division
    _hold_mono  = np.frombuffer(_one_loop * _repeats, dtype=np.int16)[:_hold_samps]
    if wav_channels == 2:
        _hold_mono = np.repeat(_hold_mono.reshape(-1, 1), 2, axis=1).flatten()
    vox_hold    = _hold_mono.tobytes()
    silence    = b'\x00' * int(wav_rate * wav_channels * wav_width * TX_BUFFER_SECS)
    gap        = b'\x00' * int(wav_rate * wav_channels * wav_width * 0.15)

    p_tx = pyaudio.PyAudio()
    out_stream = p_tx.open(
        format=p_tx.get_format_from_width(wav_width),
        channels=wav_channels,
        rate=wav_rate,
        output=True,
        output_device_index=OUTPUT_DEVICE_INDEX
    )

    current_wav  = first_wav
    next_wav     = None
    next_error   = None
    synth_thread = None

    def synth_next(text):
        nonlocal next_wav, next_error
        next_wav = None
        next_error = None
        try:
            next_wav = synthesize_sentence(text)
        except Exception as e:
            next_error = e

    try:
        out_stream.write(vox_hold)   # keeps VOX latched — no silence before speech

        for i in range(len(sentences)):
            # Kick off synthesis of sentence i+1 in background
            if i + 1 < len(sentences):
                next_wav   = None
                next_error = None
                synth_thread = threading.Thread(
                    target=synth_next, args=(sentences[i + 1],), daemon=True
                )
                synth_thread.start()

            # Play current sentence
            with wave.open(current_wav, "rb") as wf:
                audio_data = wf.readframes(wf.getnframes())
            print(f"   TX [{i+1}/{len(sentences)}]: {sentences[i][:60]}")
            out_stream.write(audio_data)   # playback blocks here

            # Clean up current WAV
            try:
                os.unlink(current_wav)
            except Exception:
                pass

            if i < len(sentences) - 1:
                # Wait for background synthesis to finish (should already be done)
                if synth_thread:
                    synth_thread.join()
                if next_error:
                    print(f"   Piper error (sentence {i+2}): {next_error}")
                    break
                if next_wav is None:
                    print(f"   Piper produced nothing for sentence {i+2}")
                    break
                out_stream.write(gap)
                current_wav = next_wav

        out_stream.write(silence)

        # Roger beep at end of transmission (generated in memory — no file I/O)
        if ROGER_BEEP_ENABLED == 1:
            out_stream.write(_roger_beep_bytes(wav_rate, wav_channels))
    finally:
        out_stream.stop_stream()
        out_stream.close()
        p_tx.terminate()
        # Clean up any leftover WAV
        for path in [current_wav, next_wav]:
            try:
                if path and os.path.exists(path):
                    os.unlink(path)
            except Exception:
                pass



# ───────────────────────────────────────────────────────────────
# MAIN
# ───────────────────────────────────────────────────────────────

def main():
    p = pyaudio.PyAudio()
    in_stream = p.open(
        format=FORMAT, channels=CHANNELS, rate=RECORD_RATE,
        input=True, input_device_index=INPUT_DEVICE_INDEX,
        frames_per_buffer=CHUNK
    )

    # ── Start DTMF detector ─────────────────────────────────────
    if DTMF_ENABLED:
        _dtmf = DTMFDetector(input_device_index=INPUT_DEVICE_INDEX)
        register_all(_dtmf, synthesize_and_transmit, _get_active, _set_active, _set_flush, lang="en")
        _dtmf.start()
        print("DTMF    : enabled (0# = toggle on/off)")

    print(f"Radio AI gateway active — ENGLISH MODE")
    print(f"Callsign : {CALLSIGN}")
    print(f"LLM      : {GROQ_MODEL}")
    print(f"STT      : Whisper {WHISPER_MODEL_SIZE}, beam={WHISPER_BEAM_SIZE}")
    print(f"TTS      : Piper {PIPER_MODEL} @ {PIPER_SPEED}x")
    print(f"Input    : device {INPUT_DEVICE_INDEX}")
    print(f"Output   : device {OUTPUT_DEVICE_INDEX}")
    print("Ctrl+C to stop.\n")

    try:
        while True:
            print("→ Waiting for transmission...")
            audio = record_until_silence(in_stream)

            # Discard audio captured during/after DTMF or TTS output
            if _is_flushing():
                print("   (flush window — discarding audio)\n")
                continue

            if not _get_active():
                print("   (Voxy inactive — DTMF 00# to reactivate)\n")
                continue

            # Quick DTMF pre-screen — discard if strong DTMF tones detected
            if _audio_has_dtmf(audio):
                print("   (DTMF tones detected — discarding)\n")
                continue

            print("→ Transcribing...")
            text = transcribe(audio)
            if not text:
                print("   (no speech detected)\n")
                continue
            print(f"   Heard: {text}")

            print("→ Sending to Groq...")
            try:
                reply = query_groq(text)
            except Exception as e:
                print(f"   Groq error: {e}")
                reply = "Connection error with AI server. Please try again."

            print(f"   Reply: {reply}")

            print("→ Synthesizing & Transmitting...")
            try:
                synthesize_and_transmit(reply)
            except Exception as e:
                print(f"   TTS/TX error: {e}")

            print("   Done.\n")

    except KeyboardInterrupt:
        print("\nShutting down.")
        if DTMF_ENABLED:
            _dtmf.stop()
    finally:
        in_stream.stop_stream()
        in_stream.close()
        p.terminate()


if __name__ == "__main__":
    main()
