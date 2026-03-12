# Voxy — Ham Radio AI Gateway

**Voxy** is an open-source AI voice assistant for amateur radio operators.  
Speak into your handheld radio, Voxy transcribes your voice, sends it to a cloud LLM, and transmits the AI's response back over the air using text-to-speech — all in real time, with bilingual Greek/English support.

```
Radio RX → Mic jack → APRS-K1 cable → Voicemeeter → Python
→ Whisper STT → Groq LLM → Piper TTS → Voicemeeter → APRS-K1 → VOX → Radio TX
```

Inspired from [ChatRF](https://github.com/zisispolychronidis/ChatRF)

---

## Features

- **Full-duplex voice pipeline** — listen, think, and respond over RF
- **Bilingual** — separate scripts for Greek (`Voxy-gr.py`) and English (`Voxy-en.py`)
- **Whisper STT** — local speech recognition via `faster-whisper` (CPU or GPU)
- **Groq LLM** — ultra-fast cloud inference (llama-3.3-70b-versatile)
- **Piper TTS** — offline neural text-to-speech, natural-sounding voices
- **Sentence-split pipeline** — synthesizes next sentence while current is transmitting, eliminating inter-sentence gaps
- **VOX-triggered TX** — no PTT hardware required
- **Thinking melody** — A-minor arpeggio plays while AI processes, keeps VOX keyed
- **Roger beep** — generated in code, no audio file needed
- **DTMF command system** — control Voxy from any DTMF-capable radio
  - `00#` — Toggle Voxy on/off
  - `1#`  — Announce UTC time
- **Web search** — optional Groq compound pipeline for real-time information
- **Conversation context** — remembers recent exchanges with 30-minute timeout
- **Plugin architecture** — add new DTMF commands in `dtmf/commands.py` without touching main scripts

---

## Hardware Requirements

| Item | Notes |
|---|---|
| Baofeng UV-5R mini (or any VOX-capable HT) | Tested with UV-5R mini|
| APRS-K1 cable | 2x Mix 31 ferrite beads recommended |
| PC with separate mic/headphone jacks | Or CM108 USB sound card (~€3) to avoid Voicemeeter |
| Voicemeeter (free) | Required if using laptop audio jacks (WDM-KS limitation) |

**CM108 USB sound card alternative:** Plugs APRS-K1 directly, no Voicemeeter needed, works on Windows, Linux, and Raspberry Pi.

---

## Software Requirements

- Python 3.10+
- Windows 10 / Linux
- Voicemeeter (Windows, if using laptop audio jacks)

### Python packages

```
pip install faster-whisper pyaudio groq scipy numpy
```

Voxy auto-installs missing packages on first run.

### External binaries (place in `utils\`)

| Binary | Purpose | Download |
|---|---|---|
| `piper\piper.exe` | TTS engine | [github.com/rhasspy/piper](https://github.com/rhasspy/piper/releases) |
| `piper_models\el_GR-rapunzelina-medium.onnx` + `.json` | Greek voice | [Piper voices](https://github.com/rhasspy/piper/blob/master/VOICES.md) |
| `piper_models\en_US-lessac-high.onnx` + `.json` | English voice | [Piper voices](https://github.com/rhasspy/piper/blob/master/VOICES.md) |

---

## File Structure

```
Voxy-gr.py                        Greek script
Voxy-en.py                        English script
dtmf/
    __init__.py
    detector.py                   FFT-based DTMF detector
    commands.py                   DTMF command definitions — edit this to add commands
config/
    prompts/
        system_prompt_gr.txt      Greek LLM system prompt
        system_prompt_en.txt      English LLM system prompt
    apikeys/
        groq_key.txt              Groq API key (one line)
utils/
    whisper_model/                Whisper model (auto-downloaded)
    piper/piper.exe
    piper_models/
        el_GR-rapunzelina-medium.onnx + .json
        en_US-lessac-high.onnx + .json
context_el.json                   Auto-created, stores conversation history
context_en.json
```

---

## Configuration

Edit the config block at the top of each script:

```python
CALLSIGN            = "SVVOXY"          # Your callsign
INPUT_DEVICE_INDEX  = 3                 # Voicemeeter Out B1
OUTPUT_DEVICE_INDEX = 12                # Voicemeeter Input
SILENCE_SECS        = 0.8               # Seconds of silence to end recording
WHISPER_MODEL_SIZE  = "small"           # tiny / base / small / medium
GROQ_MODEL          = "llama-3.3-70b-versatile"
WEB_SEARCH_ENABLED  = 1                 # 0 = off, 1 = Groq compound pipeline
PIPER_SPEED         = 1.2               # TTS speed multiplier
ROGER_BEEP_ENABLED  = 1
DTMF_ENABLED        = 1
```

To find your audio device indices, run:
```
python -c "import pyaudio; p=pyaudio.PyAudio(); [print(i, p.get_device_info_by_index(i)['name']) for i in range(p.get_device_count())]"
```

---

## Groq API Key

1. Get a free key at [console.groq.com](https://console.groq.com)
2. Save it to `config/apikeys/groq_key.txt` (one line, no spaces)

---

## Running

```
python Voxy-gr.py    # Greek mode
python Voxy-en.py    # English mode
```

---

## DTMF Commands

Commands are sent from any DTMF-capable radio while Voxy is on the air.

| Sequence | Action |
|---|---|
| `00#` | Toggle Voxy on/off |
| `1#` | Announce current UTC time |

To add a new command, edit `dtmf/commands.py` only — no changes to the main scripts needed.

---

## Adding DTMF Commands

```python
# 1. Add translations to the phrases dict
"weather": {
    "en": "Weather service unavailable.",
    "el": "Δεν υπάρχουν καιρικά δεδομένα.",
},

# 2. Define and register — always check get_active() first
def play_weather():
    if not get_active():
        return
    say("weather")
dtmf.register('2#', play_weather)
```

---

## Known Issues & Notes

- **Voicemeeter is mandatory on Windows laptops** with combo audio jack — the APRS-K1 cable uses WDM-KS which PyAudio cannot open directly under MME.
- **VOX sensitivity** must be set correctly on the radio — too sensitive picks up squelch noise, too low clips the start of TTS.
- **GPU support** requires CUDA 12 compatible drivers. GTX 960M (Maxwell, CC 5.0) works only with `cuda/float32` compute type in ctranslate2. CPU inference (`int8_float32`) is reliable and recommended.
- **TX_FLUSH_SECS** in `commands.py` controls how long the main loop ignores audio after a DTMF command fires. Set to at least 8 seconds to prevent Voxy hearing its own TTS output.

---

## License

Copyright (C) 2026 SV1TSD Nikos Κ. Kantarakias

This program is free software: you can redistribute it and/or modify it under the terms of the **GNU Affero General Public License** as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License along with this program. If not, see <https://www.gnu.org/licenses/>.

---

## Author

**Nikos Κ. Kantarakias — SV1TSD**  
YouTube: [youtube.com/@NikosKantarakias](https://youtube.com/@NikosKantarakias)

