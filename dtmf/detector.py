"""
dtmf/detector.py — DTMF tone detector for Voxy
Runs in a background thread, shares INPUT_DEVICE_INDEX with the main script.
Uses a separate short-window PyAudio stream (non-blocking, read-only).
"""

import threading
import time
import numpy as np
import pyaudio
import logging

logger = logging.getLogger(__name__)

# Standard DTMF frequency pairs {key: (high_freq, low_freq)}
DTMF_TABLE = {
    '1': (1209, 697), '2': (1336, 697), '3': (1477, 697), 'A': (1633, 697),
    '4': (1209, 770), '5': (1336, 770), '6': (1477, 770), 'B': (1633, 770),
    '7': (1209, 852), '8': (1336, 852), '9': (1477, 852), 'C': (1633, 852),
    '*': (1209, 941), '0': (1336, 941), '#': (1477, 941), 'D': (1633, 941),
}

DTMF_RATE       = 16000   # Hz  — matches Voxy RECORD_RATE
DTMF_CHUNK      = 1024    # samples per read
DTMF_WINDOW     = 4096    # FFT window (larger = better freq resolution)
FREQ_TOLERANCE  = 20      # Hz tolerance for frequency matching
ENERGY_FACTOR   = 15      # multiplier above mean to count as a tone
DEBOUNCE_SECS   = 0.4     # minimum gap between same-key detections


class DTMFDetector:
    """
    Reads audio from INPUT_DEVICE_INDEX in a background thread.
    Calls registered callbacks when DTMF sequences are detected.
    """

    def __init__(self, input_device_index: int, rate: int = DTMF_RATE):
        self.input_device_index = input_device_index
        self.rate               = rate
        self._thread            = None
        self._stop              = threading.Event()
        self._last_key          = None
        self._last_time         = 0.0
        # sequence buffer  {sequence_str: callback}
        self._sequences: dict   = {}
        self._buffer: list      = []
        self._buffer_timeout    = 3.0   # seconds before buffer resets
        self._last_dtmf_time    = 0.0

    # ── Public API ────────────────────────────────────────────────

    def register(self, sequence: str, callback):
        """
        Register a DTMF sequence and the function to call when it is detected.
        Sequence is a string of DTMF chars e.g. '0#' or '*1'.
        """
        self._sequences[sequence] = callback
        logger.info(f"DTMF: registered sequence '{sequence}'")

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="DTMFDetector")
        self._thread.start()
        logger.info("DTMF detector started")

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        logger.info("DTMF detector stopped")

    # ── Internal ──────────────────────────────────────────────────

    def _run(self):
        p = pyaudio.PyAudio()
        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.rate,
                input=True,
                input_device_index=self.input_device_index,
                frames_per_buffer=DTMF_CHUNK
            )
            ring = np.zeros(DTMF_WINDOW, dtype=np.int16)

            while not self._stop.is_set():
                try:
                    raw = stream.read(DTMF_CHUNK, exception_on_overflow=False)
                except OSError:
                    time.sleep(0.05)
                    continue

                chunk = np.frombuffer(raw, dtype=np.int16)
                # Shift ring buffer and append new chunk
                ring = np.roll(ring, -len(chunk))
                ring[-len(chunk):] = chunk

                key = self._detect(ring)
                if key:
                    self._handle_key(key)

        except Exception as e:
            logger.error(f"DTMF detector error: {e}")
        finally:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
            p.terminate()

    def _detect(self, samples: np.ndarray) -> str | None:
        """Run Goertzel-style detection via FFT on the ring buffer."""
        if np.max(np.abs(samples)) < 500:   # silence — skip
            return None

        spectrum = np.abs(np.fft.rfft(samples.astype(np.float32)))
        freqs    = np.fft.rfftfreq(len(samples), d=1.0 / self.rate)
        mean_energy = np.mean(spectrum)

        def energy_at(target_hz) -> float:
            idx = np.argmin(np.abs(freqs - target_hz))
            return float(spectrum[idx])

        now = time.time()
        for key, (high, low) in DTMF_TABLE.items():
            e_high = energy_at(high)
            e_low  = energy_at(low)
            if (e_high > mean_energy * ENERGY_FACTOR and
                    e_low > mean_energy * ENERGY_FACTOR):
                # Debounce same key
                if key == self._last_key and (now - self._last_time) < DEBOUNCE_SECS:
                    return None
                self._last_key  = key
                self._last_time = now
                return key

        # No tone — allow same key again after debounce
        if (now - self._last_time) > DEBOUNCE_SECS:
            self._last_key = None
        return None

    def _handle_key(self, key: str):
        """Append key to buffer and check for registered sequences."""
        now = time.time()

        # Reset buffer on timeout
        if now - self._last_dtmf_time > self._buffer_timeout:
            self._buffer = []
        self._last_dtmf_time = now
        self._buffer.append(key)

        current = ''.join(self._buffer)
        logger.info(f"DTMF key: '{key}'  buffer: '{current}'")

        # Check all registered sequences
        for seq, callback in self._sequences.items():
            if current.endswith(seq):
                logger.info(f"DTMF sequence matched: '{seq}'")
                self._buffer = []   # consume buffer
                try:
                    threading.Thread(target=callback, daemon=True).start()
                except Exception as e:
                    logger.error(f"DTMF callback error for '{seq}': {e}")
                return

        # Trim buffer if it grows beyond longest registered sequence
        max_len = max((len(s) for s in self._sequences), default=8)
        if len(self._buffer) > max_len:
            self._buffer = self._buffer[-max_len:]
