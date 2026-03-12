"""
dtmf/commands.py — DTMF command definitions for Voxy
Add new commands here without touching the main scripts.

To add a command:
  1. Add phrase translations to the phrases dict
  2. Define the function — first line: if not get_active(): return  (except 0#)
  3. Register: dtmf.register('X#', function)
"""

import logging

logger = logging.getLogger(__name__)


def register_all(dtmf, synthesize_and_transmit, get_active, set_active, set_flush, lang="en"):

    # ── Phrases ───────────────────────────────────────────────────
    phrases = {
        "deactivated": {
            "en": "Voxy deactivated, Standing by.",
            "el": "Η Voxy απενεργοποιήθηκε, Αναμονή.",
        },
        "reactivated": {
            "en": "Voxy reactivated, Ready.",
            "el": "Η Voxy ενεργοποιήθηκε, Έτοιμη.",
        },
        "time": {
            "en": "UTC time is {t}.",
            "el": "Ώρα UTC: {t}.",
        },
    }

    TX_FLUSH_SECS = 8.0

    def say(key, **fmt):
        text = phrases[key].get(lang, phrases[key]["en"])
        if fmt:
            text = text.format(**fmt)
        set_flush(TX_FLUSH_SECS)
        synthesize_and_transmit(text)

    # ── 00# — Toggle Voxy on/off ───────────────────────────────────
    def toggle_voxy():
        if get_active():
            set_active(False)
            logger.info("Voxy deactivated via DTMF 00#")
            say("deactivated")
        else:
            set_active(True)
            logger.info("Voxy reactivated via DTMF 00#")
            say("reactivated")

    dtmf.register('00#', toggle_voxy)

    # ── 1# — UTC Time ─────────────────────────────────────────────
    def play_time():
        if not get_active():
            return
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        h = now.hour
        m = now.minute
        if m == 0:
            t = f"{h} hundred" if lang == "en" else f"{h} ακριβώς"
        else:
            t = f"{h} {m:02d}"
        say("time", t=t)

    dtmf.register('1#', play_time)


    # ── Add more commands below ───────────────────────────────────
    # IMPORTANT: always add  "if not get_active(): return"  as first line