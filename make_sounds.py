"""Create the check-in sounds in sounds/ (offline, no downloads).

    sounds/chime.wav          two-note "ding-dong"
    sounds/voice.wav          "Successful checkout done" (Windows text-to-speech, CHECKIN_VOICE)
    sounds/chime_voice.wav    chime, then the voice

Pick one in .env, e.g.   CHECKIN_SOUND=sounds/chime_voice.wav
Any other .wav works too (e.g. your own recording).

Usage:
    python make_sounds.py
    python make_sounds.py --text "Thank you, attendance marked"
"""
import argparse
import subprocess
import wave

import numpy as np

import config

RATE = 22050
OUT = config.ROOT / "sounds"


def tone(freq, seconds, volume=0.5):
    """A bell-like note: base frequency + soft overtones, quick attack, smooth decay."""
    t = np.arange(int(RATE * seconds)) / RATE
    wave_ = (np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * 2 * freq * t)
             + 0.15 * np.sin(2 * np.pi * 3 * freq * t))
    env = np.minimum(1, t / 0.01) * np.exp(-t * 4.0)
    return volume * wave_ * env / 1.5


def chime():
    hi, lo = tone(1046.5, 0.9), tone(784.0, 1.1)           # C6 then G5
    out = np.zeros(int(RATE * 0.25) + len(lo))
    out[:len(hi)] += hi
    out[int(RATE * 0.25):] += lo
    return out


def write_wav(path, samples):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == RATE and w.getsampwidth() == 2 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32767


def speak_to_wav(text, path, voice=None):
    """Windows SAPI (System.Speech) -> 22 kHz 16-bit mono wav."""
    speak_many([(text, path)], voice)


def speak_many(items, voice=None):
    """[(text, wav path), ...] in one PowerShell call. voice: 'female' / 'male'.
    Returns the name of the Windows voice used (e.g. 'Microsoft Zira Desktop')."""
    if not items:
        return ""
    gender = "Male" if (voice or config.CHECKIN_VOICE).lower().startswith("m") else "Female"
    q = lambda v: str(v).replace("'", "''")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"try {{ $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::{gender}) }} catch {{}}; "
        "$s.Rate = 0; $s.Volume = 100; "
        "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        f"{RATE}, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono); "
        + "".join(f"$s.SetOutputToWaveFile('{q(path)}', $f); $s.Speak('{q(text)}'); "
                  for text, path in items)
        + "$s.SetOutputToNull(); Write-Output $s.Voice.Name; $s.Dispose()"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True,
                       capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="Successful checkout done")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    c = chime()
    write_wav(OUT / "chime.wav", c)
    speak_to_wav(args.text, OUT / "voice.wav")
    v = read_wav(OUT / "voice.wav")
    gap = np.zeros(int(RATE * 0.1))
    write_wav(OUT / "chime_voice.wav", np.concatenate([c[:int(RATE * 0.9)], gap, v]))
    for f in ("chime.wav", "voice.wav", "chime_voice.wav"):
        with wave.open(str(OUT / f), "rb") as w:
            print(f"  sounds/{f}  {w.getnframes() / RATE:.1f}s")


if __name__ == "__main__":
    main()
