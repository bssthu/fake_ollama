"""Loopback MIDI worker. Start in the model directory containing the upstream runtime."""

import argparse
import base64
import io
import json
import os
from pathlib import Path
import secrets
import sys
import traceback
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer

import mido
import numpy as np
from pydantic import ValidationError
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fake_ollama"))
from midi_schema import MAJOR_KEYS, MINOR_KEYS, MAX_BODY, MidiRequest

sys.path.insert(0, str(ROOT / "runtime"))
import MIDI
from midi_model import MIDIModel


def prefix_tokens(tokenizer, req):
    bos = [tokenizer.bos_id] + [tokenizer.pad_id] * (tokenizer.max_token_seq - 1)
    if req.midi_base64:
        data = base64.b64decode(req.midi_base64)
        try:
            midi = mido.MidiFile(file=io.BytesIO(data))
            if midi.type not in (0, 1) or midi.ticks_per_beat <= 0:
                raise ValueError("Use a type 0/1 MIDI file with metrical timing")
            score = MIDI.midi2score(data)
            tokens = tokenizer.tokenize(score, add_bos_eos=False)
        except (EOFError, OSError, ValueError, KeyError, ZeroDivisionError, IndexError) as exc:
            raise ValueError("Invalid or unsupported MIDI prefix") from exc
        if not tokens:
            raise ValueError("MIDI prefix contains no usable events")
        return [bos, *tokens[:req.prefix_events]]
    events = []
    if req.meter:
        n, d = map(int, req.meter.split("/"))
        events.append(["time_signature", 0, 0, 0, n - 1, d.bit_length() - 2])
    if req.key:
        minor = req.key.endswith("m")
        keys = MINOR_KEYS if minor else MAJOR_KEYS
        events.append(["key_signature", 0, 0, 0, keys.index(req.key), int(minor)])
    if req.bpm:
        events.append(["set_tempo", 0, 0, 0, req.bpm])
    for index, program in enumerate(req.instruments):
        channel = index if index < 9 else index + 1
        events.append(["patch_change", 0, 0, index + 1, channel, program])
    if req.drum_kit is not None:
        events.append(["patch_change", 0, 0, len(req.instruments) + 1, 9, req.drum_kit])
    return [bos, *(tokenizer.event2tokens(event) for event in events)]


def audio_preview(midi):
    import fluidsynth

    rate = 22050
    synth = fluidsynth.Synth(gain=0.65, samplerate=rate)
    samples = bytearray()
    position = 0
    elapsed = 0.0
    try:
        sfid = synth.sfload(str(ROOT / "soundfont.sf2"))
        if sfid < 0:
            raise RuntimeError("Unable to load preview soundfont")
        for ch in range(16):
            synth.program_select(ch, sfid, 128 if ch == 9 else 0, 0)
        for msg in midi:
            elapsed += msg.time
            end = min(rate * 30, round(elapsed * rate))
            if end > position:
                samples.extend(synth.get_samples(end - position).tobytes())
                position = end
            if elapsed >= 30:
                break
            if msg.type == "program_change":
                synth.program_select(msg.channel, sfid, 128 if msg.channel == 9 else 0, msg.program)
            elif msg.type == "note_on" and msg.velocity:
                synth.noteon(msg.channel, msg.note, msg.velocity)
            elif msg.type in ("note_off", "note_on"):
                synth.noteoff(msg.channel, msg.note)
            elif msg.type == "control_change":
                synth.cc(msg.channel, msg.control, msg.value)
            elif msg.type == "pitchwheel":
                synth.pitch_bend(msg.channel, msg.pitch)
        if position < rate * 30:
            samples.extend(synth.get_samples(min(rate // 2, rate * 30 - position)).tobytes())
    finally:
        synth.delete()
    wav = io.BytesIO()
    with wave.open(wav, "wb") as output:
        output.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(samples)
    return base64.b64encode(wav.getvalue()).decode("ascii")


class Composer:
    def __init__(self, variant):
        self.name = "skytnt-midi-" + variant
        model = MIDIModel.from_pretrained(str(ROOT / "base"), local_files_only=True)
        if variant != "base":
            model = model.load_merge_lora(str(ROOT / variant))
        self.model = model.eval().to(device="cuda", dtype=torch.bfloat16)

    def generate(self, req):
        if req.model != self.name:
            raise ValueError("Unknown MIDI model")
        tokenizer = self.model.tokenizer
        prefix = prefix_tokens(tokenizer, req)
        seed = req.seed if req.seed is not None else secrets.randbits(32)
        output = self.model.generate(
            prompt=np.asarray(prefix), max_len=len(prefix) + req.events, temp=req.temperature,
            generator=torch.Generator("cuda").manual_seed(seed),
        )[0]
        score = tokenizer.detokenize(output.tolist())
        data = MIDI.score2midi(score)
        midi = mido.MidiFile(file=io.BytesIO(data))
        result = {"model": self.name, "seed": seed, "events_generated": len(output) - len(prefix),
                  "prefix_events_used": len(prefix) - 1, "duration_seconds": round(midi.length, 3),
                  "midi_base64": base64.b64encode(data).decode("ascii")}
        if req.preview:
            result["preview_wav_base64"] = audio_preview(midi)
        return result


class Handler(BaseHTTPRequestHandler):
    timeout = 20

    def reply(self, code, obj):
        raw = json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"model": self.server.composer.name})
        self.reply(404, {"detail": "Unknown endpoint"})

    def do_POST(self):
        if self.path != "/v1/midi/generations":
            return self.reply(404, {"detail": "Unknown endpoint"})
        if self.headers.get_content_type() != "application/json" or self.headers.get("Origin"):
            return self.reply(415, {"detail": "Use the gateway to submit JSON"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                return self.reply(413, {"detail": "MIDI request exceeds size limit"})
            req = MidiRequest.model_validate_json(self.rfile.read(size))
            result = self.server.composer.generate(req)
        except ValidationError as exc:
            return self.reply(400, {"detail": exc.errors(include_input=False)[0]["msg"]})
        except ValueError as exc:
            return self.reply(400, {"detail": str(exc)})
        except Exception:
            traceback.print_exc()
            return self.reply(500, {"detail": "MIDI generation failed"})
        self.reply(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=("base", "touhou", "jpop"))
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    if os.name == "nt":
        dll = next((ROOT / "fluidsynth").rglob("libfluidsynth-3.dll"), None)
        if dll:
            os.environ["PATH"] = str(dll.parent) + os.pathsep + os.environ["PATH"]
            dll_handle = os.add_dll_directory(str(dll.parent))
    composer = Composer(args.variant)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.composer = composer
        server.serve_forever()
