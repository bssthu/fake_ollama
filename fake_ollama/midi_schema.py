"""Wire contract shared with the isolated MIDI worker."""

import base64
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


Program = Annotated[int, Field(ge=0, le=127)]
MAJOR_KEYS = "Cb Gb Db Ab Eb Bb F C G D A E B F# C#".split()
MINOR_KEYS = "Abm Ebm Bbm Fm Cm Gm Dm Am Em Bm F#m C#m G#m D#m A#m".split()
MAX_BODY = 384 * 1024


class MidiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    model: str = Field(min_length=1, max_length=512)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    events: int = Field(default=256, ge=8, le=2048)
    temperature: float = Field(default=1.0, ge=0.2, le=1.5)
    bpm: int | None = Field(default=None, ge=30, le=255)
    instruments: list[Program] = Field(default_factory=list, max_length=15)
    drum_kit: Program | None = None
    key: str | None = None
    meter: Literal["2/4", "3/4", "4/4", "6/8", "7/8"] | None = None
    midi_base64: str | None = Field(default=None, max_length=349528)
    prefix_events: int = Field(default=512, ge=1, le=2047)
    preview: bool = False

    @field_validator("key")
    @classmethod
    def valid_key(cls, value):
        if value is not None and value not in MAJOR_KEYS + MINOR_KEYS:
            raise ValueError("Use a MIDI key signature such as Dm or F#")
        return value

    @model_validator(mode="after")
    def validate_prefix(self):
        if self.midi_base64 is not None:
            if self.bpm or self.instruments or self.meter or self.key or self.drum_kit is not None:
                raise ValueError("A MIDI prefix supplies its own tempo, meter, key and instrumentation")
            raw = base64.b64decode(self.midi_base64, validate=True)
            if len(raw) > 262144 or not raw.startswith(b"MThd\x00\x00\x00\x06"):
                raise ValueError("Provide a standard MIDI file of at most 256 KiB")
        return self
