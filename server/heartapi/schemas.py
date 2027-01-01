"""The contract with the app. Only codes and numbers: every text a person reads lives in the app (or is written by the LLM layer from these codes)."""
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

API_VERSION = "1.0"


class Site(str, Enum):
    """Auscultation points: aortic, pulmonary, tricuspid, mitral (apex). The HFrEF names map onto these."""
    AV = "AV"
    PV = "PV"
    TV = "TV"
    MV = "MV"


class Symptom(str, Enum):
    chest_pain = "chest_pain"
    fainting = "fainting"
    severe_breathlessness = "severe_breathlessness"
    blue_lips = "blue_lips"
    palpitations = "palpitations"
    swelling = "swelling"
    breathlessness_on_exertion = "breathlessness_on_exertion"
    poor_feeding_or_growth = "poor_feeding_or_growth"     # children
    fatigue = "fatigue"                                   # tires quickly, sweats while feeding or playing
    chest_pain_on_exertion = "chest_pain_on_exertion"     # pressing in the chest with effort that passes at rest (not urgent by itself)
    dizziness = "dizziness"                               # dizzy spells, near-fainting
    frequent_infections = "frequent_infections"           # children: frequent bronchitis or pneumonia


URGENT = {Symptom.chest_pain, Symptom.fainting, Symptom.severe_breathlessness, Symptom.blue_lips}


class Branch(str, Enum):
    child = "child"          # 3 months .. 17 years
    adult = "adult"          # 18+; reliable from 40


class Reliability(str, Enum):
    normal = "normal"
    limited = "limited"      # age with little training data (15-17, 18-39)


class Quality(str, Enum):
    ok = "ok"
    too_short = "too_short"
    silent = "silent"
    clipped = "clipped"
    weak_rhythm = "weak_rhythm"          # warning only: also true for arrhythmia, so never a reason to reject
    not_heart = "not_heart"              # a voice, music, a tone or a noise without beats (audio.heart_check): not analysed
    compressed = "compressed"            # warning only: a lossy format (M4A, MP3...) may have lost the quiet low sounds


class Zone(str, Enum):
    no_signs = "no_signs"
    unclear = "unclear"
    signs = "signs"
    not_available = "not_available"


class HeartCycle(BaseModel):
    """One heartbeat as the segmentation heard it: the median of the recording's beats, on an even time axis from S1 to the next S1."""
    curve: list[float] = Field(description="loudness 0..1, 120 points")
    murmur: list[float] = Field(default_factory=list, description="0..1, how likely a murmur sounds there; empty for adults")
    s1_end: float
    s2_start: float
    s2_end: float
    cycle_ms: int
    beats: int


class Recording(BaseModel):
    site: Site | None
    duration_s: float
    sample_rate: int
    quality: list[Quality]
    used: bool
    attention: list[float] = Field(default_factory=list, description="0..1 over the recording, 100 bins: where the network listened")
    clarity: float | None = Field(default=None, description="how alike its beats are, -1..1 (cardio.quality); below 0.55 the recording "
                                                            "is poor: noise, rubbing, movement")
    cycle: HeartCycle | None = Field(default=None, description="the average heartbeat; None for a noisy recording or under five beats")


class Defect(BaseModel):
    code: str = Field(description="VSD, ASD or 'other' (a defect the model cannot name reliably, e.g. PDA)")
    probability: float


class ChildResult(BaseModel):
    verdict: Zone
    score: float = Field(description="calibrated 0..1; meaning: signs of a heart defect that call for echocardiography")
    threshold: float | None = Field(default=None, description="score from which the answer is 'signs' (the scale on the result card)")
    murmur_probability: float
    unreadable_probability: float = Field(description="how likely the annotator could not judge the recording")
    defect: Defect | None


class Rhythm(BaseModel):
    verdict: str = Field(description="regular | irregular | unclear")
    probability: float


class Pulse(BaseModel):
    bpm: float | None
    flag: str | None = Field(description="slow | fast | None")


class Pump(BaseModel):
    verdict: Zone
    score: float | None = None
    ef_estimate: float | None = Field(default=None, description="rough estimate of the ejection fraction, 0..1; for the report, not a measurement")
    reason: str | None = Field(default=None, description="why not_available: under_40 (analysis.judged_for_age); None: no model")


class AdultResult(BaseModel):
    rhythm: Rhythm
    pulse: Pulse
    pump: Pump


class Analysis(BaseModel):
    id: str
    created_at: datetime
    api_version: str = API_VERSION
    models: dict[str, str]
    branch: Branch
    age_years: float
    reliability: Reliability
    urgent: bool
    urgent_reasons: list[Symptom]
    symptoms: list[Symptom] = Field(default_factory=list, description="everything reported, for the doctor's report")
    recordings: list[Recording]
    child: ChildResult | None = None
    adult: AdultResult | None = None
    heard: dict | None = Field(default=None, description="children: beats found, pulse, beat-to-beat variation, the murmur's loudness "
                                                         "(probability of Levine III/VI and above); cardio.auscultation")
    recording_quality: str | None = Field(default=None, description="good or poor (cardio.quality, by the median clarity): tells an "
                                                                    "unclear answer from a noisy recording from one from a borderline sound")
    seconds: float


class Problem(BaseModel):
    code: str
    message: str


class ErrorBody(BaseModel):
    error: Problem
