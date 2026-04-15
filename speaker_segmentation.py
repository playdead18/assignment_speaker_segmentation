import os
import warnings
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from pathlib import Path
from pyannote.audio import Pipeline
import torch

warnings.filterwarnings("ignore")

HF_TOKEN     = "HF_Token"
INPUT_FILE = r"D:\Jay\ML\Assignment\convx.wav"
OUTPUT_DIR   = r"D:\Jay\ML\Assignment\output_clips"
CLIP_SECONDS = 10

def load_and_convert(file_path):
    print(f"[1/4] Loading WAV audio: {file_path}")
    audio, orig_sr = sf.read(file_path, always_2d=True)
    audio_mono = audio.mean(axis=1)
    target_sr = 16_000
    if orig_sr != target_sr:
        g = gcd(orig_sr, target_sr)
        audio_mono = resample_poly(audio_mono, target_sr // g, orig_sr // g)
    audio_mono = audio_mono.astype(np.float32)
    if np.max(np.abs(audio_mono)) > 1.0:
        audio_mono /= 32768.0
    duration = len(audio_mono) / target_sr
    print(f"      Duration: {duration:.1f} s  |  16000 Hz  |  Mono")
    wav_path = "temp_converted.wav"
    sf.write(wav_path, audio_mono, target_sr, subtype="PCM_16")
    return audio_mono, target_sr, wav_path

def run_diarization(audio, sample_rate, hf_token, wav_path):
    print("[2/4] Running speaker diarization (this may take a minute) ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"      Using device: {device}")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    pipeline.to(device)
    waveform = torch.tensor(audio).unsqueeze(0)
    diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate})
    return diarization

def parse_segments(diarization):
    print("[3/4] Parsing speaker segments ...")
    speaker_segments = {}

    # DiarizeOutput.speaker_diarization is the standard Annotation object
    annotation = diarization.speaker_diarization

    for turn, _, speaker in annotation.itertracks(yield_label=True):
        speaker_segments.setdefault(speaker, []).append((turn.start, turn.end))

    for spk, segs in speaker_segments.items():
        total = sum(e - s for s, e in segs)
        print(f"      {spk}: {len(segs)} segments, {total:.1f} s total")

    return speaker_segments

def extract_clips(audio, sample_rate, speaker_segments, output_dir, clip_seconds=10):
    print(f"[4/4] Extracting {clip_seconds}-second clips ...")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    clip_samples = clip_seconds * sample_rate
    for speaker, segments in speaker_segments.items():
        parts = [audio[int(s*sample_rate):int(e*sample_rate)] for s, e in segments]
        if not parts:
            continue
        combined = np.concatenate(parts)
        clip_index = 0
        for offset in range(0, len(combined), clip_samples):
            chunk = combined[offset:offset + clip_samples]
            if len(chunk) < sample_rate:
                continue
            filepath = os.path.join(output_dir, f"{speaker}_clip_{clip_index:03d}.wav")
            sf.write(filepath, chunk, sample_rate, subtype="PCM_16")
            clip_index += 1
        print(f"      {speaker}: saved {clip_index} clip(s)")
    print("\nDone! Clips saved to:", os.path.abspath(output_dir))

def main():
    audio, sample_rate, wav_path = load_and_convert(INPUT_FILE)
    diarization = run_diarization(audio, sample_rate, HF_TOKEN, wav_path)
    speaker_segments = parse_segments(diarization)
    extract_clips(audio, sample_rate, speaker_segments, OUTPUT_DIR, CLIP_SECONDS)
    if os.path.exists(wav_path):
        os.remove(wav_path)

if __name__ == "__main__":
    main()