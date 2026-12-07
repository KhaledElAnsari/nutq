"""Writes model/nipponjo_config.json: what the browser engine needs, plus golden values for its self-test.

The golden values come from running model/mixer128_dur.onnx + original/vocos22.onnx with onnxruntime (CPU) on the
first sentences of frontend/fixtures/phonetiser-golden.json, with the defaults of tts_arabic/models/tts_models.py.
web/nipponjo-engine.js selfTest() and export/check_engine.mjs compare against them.

Run (from voices/nipponjo): python3 -I export/make-config.py
Needs: pip install onnxruntime numpy
"""
import json
import os
import re

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.join(ROOT, 'model')
ACOUSTIC, VOCODER = 'mixer128_dur.onnx', 'vocos22.onnx'
ACOUSTIC16, VOCODER16 = 'mixer128_dur_fp16.onnx', 'vocos22_fp16.onnx'
SAMPLE_RATE = 22050
PACE, DENOISE, PEAK = 1.0, 0.005, 0.9
SPEAKERS = [0, 1, 2, 3]
TESTS = 6


def unchanged_by_prepare(text):
    return (re.sub(r'[^\u0600-\u06FF\s.,?!]', '', text) == text and not re.search('[\u060C\u061B\u061F:\u0640]', text)
            and re.sub(r'\s+', ' ', text).strip() == text)


def vocoder_path():
    for d in (MODEL, os.path.join(ROOT, 'original')):
        if os.path.exists(os.path.join(d, VOCODER)):
            return os.path.join(d, VOCODER)
    raise SystemExit(f'{VOCODER} not found in model/ or original/')


def variants():
    """fp32 always; fp16 when export/make_fp16.py has made its two files."""
    out = {'fp32': {'acoustic': ACOUSTIC, 'vocoder': VOCODER}}
    if all(os.path.exists(os.path.join(MODEL, f)) for f in (ACOUSTIC16, VOCODER16)):
        out['fp16'] = {'acoustic': ACOUSTIC16, 'vocoder': VOCODER16}
    return out


def main():
    acoustic = ort.InferenceSession(os.path.join(MODEL, ACOUSTIC), providers=['CPUExecutionProvider'])
    vocoder = ort.InferenceSession(vocoder_path(), providers=['CPUExecutionProvider'])
    with open(os.path.join(ROOT, 'frontend', 'fixtures', 'phonetiser-golden.json'), encoding='utf-8') as f:
        # Only sentences the port's added clean-up step (frontend/prepare-text.js) leaves unchanged, so the ids the
        # browser feeds are the ids the Python front end made.
        cases = [c for c in json.load(f)['cases'] if unchanged_by_prepare(c['text'])][:TESTS]

    tests = []
    for i, case in enumerate(cases):
        speaker = SPEAKERS[i % len(SPEAKERS)]
        mel, durations = acoustic.run(None, {
            'token_ids': np.array([case['ids']], dtype=np.int64),
            'pace': np.array([PACE], dtype=np.float32),
            'speaker': np.array([speaker], dtype=np.int32),
            'pitch_mul': np.array([1.0], dtype=np.float32),
            'pitch_add': np.array([0.0], dtype=np.float32),
        })
        wave = vocoder.run(None, {'mel_spec': mel, 'denoise': np.array([DENOISE], dtype=np.float32)})[0][0]
        wave = wave * (PEAK / (np.abs(wave).max() + 1e-5))
        assert int(durations.sum()) == mel.shape[2], 'durations must add up to the mel length'
        tests.append({
            'text': case['text'], 'speaker': speaker, 'ids': case['ids'],
            'durations': [int(d) for d in durations[0]], 'frames': int(mel.shape[2]),
            'samples': int(wave.shape[0]), 'rms': float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))),
        })
        print(f'ok {i}: {len(case["ids"])} tokens, {mel.shape[2]} frames, {wave.shape[0]} samples, speaker {speaker}')

    config = {
        'model': 'nipponjo/tts_arabic (Mixer-TTS-128 + Vocos 22 kHz), mixer128 with a durations output',
        'sample_rate': SAMPLE_RATE,
        'variants': variants(),
        'speakers': SPEAKERS,
        'durations_output': 'durations',
        'inference': {'pace': PACE, 'denoise': DENOISE, 'peak': PEAK, 'speaker': 0},
        'tests': tests,
    }
    out = os.path.join(MODEL, 'nipponjo_config.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=1)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
