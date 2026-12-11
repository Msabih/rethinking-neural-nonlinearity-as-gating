"""Build AN4 manifests using torchaudio.info (sox binary not installed).

Layout expected:
  $AN4_DIR/{train,val,test}/an4/{wav,txt}/...

Override with env var AN4_DIR=/path/to/an4 if not in the default location.
"""
import json
import os
from pathlib import Path
import torchaudio


def _duration(path) -> float:
    """Utterance duration in seconds.

    torchaudio.info() was removed in torchaudio 2.11; soundfile reads the WAV
    header directly and is the drop-in replacement here.
    """
    if hasattr(torchaudio, 'info'):
        info = torchaudio.info(str(path))
        return info.num_frames / info.sample_rate
    import soundfile as sf
    info = sf.info(str(path))
    return info.frames / info.samplerate


THIS = Path(__file__).resolve().parent
BASE = Path(os.environ.get("AN4_DIR", THIS / "data" / "an4"))
OUT = THIS / "manifests"
if not BASE.is_dir():
    raise SystemExit(
        f"AN4 dataset not found at {BASE}.\n"
        "  → Set AN4_DIR=/path/to/an4 (CMU AN4 corpus, expected layout:\n"
        f"      {BASE}/{{train,val,test}}/an4/{{wav,txt}}/...)\n"
        "  → AN4 download: http://www.speech.cs.cmu.edu/databases/an4/"
    )
OUT.mkdir(exist_ok=True, parents=True)

for split in ['train', 'val', 'test']:
    root = (BASE / split / 'an4').resolve()
    wavs = sorted(root.rglob('*.wav'))
    samples = []
    for w in wavs:
        rel_w = w.relative_to(root)
        rel_t = rel_w.parent.with_name('txt') / rel_w.with_suffix('.txt').name
        if not (root / rel_t).exists():
            continue
        samples.append({
            'wav_path': str(rel_w),
            'transcript_path': str(rel_t),
            '_dur': _duration(w),
        })
    samples.sort(key=lambda s: s['_dur'])
    for s in samples: s.pop('_dur')
    out = OUT / f'an4_{split}_manifest.json'
    out.write_text(json.dumps({'root_path': str(root), 'samples': samples}))
    print(f'{split}: {len(samples)} samples → {out}')
