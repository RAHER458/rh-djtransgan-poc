import os, sys, subprocess, json, time, shutil
from pathlib import Path

ROOT = Path('/kaggle/working/djtransgan_run')
ROOT.mkdir(parents=True, exist_ok=True)
REPO = ROOT / 'DJtransGAN'
OUT = ROOT / 'out'
OUT.mkdir(exist_ok=True)

def sh(cmd, cwd=None, check=False):
    print('+', ' '.join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    print(p.stdout[-4000:], flush=True)
    if p.returncode:
        print('STDERR:', p.stderr[-4000:], flush=True)
        if check:
            raise SystemExit(p.returncode)

if not REPO.exists():
    sh(['git','clone','--depth','1','https://github.com/ChenPaulYu/DJtransGAN.git',str(REPO)], check=True)

# Kaggle image: torch, torchaudio, librosa, soundfile usually present.
sh([sys.executable,'-m','pip','install','-q','gdown','pyrubberband','pytsmod','nnAudio','torchlibrosa','openunmix','auraloss','acoustics','pyloudnorm','tqdm'], cwd=REPO)

# Patch hard native dependencies for a modern Kaggle image.
beat = REPO / 'djtransgan/process/beat.py'
text = beat.read_text()
text = text.replace('from madmom.features.downbeats import DBNDownBeatTrackingProcessor, RNNDownBeatProcessor',
                    'try:\n    from madmom.features.downbeats import DBNDownBeatTrackingProcessor, RNNDownBeatProcessor\nexcept Exception:\n    DBNDownBeatTrackingProcessor = RNNDownBeatProcessor = None')
text += '''

def estimate_beat(audio):
    """Librosa fallback for Kaggle (madmom is not py3.11 friendly)."""
    import numpy as np
    import librosa
    import torch
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy().squeeze()
    tempo, beats = librosa.beat.beat_track(y=audio, sr=44100, units='time')
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 8:
        return ()
    downbeat = beats[::4]
    sig = (4, 4)
    sig_d = 4
    return sig, float(tempo[0] if isinstance(tempo, np.ndarray) else tempo), beats, downbeat
'''
beat.write_text(text)

manip = REPO / 'djtransgan/utils/manipulate.py'
text = manip.read_text().replace('import pyrubberband as pyrb','')
text += '''

def time_stretch(audio, ratio, sr=44100):
    """Librosa phase-vocoder fallback for Kaggle (no rubberband CLI)."""
    import numpy as np, librosa, torch
    if ratio == 1:
        return audio
    if isinstance(audio, torch.Tensor):
        arr = audio.detach().cpu().numpy().squeeze()
        out = librosa.effects.time_stretch(arr.astype(np.float32), rate=float(ratio))
        return torch.from_numpy(out).unsqueeze(0)
    return librosa.effects.time_stretch(np.asarray(audio, dtype=np.float32), rate=float(ratio))
'''
manip.write_text(text)

# Lazy STFT backend: modern openunmix/asteroid is incompatible.
front = REPO / 'djtransgan/frontend/utils.py'
text = front.read_text()
old_backend = """    return {
        'nnaudio' : NNaudioSTFT(**kargs),
        'asteroid': AsteroidSTFT(**kargs), 
        'torchlibrosa': TorchlibrosaSTFT(**kargs), 
    }[stft_type]"""
new_backend = """    if stft_type == 'nnaudio':
        return NNaudioSTFT(**kargs)
    if stft_type == 'asteroid':
        return AsteroidSTFT(**kargs)
    return TorchlibrosaSTFT(**kargs)"""
text = text.replace(old_backend, new_backend)
front.write_text(text)

# Modern torchaudio removed audio backends; defaults are fine.
utils_file = REPO / 'djtransgan/utils/utils.py'
text = utils_file.read_text()
text = text.replace("torchaudio.set_audio_backend('soundfile')", "pass")
text = text.replace("torchaudio.set_audio_backend('sox_io')", "pass")
utils_file.write_text(text)

# CLI cue args are strings; DJtransGAN expects floats.
inf = REPO / 'script/inference.py'
text = inf.read_text().replace("prev_cue   = args.prev_cue", "prev_cue = float(args.prev_cue)").replace("next_cue   = args.next_cue", "next_cue = float(args.next_cue)")
inf.write_text(text)

# Auto cue selection from beat grid/energy.
import numpy as np
import librosa
a_path = REPO / 'test/Breikthru ft Danny Devinci-Touch.mp3'
b_path = REPO / 'test/Jameson-Hangin.mp3'
def cues(path):
    y, sr = librosa.load(str(path), sr=44100, mono=True)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='time')
    beats = np.asarray(beats, dtype=float)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
    dur = len(y) / sr
    # A: last musical beat before 80% of track. B: first beat after 15% where energy is high.
    a = float(beats[beats < dur * 0.8][-1]) if np.any(beats < dur * 0.8) else max(0, dur - 16)
    target = dur * 0.18
    b = float(beats[beats >= target][0]) if np.any(beats >= target) else 0.0
    return round(a,2), round(b,2), round(float(tempo[0] if isinstance(tempo,np.ndarray) else tempo),1), round(dur,1)

pa, pb, bpm_a, dur_a = cues(a_path)
print('AUTO_CUES_A', pa, 'AUTO_CUES_B', pb, 'BPM', bpm_a, 'DUR', dur_a, flush=True)

# Download pretrained weights.
env = os.environ.copy()
p = subprocess.run([sys.executable,'script/inference.py','--download','1',
                    '--g_path','./pretrained/djtransgan_minmax.pt',
                    '--prev_track',str(a_path),'--next_track',str(b_path),
                    '--prev_cue',str(pa),'--next_cue',str(pb),
                    '--out_dir',str(OUT)], cwd=REPO, text=True, capture_output=True, env=env)
print(p.stdout[-8000:], flush=True)
print(p.stderr[-4000:], flush=True)
print('INFERENCE_RC', p.returncode, flush=True)

files = sorted([x.name for x in OUT.glob('*')])
print('OUTPUT_FILES', files, flush=True)
report = {
    'auto_cues': {'a': pa, 'b': pb}, 'bpm_a': bpm_a, 'duration_a': dur_a,
    'inference_rc': p.returncode, 'output_files': files,
    'weights_exists': (REPO/'pretrained/djtransgan_minmax.pt').exists(),
}
(ROOT/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
shutil.copy2(ROOT/'report.json', '/kaggle/working/report.json')
for f in OUT.glob('*.wav'):
    shutil.copy2(f, '/kaggle/working/' + f.name)
