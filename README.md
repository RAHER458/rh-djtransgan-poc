# RH DJtransGAN PoC

Успешный inference DJtransGAN (MIT) на Kaggle CPU.

- Notebook: https://www.kaggle.com/code/vanchesstv/rh-djtransgan-poc
- Listening page: https://rh-djtransgan-poc.pages.dev

## Результат

- checkpoint `djtransgan_minmax.pt` (140 MB) скачан;
- auto cue points: A 179.07 s, B 40.58 s;
- inference_rc = 0;
- созданы `*_full.wav` и `*_short.wav`;
- контрольный DSP crossfade создан отдельно.

Воспроизведение: https://rh-djtransgan-poc.pages.dev

## Правки для современного Kaggle

- librosa fallback вместо madmom;
- librosa time-stretch вместо rubberband CLI;
- удалены устаревшие `torchaudio.set_audio_backend`;
- ленивая инициализация STFT-бэкендов;
- cue args приводятся к float.

PoC не интегрирован в основной Playground.
