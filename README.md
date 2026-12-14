# FarmCue

Find overlapping dog, cat, sheep, cow and rooster calls in WAV audio. Each run writes a JSON event list and a PNG timeline in the current directory. Each event includes start and end times in seconds, the animal and a confidence score.

FarmCue extends the private [Farmyard Sound Event Detection project](https://github.com/aravindreddykolan14-debug/farm-sound-event-detection/tree/f940e90e9fb84f629a5357765402ed7d33232b8b). You need an authorized checkout or the original extracted project with its sed package and trained models. This repository includes only the new decoder and its fitted weights. Only load model files from trusted sources.

## Run on macOS or Linux

Place the extracted farm-sound-event-detection directory beside this checkout. From inside farmcue run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$(cd ../farm-sound-event-detection && pwd)"
python -m unittest
python farmcue.py detect /path/to/recording.wav
```

## How timing works

The original ensemble averages a tree classifier and a convolutional recurrent network. FarmCue aligns both streams on a 50 ms grid and learns how much to trust each one. A boosted tree model uses local energy, competing class scores, animal identity and changes in activity across neighboring frames. Independent decisions allow simultaneous calls. Median filtering suppresses spikes and gaps below 350 ms are joined. Processing uses future context and is intended for recorded audio.

## Held-out evaluation

| Method | Strict event F1 | Precision | Recall | 1 s segment F1 |
|---|---:|---:|---:|---:|
| Original ensemble | 0.4322 | 0.4864 | 0.3888 | 0.7791 |
| FarmCue | **0.4750** | 0.4858 | **0.4647** | **0.8130** |

Both methods used the same 30 synthetic one-minute fold 5 mixes. A match requires the correct animal and both boundaries within 0.5 seconds, with one-to-one matching. FarmCue matched 257 of 553 events versus 215, with 272 false positives versus 227. These mixes reuse source clips. Performance on independent farms remains unknown.

The base models use folds 1–3. The new decoder fits on 30 fold 4 mixes, so that split is now training data for the decoder. To reproduce, put the course class folders under data/seed in the base checkout, leave data/extra empty and use fresh mix directories. The generator writes into the base checkout. Fit writes a separate decoder below.

```bash
python "$PYTHONPATH/make_eval_set.py" --duration 60 --n 30
python farmcue.py fit --model local.joblib
python farmcue.py score --model local.joblib
```

Tested with Python 3.14 and scikit-learn 1.10.0. The supplied classical model was saved with 1.9.1 and triggers a compatibility warning. The rerun matched the original reported ensemble F1 to three decimals. Cross-version loading is unsupported. For a consistent environment, retrain the base classical model and refit the decoder in the same environment. Scores may change.
