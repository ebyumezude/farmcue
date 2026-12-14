"""Context-aware event decoding for the farm SED models."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier

from sed import config as C
from sed.audio import load_wav
from sed.dl import STEP, DLModel
from sed.classic import ClassicModel
from sed.metrics import event_scores, segment_scores
from sed.postprocess import from_report, probs_to_events, to_report

HOP = .05


def tracks(raw, duration):
    centers = (np.arange(int(np.ceil(duration / HOP))) + .5) * HOP
    return [raw[key][np.minimum((centers / step).astype(int), len(raw[key])-1)]
            for key, step in [('classic', C.CLASSIC_HOP), ('dl', STEP)]]


def features(raw, duration):
    tree, neural = tracks(raw, duration)
    power = 10 * np.log10(raw['energy'] + 1e-10)
    power = power - np.percentile(power, 95)
    blocks = []
    for i in range(len(C.ANIMALS)):
        signals = np.column_stack((tree[:, i], neural[:, i], power,
                                   np.delete(neural, i, 1).max(1), neural[:, -1]))
        parts = [signals, np.full(len(power), i)]
        for width in (5, 15, 41):
            for op in (maximum_filter1d, minimum_filter1d, uniform_filter1d):
                parts.append(op(signals[:, :3], width, axis=0))
        for lag in (-10, -4, 4, 10):
            parts.append(signals[np.clip(np.arange(len(power))+lag, 0, len(power)-1), :3])
        blocks.append(np.column_stack(parts))
    return np.vstack(blocks)


def predict(model, raw, duration, params):
    x = features(raw, duration)
    scores = model.predict_proba(x)[:, 1].reshape(len(C.ANIMALS), -1).T
    return probs_to_events(scores, HOP, params, classes=C.ANIMALS, duration=duration)


def extract(models, y):
    n = int(np.ceil(len(y) / C.SR / HOP))
    edges = np.minimum(np.round(np.arange(n+1)*HOP*C.SR).astype(int), len(y))
    power = np.diff(np.r_[0., np.cumsum(y*y, dtype=float)][edges]) / np.maximum(1, np.diff(edges))
    return dict(classic=models[0].predict(y)[0], dl=models[1].predict(y)[0],
                energy=power)


def dataset(folder, models):
    files = sorted(folder.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No mixes in {folder}. Run make_eval_set.py first.")
    for wav in files:
        y = load_wav(wav)
        if len(y) != 60 * C.SR:
            raise ValueError(f"Expected a 60-second mix: {wav}")
        yield extract(models, y), from_report(json.loads(wav.with_suffix(".json").read_text()))


def train(rows):
    inputs, targets = [], []
    for raw, events in rows:
        inputs.append(features(raw, 60))
        mask = np.zeros((len(C.ANIMALS), 1200), bool)
        for e in events:
            if e['label'] in C.ANIMALS:
                mask[C.ANIMALS.index(e['label']), round(e['onset']/HOP):round(e['offset']/HOP)] = True
        targets.append(mask.ravel())
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                           min_samples_leaf=80, random_state=42)
    return model.fit(np.vstack(inputs), np.concatenate(targets))


def benchmark(rows, model, params):
    baseline = json.loads((C.MODELS_DIR / 'ensemble_post.json').read_text())
    refs, old, new = [], [], []
    for raw, ref in rows:
        refs.append(ref)
        old.append(probs_to_events(np.mean(tracks(raw, 60), 0), HOP, baseline, duration=60))
        new.append(predict(model, raw, 60, params))
    for name, result in [('Original', old), ('FarmCue', new)]:
        print(name, event_scores(refs, result)['micro'],
              'segment', segment_scores(refs, result, [60]*len(refs))['F1'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fit', 'score', 'detect'])
    parser.add_argument('wav', nargs='?', type=Path)
    parser.add_argument('--model', type=Path, default=Path('decoder.joblib'))
    args = parser.parse_args()
    if args.action == 'detect' and not args.wav:
        parser.error('detect requires a WAV path')
    models = ClassicModel.load(C.MODELS_DIR / 'classic.joblib'), DLModel.load()
    mixes = C.DATA_DIR / 'mixes'
    params = {name: dict(median=.15, thr=.5, gap=.35, min_dur=.1, hyst=1.)
              for name in C.ANIMALS}
    if args.action == 'fit':
        joblib.dump(train(dataset(mixes / 'val', models)), args.model)
        return
    model = joblib.load(args.model)
    if args.action == 'score':
        benchmark(dataset(mixes / 'test', models), model, params)
        return
    from sed.viz import plot_events
    y = load_wav(args.wav)
    events = predict(model, extract(models, y), len(y)/C.SR, params)
    stem = args.wav.stem + '_farmcue'
    Path(stem + '.json').write_text(json.dumps(to_report(events), indent=2))
    plot_events(y, events, Path(stem + '.png'), title=args.wav.name)


if __name__ == '__main__':
    main()
