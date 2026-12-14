import unittest
import numpy as np
from farmcue import C, features, predict, tracks


class ConstantModel:
    def predict_proba(self, x):
        active = (x[:, 5] < 2).astype(float)
        return np.column_stack((1-active, active))


class DecoderTest(unittest.TestCase):
    def setUp(self):
        zeros = np.zeros((1, len(C.CLASSES)))
        self.raw = dict(classic=zeros, dl=zeros, energy=np.zeros(20))

    def test_silence(self):
        x = features(self.raw, 1)
        self.assertEqual(len(x), 20 * len(C.ANIMALS))
        self.assertTrue(np.isfinite(x).all())

    def test_overlap(self):
        events = predict(ConstantModel(), self.raw, 1, {})
        self.assertEqual([e['label'] for e in events], sorted(C.ANIMALS[:2]))
        self.assertTrue(all(e['offset'] == 1 for e in events))

    def test_last_frame(self):
        self.assertEqual(len(tracks(self.raw, .101)[0]), 3)
