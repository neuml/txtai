"""
AudioMixer module tests
"""

import unittest

import numpy as np

from txtai.pipeline import AudioMixer


class TestAudioStream(unittest.TestCase):
    """
    AudioStream tests.
    """

    def testAudioStream(self):
        """
        Test mixing audio streams
        """

        audio1 = np.random.rand(2, 5000), 100
        audio2 = np.random.rand(2, 5000), 100

        mixer = AudioMixer()
        audio, rate = mixer((audio1, audio2))

        self.assertEqual(audio.shape, (2, 5000))
        self.assertEqual(rate, 100)

    def testEmptyWaveform(self):
        """
        Test mixing an empty waveform in both segment positions
        """

        empty = np.array([], dtype=np.float32), 16000
        waveform = np.array([0.25, -0.5], dtype=np.float32), 16000

        for segments, scales in (((empty, waveform), (1, 2)), ((waveform, empty), (2, 1))):
            with self.subTest(segments=segments):
                audio, rate = AudioMixer()(segments, scale1=scales[0], scale2=scales[1])

                np.testing.assert_array_equal(audio, [[0.5, -1.0]])
                self.assertEqual(rate, 16000)

    def testEmptyWaveformDifferentRate(self):
        """
        Test mixing an empty waveform whose sample rate differs from the target rate
        """

        waveform = np.array([0.25, -0.5], dtype=np.float32), 16000
        empty = np.array([], dtype=np.float32), 8000

        audio, rate = AudioMixer()((waveform, empty), scale1=2)

        np.testing.assert_array_equal(audio, [[0.5, -1.0]])
        self.assertEqual(rate, 16000)
