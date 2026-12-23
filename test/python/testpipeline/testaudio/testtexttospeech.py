"""
TextToSpeech module tests
"""

import unittest

from unittest.mock import call, patch

import numpy as np

from txtai.pipeline import TextToSpeech


class TestTextToSpeech(unittest.TestCase):
    """
    TextToSpeech tests.
    """

    def testEmpty(self):
        """
        Test generating speech for text with no speakable content
        """

        for path in [None, "neuml/kokoro-int8-onnx"]:
            tts = TextToSpeech(path)

            for text in ["", "\n", "---"]:
                speech, rate = tts(text)

                self.assertEqual(len(speech), 0)
                self.assertEqual(rate, 22050)

    def testESPnet(self):
        """
        Test generating speech for text with an ESPnet model
        """

        tts = TextToSpeech()

        # Check that data is generated
        speech, rate = tts("This is a test")

        self.assertGreater(len(speech), 0)
        self.assertEqual(rate, 22050)

    def testESPnetSpeaker(self):
        """
        Test generating speech for text with a multi-speaker ESPnet model
        """

        tts = TextToSpeech("neuml/vctk-vits-onnx")

        # Check that data is generated for integer and string speaker ids and when speaker isn't set
        for speaker in [15, "15", None]:
            speech, rate = tts("This is a test", speaker=speaker)

            self.assertGreater(len(speech), 0)
            self.assertEqual(rate, 22050)

    def testKokoro(self):
        """
        Test generating speech for text with a Kokoro model
        """

        tts = TextToSpeech("neuml/kokoro-int8-onnx", maxtokens=2)

        # Check that data is generated
        speech, rate = tts("This is a test")

        self.assertGreater(len(speech), 0)
        self.assertEqual(rate, 22050)

    @patch("onnxruntime.get_available_providers")
    @patch("torch.cuda.is_available")
    def testProviders(self, cuda, providers):
        """
        Test that GPU provider is detected
        """

        # Test CUDA and onnxruntime-gpu installed
        cuda.return_value = True
        providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        tts = TextToSpeech()
        self.assertEqual(tts.providers()[0][0], "CUDAExecutionProvider")

    def testSpeechT5(self):
        """
        Test generating speech for text with a SpeechT5 model
        """

        tts = TextToSpeech("neuml/txtai-speecht5-onnx")

        # Check that data is generated
        speech, rate = tts("This is a test")

        self.assertGreater(len(speech), 0)
        self.assertEqual(rate, 22050)

    def testStreaming(self):
        """
        Test streaming speech generation
        """

        tts = TextToSpeech()

        # Check that data is generated
        speech, rate = list(tts("This is a test. And another".split(), stream=True))[0]

        # Check that data is generated
        self.assertGreater(len(speech), 0)
        self.assertEqual(rate, 22050)

    def testStreamingEmpty(self):
        """
        Test that streaming skips segments with no speakable content
        """

        tts = TextToSpeech()

        # LLM tokens with a paragraph break, a Markdown separator and trailing whitespace
        tokens = ["Hello", " there", ".", "\n", "\n", "---", "\n", "Second", " line", ".", " "]

        for encoding in [None, "wav"]:
            chunks = list(tts(iter(tokens), stream=True, encoding=encoding))
            expected = [tts(text, encoding=encoding) for text in ["Hello there.", "Second line."]]

            self.assertEqual(len(chunks), len(expected))
            for chunk, result in zip(chunks, expected):
                if encoding:
                    self.assertEqual(chunk, result)
                else:
                    np.testing.assert_array_equal(chunk[0], result[0])
                    self.assertEqual(chunk[1], result[1])

    @patch("txtai.pipeline.audio.texttospeech.Kokoro")
    @patch.object(TextToSpeech, "hasfile")
    def testStreamingOptions(self, hasfile, kokoro):
        """
        Test backend options reach both flushed and final streaming segments
        """

        hasfile.side_effect = lambda _, name: name in ("model.onnx", "voices.json")
        audio = np.array([0.1, -0.1], dtype=np.float32)
        kokoro.return_value.return_value = (audio, 24000)
        tts = TextToSpeech("neuml/kokoro-int8-onnx", rate=None)

        chunks = list(tts(iter(["One ", "two ", "three.", "Tail"]), stream=True, speaker="af", speed=1.5, transcribe=False))

        self.assertEqual(
            kokoro.return_value.call_args_list,
            [call("One two three.", "af", speed=1.5, transcribe=False), call("Tail", "af", speed=1.5, transcribe=False)],
        )
        self.assertEqual(len(chunks), 2)
        for data, rate in chunks:
            np.testing.assert_array_equal(data, audio)
            self.assertEqual(rate, 24000)
