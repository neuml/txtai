"""
Trainer module tests
"""

# pylint: disable=too-many-public-methods

import copy
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification, BertConfig, BertForMaskedLM, BertForSequenceClassification
from transformers import GPT2Config, GPT2LMHeadModel

from txtai.data import Data, Questions as QuestionsData, Sequences as SequencesData, Texts
from txtai.models import Lemur, Models, PoolingFactory
from txtai.pipeline import HFTrainer, Labels, LemurTrainer, Questions, Sequences
from txtai.pipeline.train.hftrainer import DistillationTrainer, TrainingArguments


class TestTrainer(unittest.TestCase):
    """
    Trainer tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Create default datasets.
        """

        cls.data = [{"text": "Dogs", "label": 0}, {"text": "dog", "label": 0}, {"text": "Cats", "label": 1}, {"text": "cat", "label": 1}] * 100

    def testBasic(self):
        """
        Test training a model with basic parameters
        """

        trainer = HFTrainer()
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", self.data)

        labels = Labels((model, tokenizer), dynamic=False)
        self.assertEqual(labels("cat")[0][0], 1)

    def testCLM(self):
        """
        Test training a model with causal language modeling
        """

        trainer = HFTrainer()

        # Test default parameters
        model, _ = trainer("hf-internal-testing/tiny-random-gpt2", self.data, maxlength=16, task="language-generation")
        self.assertIsNotNone(model)

        # Test pack merging
        model, _ = trainer("hf-internal-testing/tiny-random-gpt2", self.data, maxlength=16, task="language-generation", merge="pack")
        self.assertIsNotNone(model)

        # Test no merging
        model, _ = trainer("hf-internal-testing/tiny-random-gpt2", self.data, maxlength=16, task="language-generation", merge=None)
        self.assertIsNotNone(model)

    def testCustom(self):
        """
        Test training a model with custom parameters
        """

        # pylint: disable=E1120
        model = AutoModelForSequenceClassification.from_pretrained("google/bert_uncased_L-2_H-128_A-2")
        tokenizer = AutoTokenizer.from_pretrained("google/bert_uncased_L-2_H-128_A-2")

        trainer = HFTrainer()
        model, tokenizer = trainer(
            (model, tokenizer),
            self.data,
            self.data,
            columns=("text", "label"),
            do_eval=True,
            output_dir=os.path.join(tempfile.gettempdir(), "trainer"),
        )

        labels = Labels((model, tokenizer), dynamic=False)
        self.assertEqual(labels("cat")[0][0], 1)

    def testCustomLabel(self):
        """
        Test training a model with a label column not named label
        """

        data = [{"text": x["text"], "target": x["label"]} for x in self.data]

        trainer = HFTrainer()
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", data, columns=("text", "target"))

        labels = Labels((model, tokenizer), dynamic=False)
        self.assertEqual(labels("cat")[0][0], 1)

    def testDataFrame(self):
        """
        Test training a model with a mock pandas DataFrame
        """

        class TestDataFrame:
            """
            Test DataFrame
            """

            def __init__(self, data):
                # Get list of columns
                self.columns = list(data[0].keys())

                # Build columnar data view
                self.data = {}
                for column in self.columns:
                    self.data[column] = Values([row[column] for row in data])

            def __getitem__(self, column):
                return self.data[column]

        class Values:
            """
            Test values list
            """

            def __init__(self, values):
                self.values = list(values)

            def __getitem__(self, index):
                return self.values[index]

            def unique(self):
                """
                Returns a list of unique values.

                Returns:
                    unique list of values
                """

                return set(self.values)

        # Mock DataFrame
        df = TestDataFrame(self.data)

        trainer = HFTrainer()
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", df)

        labels = Labels((model, tokenizer), dynamic=False)
        self.assertEqual(labels("cat")[0][0], 1)

    def testDataset(self):
        """
        Test training a model with a mock Hugging Face Dataset
        """

        class TestDataset(torch.utils.data.Dataset):
            """
            Test Dataset
            """

            def __init__(self, data):
                self.data = data
                self.unique = lambda _: [0, 1]

            def __len__(self):
                return len(self.data)

            def __getitem__(self, index):
                return self.data[index]

            def column_names(self):
                """
                Returns column names for this dataset

                Returns:
                    list of columns
                """

                return ["text", "label"]

            # pylint: disable=W0613
            def map(self, fn, batched, batch_size, num_proc, remove_columns):
                """
                Map each dataset row using fn.

                Args:
                    fn: function
                    args: additional keyword args

                Returns:
                    updated Dataset
                """

                self.data = [fn(x) for x in self.data]
                return self

        ds = TestDataset(self.data)

        trainer = HFTrainer()
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", ds)

        labels = Labels((model, tokenizer), dynamic=False)
        self.assertEqual(labels("cat")[0][0], 1)

    def testEmpty(self):
        """
        Test an empty training data object
        """

        self.assertIsNone(Data(None, None, None).process(None))

    def testKD(self):
        """
        Test knowledge distillation
        """

        # Base model
        trainer = HFTrainer()
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", self.data)

        # Train with knowledge distillation
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", self.data, teacher=(model, tokenizer))

        labels = Labels((model, tokenizer), dynamic=False)
        self.assertEqual(labels("cat")[0][0], 1)

    def testKDAccumulation(self):
        """
        Test knowledge distillation takes the same step with and without gradient accumulation
        """

        config = BertConfig(
            vocab_size=20,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        student, teacher = BertForSequenceClassification(config), BertForSequenceClassification(config)
        data = [{"input_ids": [x + 1, x + 2, x + 3], "labels": x % 2} for x in range(4)]

        weights, losses = [], []
        for batch, steps in [(4, 1), (2, 2), (1, 4)]:
            trainer = DistillationTrainer(
                model=copy.deepcopy(student),
                args=TrainingArguments(
                    output_dir="",
                    save_strategy="no",
                    report_to="none",
                    use_cpu=True,
                    optim="sgd",
                    learning_rate=1.0,
                    max_steps=1,
                    logging_steps=1,
                    per_device_train_batch_size=batch,
                    gradient_accumulation_steps=steps,
                ),
                train_dataset=data,
                teacher=teacher,
                distillation=(1.0, 0.5),
            )
            trainer.train()

            weights.append(trainer.model.classifier.weight.detach() - student.classifier.weight.detach())
            losses.append(float(trainer.state.log_history[0]["loss"]))

        for x in range(1, len(weights)):
            self.assertTrue(torch.allclose(weights[x], weights[0], rtol=1e-2, atol=1e-8))
            self.assertAlmostEqual(losses[x], losses[0], places=3)

    def testKDTasks(self):
        """
        Test knowledge distillation loss for each label type and language models
        """

        params = {"vocab_size": 20, "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 16}
        gpt = GPT2Config(vocab_size=20, n_embd=16, n_layer=1, n_head=2, n_positions=8)

        ids = torch.tensor([[4, 5, 6, 7], [8, 9, 10, 0]])
        tokens = torch.where(ids == 0, -100, ids)

        tests = [
            ("single label", BertForSequenceClassification(BertConfig(num_labels=3, **params)), torch.tensor([0, 2])),
            ("multi label", BertForSequenceClassification(BertConfig(num_labels=3, **params)), torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])),
            ("regression", BertForSequenceClassification(BertConfig(num_labels=1, **params)), torch.tensor([0.25, 0.75])),
            ("language-generation", GPT2LMHeadModel(gpt), tokens),
            ("language-modeling", BertForMaskedLM(BertConfig(**params)), tokens),
        ]

        args = TrainingArguments(output_dir="", save_strategy="no", report_to="none", use_cpu=True)
        for name, model, labels in tests:
            with self.subTest(name=name):
                model.eval()
                inputs = {"input_ids": ids, "attention_mask": (ids != 0).long(), "labels": labels}

                # Without teacher influence, loss is the standard model loss
                trainer = DistillationTrainer(model=model, args=args, teacher=copy.deepcopy(model), distillation=(2.0, 0.0))
                loss = trainer.compute_loss(model, dict(inputs))
                self.assertAlmostEqual(loss.item(), model(**inputs).loss.item(), places=5)

                # Student is the same as the teacher, there is nothing to learn
                trainer = DistillationTrainer(model=model, args=args, teacher=copy.deepcopy(model), distillation=(2.0, 1.0))
                trainer.compute_loss(model, dict(inputs)).backward()
                self.assertLess(max(p.grad.abs().max().item() for p in model.parameters() if p.grad is not None), 1e-5)

                # Padding tokens and labels to ignore don't change the distillation loss
                if labels.ndim > 1 and labels.shape == ids.shape:
                    logits, tlogits = torch.rand(2, 4, 20), torch.rand(2, 4, 20)
                    loss = trainer.distill(logits, tlogits, labels)
                    tlogits[1, 3] = 100 * torch.rand(20)
                    self.assertEqual(loss.item(), trainer.distill(logits, tlogits, labels).item())

    def testLemurCenterMeanValidation(self):
        """
        Test LEMUR fit validates the centermean argument
        """

        random = np.random.default_rng(42)
        documents = [random.normal(size=(5, 6)).astype(np.float32) for _ in range(8)]

        tests = [
            np.zeros((2, 6), dtype=np.float32),
            np.zeros(4, dtype=np.float32),
            np.full(6, np.nan, dtype=np.float32),
        ]

        for centermean in tests:
            with self.subTest(shape=centermean.shape):
                with self.assertRaisesRegex(ValueError, "centermean must be a finite one-dimensional array"):
                    LemurTrainer().fit(documents, epochs=0, centermean=centermean)

    def testLemurDefaultEquivalence(self):
        """
        Test implicit and explicit fit defaults are numerically equivalent
        """

        random = np.random.default_rng(42)
        documents = [random.normal(size=(5, 6)).astype(np.float32) for _ in range(8)]
        queries = [random.normal(size=(3, 6)).astype(np.float32) for _ in range(2)]
        settings = {
            "epochs": 4,
            "lr": 0.01,
            "batchsize": 8,
            "hiddendim": 12,
            "finalhiddendim": 10,
            "trainsubsetsize": 8,
            "learnsubsetsize": 40,
            "olssamplesize": 24,
            "seed": 42,
        }
        implicit = LemurTrainer().fit(documents, **settings)
        explicit = LemurTrainer().fit(documents, validationsplit=0.0, **settings)

        # Verify portable numerical equivalence instead of cross-platform bit identity.
        np.testing.assert_allclose(implicit(queries, "query"), explicit(queries, "query"), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(implicit(documents, "data"), explicit(documents, "data"), rtol=1e-5, atol=1e-6)

    def testLemurEpochChoice(self):
        """
        Test LEMUR requires an explicit MLP or ELM epoch choice
        """

        random = np.random.default_rng(42)
        documents = [random.normal(size=(5, 6)).astype(np.float32) for _ in range(8)]

        with self.assertRaisesRegex(ValueError, r"epochs must be set explicitly.*epochs=100.*epochs=0"):
            LemurTrainer().fit(documents)

    def testLemurFitValidation(self):
        """
        Test LEMUR rejects invalid fit inputs
        """

        documents = [
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            np.array([[0.5, 0.5]], dtype=np.float32),
        ]
        tests = [
            ("epochs", documents, {"epochs": -1}, "epochs must be greater than or equal to 0"),
            ("final hidden dimension", documents, {"epochs": 0, "finalhiddendim": 0}, "finalhiddendim must be greater than 0"),
            (
                "validation split",
                documents,
                {"epochs": 0, "validationsplit": 1.0},
                "validationsplit must be greater than or equal to 0 and less than 1",
            ),
            ("empty data", [], {"epochs": 0}, "data must contain at least one document"),
            (
                "data dimension",
                [np.ones((1, 2), dtype=np.float32), np.ones((1, 3), dtype=np.float32)],
                {"epochs": 0},
                "all token vectors must have the same dimension",
            ),
            ("empty learn", documents, {"epochs": 0, "learn": []}, "learn must contain at least one document"),
            (
                "learn dimension",
                documents,
                {"epochs": 0, "learn": [np.ones((1, 3), dtype=np.float32)]},
                "all learn token vectors must match the data dimension",
            ),
            (
                "validation training subset",
                documents,
                {"epochs": 0, "learn": [np.ones((1, 2), dtype=np.float32)], "validationsplit": 0.5},
                "validationsplit must leave at least one learn token for training",
            ),
            (
                "zero variance",
                [np.ones((1, 2), dtype=np.float32), np.ones((1, 2), dtype=np.float32)],
                {"epochs": 0},
                "LEMUR targets have zero variance",
            ),
        ]

        for name, data, settings, message in tests:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, message):
                    LemurTrainer().fit(data, **settings)

    def testLemurProgress(self):
        """
        Test LEMUR training progress reports validation loss and disables non-interactive output
        """

        class Progress:
            """
            Records tqdm options and postfix updates.
            """

            def __init__(self, values, **options):
                self.values = list(values)
                self.options = options
                self.postfixes = []

            def __iter__(self):
                return iter(self.values)

            def set_postfix(self, values):
                """
                Records a progress postfix update.
                """

                self.postfixes.append(values)

        class Stream:
            """
            Provides non-interactive stderr behavior.
            """

            @staticmethod
            def isatty():
                """
                Returns whether the stream is interactive.
                """

                return False

        progress = []

        def create(values, **options):
            current = Progress(values, **options)
            progress.append(current)
            return current

        random = np.random.default_rng(42)
        documents = [random.normal(size=(5, 6)).astype(np.float32) for _ in range(8)]
        with (
            patch("txtai.pipeline.train.lemur.sys.stderr", new=Stream()),
            patch("txtai.pipeline.train.lemur.tqdm.tqdm", side_effect=create),
        ):
            lemur = LemurTrainer().fit(
                documents,
                epochs=2,
                lr=0.01,
                batchsize=8,
                hiddendim=12,
                finalhiddendim=10,
                trainsubsetsize=8,
                learnsubsetsize=40,
                olssamplesize=24,
                validationsplit=0.25,
                seed=42,
            )

        self.assertEqual(len(progress), 1)
        self.assertEqual(progress[0].values, [0, 1])
        self.assertEqual(progress[0].options, {"desc": "LEMUR training", "unit": "epoch", "disable": True})
        self.assertEqual(len(progress[0].postfixes), 2)
        self.assertTrue(all(set(postfix) == {"validation loss"} for postfix in progress[0].postfixes))
        self.assertEqual(lemur.selectionmetric, "validationloss")

    def testLemurRanking(self):
        """
        Test LEMUR ranking quality on pinned synthetic data
        """

        np.random.seed(42)
        torch.manual_seed(42)

        documents = []
        for _ in range(64):
            vectors = np.random.normal(size=(np.random.randint(4, 13), 32)).astype(np.float32)
            documents.append(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))

        targets = np.random.choice(64, size=8, replace=False)
        queries = []
        for target in targets:
            vectors = documents[target] + np.random.normal(0.0, 0.1, size=documents[target].shape).astype(np.float32)
            queries.append(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))

        exact = np.asarray([[np.einsum("qd,nd->qn", query, document).max(axis=1).sum() for document in documents] for query in queries])
        exact = np.argsort(-exact, axis=1)

        lemur = LemurTrainer().fit(
            documents,
            epochs=0,
            finalhiddendim=256,
            trainsubsetsize=64,
            learnsubsetsize=sum(len(document) for document in documents),
            olssamplesize=sum(len(document) for document in documents),
            seed=42,
        )
        approximate = lemur(queries, "query") @ lemur(documents, "data").T
        approximate = np.argsort(-approximate, axis=1)

        overlap = np.mean([len(set(exact[x, :10]) & set(approximate[x, :10])) / 10 for x in range(8)])
        top1 = np.sum(exact[:, 0] == approximate[:, 0])

        self.assertGreaterEqual(overlap, 0.6)
        self.assertGreaterEqual(top1, 6)

    def testLemurRoundTrip(self):
        """
        Test an ordinary LEMUR artifact save/load round-trip
        """

        random = np.random.default_rng(42)
        documents = [random.normal(size=(5, 6)).astype(np.float32) for _ in range(8)]
        queries = [random.normal(size=(3, 6)).astype(np.float32) for _ in range(2)]

        with tempfile.TemporaryDirectory() as output:
            fitted = LemurTrainer().fit(
                documents,
                output=output,
                epochs=0,
                finalhiddendim=10,
                trainsubsetsize=8,
                learnsubsetsize=40,
                olssamplesize=24,
                seed=42,
            )
            self.assertEqual(set(os.listdir(output)), {"config.json", "model.safetensors"})
            loaded = Lemur(output)

            # Float32 feature and SVD kernels can vary across Torch/BLAS builds.
            np.testing.assert_allclose(loaded(queries, "query"), fitted(queries, "query"), rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(loaded(documents, "data"), fitted(documents, "data"), rtol=1e-5, atol=1e-6)
            self.assertIsNone(loaded.model.outputlayer)
            self.assertIsNone(loaded.selectedepoch)
            self.assertIsNone(loaded.selectedloss)
            self.assertIsNone(loaded.selectionmetric)

            with self.assertRaisesRegex(ValueError, "LEMUR training readout is not available in a loaded inference artifact"):
                loaded.model(torch.ones((1, 6)))

            config = dict(loaded.config)
            config["modeltype"] = "invalid"
            with open(os.path.join(output, "config.json"), "w", encoding="utf-8") as target:
                json.dump(config, target)

            with self.assertRaisesRegex(ValueError, "modeltype must be elm or mlp"):
                Lemur(output)

    def testLemurSettingsValidation(self):
        """
        Test LEMUR rejects non-positive settings
        """

        random = np.random.default_rng(42)
        documents = [random.normal(size=(5, 6)).astype(np.float32) for _ in range(8)]
        settings = [
            "olssamplesize",
            "queryscale",
            "layers",
            "batchsize",
            "trainsubsetsize",
            "learnsubsetsize",
        ]

        for setting in settings:
            for value in (0, -1):
                with self.subTest(setting=setting, value=value):
                    with self.assertRaisesRegex(ValueError, f"{setting} must be greater than 0"):
                        LemurTrainer().fit(documents, epochs=0, **{setting: value})

    def testLemurTrainer(self):
        """
        Test LEMUR trainer artifact round-trip and seeded determinism
        """

        model = "neuml/colbert-bert-tiny"
        corpus = [
            "alpha beta gamma",
            "beta gamma delta",
            "retrieval with token vectors",
            "fixed dimensional document weights",
            "learned maximum similarity",
            "deterministic trainer artifacts",
        ] * 2
        settings = {
            "gpu": False,
            "epochs": 0,
            "finalhiddendim": 128,
            "trainsubsetsize": 12,
            "learnsubsetsize": 128,
            "olssamplesize": 64,
            "seed": 42,
        }

        raw = PoolingFactory.create(
            {
                "path": model,
                "device": Models.deviceid(False),
                "modelargs": {"muvera": None, "lemur": None},
            }
        )
        documents = [raw.encode([text], batch=1, category="data")[0] for text in corpus[:3]]
        queries = [raw.encode([text], batch=1, category="query")[0] for text in corpus[:2]]

        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
            tempfile.TemporaryDirectory() as third,
        ):
            trained = LemurTrainer()(model, corpus, first, **settings)
            reloaded = Lemur(first)
            explicitquery = LemurTrainer()(model, corpus, second, learn=corpus, learncategory="query", **settings)
            datalearn = LemurTrainer()(model, corpus, third, learn=corpus, learncategory="data", **settings)
            queryreloaded = Lemur(second)

            trainedqueries = torch.from_numpy(trained(queries, "query"))
            traineddocuments = torch.from_numpy(trained(documents, "data"))
            datadocuments = torch.from_numpy(datalearn(documents, "data"))

            # Float32 encoder and SVD kernels can vary across Torch/BLAS builds.
            self.assertTrue(torch.allclose(trainedqueries, torch.from_numpy(reloaded(queries, "query")), rtol=1e-5, atol=1e-6))
            self.assertTrue(torch.allclose(traineddocuments, torch.from_numpy(reloaded(documents, "data")), rtol=1e-5, atol=1e-6))
            np.testing.assert_allclose(trainedqueries.numpy(), explicitquery(queries, "query"), rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(traineddocuments.numpy(), explicitquery(documents, "data"), rtol=1e-5, atol=1e-6)
            self.assertFalse(torch.allclose(trained.sample, datalearn.sample, rtol=1e-5, atol=1e-6))
            self.assertFalse(torch.allclose(traineddocuments, datadocuments, rtol=1e-5, atol=1e-6))
            self.assertTrue(torch.allclose(traineddocuments, torch.from_numpy(queryreloaded(documents, "data")), rtol=1e-5, atol=1e-6))

    def testLemurTrainerCorpusSubset(self):
        """
        Test LEMUR samples corpus texts before deterministic encoding
        """

        class Pooling:
            """
            Records raw text encoding calls.
            """

            def __init__(self):
                self.calls = []

            def encode(self, texts, batch, category):
                """
                Records and returns a synthetic token vector.
                """

                self.calls.append((texts[0], category, batch))
                return [torch.ones((1, 2))]

            @staticmethod
            def centerdata(data):
                """
                Returns synthetic token vectors after the centering seam.
                """

                return data

        corpus = [f"document {index}" for index in range(12)]
        runs = []
        for _ in range(2):
            pooling = Pooling()
            with (
                patch("txtai.pipeline.train.lemur.PoolingFactory.create", return_value=pooling),
                patch.object(LemurTrainer, "fit", autospec=True, return_value=None),
            ):
                LemurTrainer()("model", corpus, "output", gpu=False, epochs=0, corpussubsetsize=4, seed=7)
            runs.append(pooling.calls)

        self.assertEqual(runs[0], runs[1])
        data = [text for text, category, _ in runs[0] if category == "data"]
        learn = [text for text, category, _ in runs[0] if category == "query"]
        self.assertEqual(len(data), 4)
        self.assertEqual(data, learn)

        pooling = Pooling()
        with (
            patch("txtai.pipeline.train.lemur.PoolingFactory.create", return_value=pooling),
            patch.object(LemurTrainer, "fit", autospec=True, return_value=None),
        ):
            LemurTrainer()("model", corpus, "output", gpu=False, epochs=0)
        self.assertEqual(len([call for call in pooling.calls if call[1] == "data"]), len(corpus))
        self.assertEqual(len([call for call in pooling.calls if call[1] == "query"]), len(corpus))

        with self.assertRaisesRegex(ValueError, "corpussubsetsize must be a positive integer"):
            LemurTrainer()("model", corpus, "output", gpu=False, epochs=0, corpussubsetsize=0)

    def testLemurTrainerValidation(self):
        """
        Test LEMUR trainer validates inputs before loading a model
        """

        tests = [
            ([], {"epochs": 0}, "data must contain at least one corpus text"),
            (["text"], {"epochs": 0, "learncategory": "invalid"}, "learncategory must be data or query"),
            (["text"], {}, "epochs must be set explicitly"),
            (["text"], {"epochs": 0, "learn": []}, "learn must contain at least one text"),
        ]

        with patch("txtai.pipeline.train.lemur.PoolingFactory.create") as create:
            for data, settings, message in tests:
                with self.subTest(message=message):
                    with self.assertRaisesRegex(ValueError, message):
                        LemurTrainer()("model", data, "output", gpu=False, **settings)

            create.assert_not_called()

    def testLemurValidationSelection(self):
        """
        Test validation loss selects and records the retained MLP epoch
        """

        random = np.random.default_rng(1)
        documents = [random.normal(size=(5, 6)).astype(np.float32) for _ in range(8)]

        with tempfile.TemporaryDirectory() as output:
            lemur = LemurTrainer().fit(
                documents,
                output=output,
                epochs=20,
                lr=0.03,
                batchsize=8,
                hiddendim=12,
                finalhiddendim=10,
                trainsubsetsize=8,
                learnsubsetsize=40,
                olssamplesize=24,
                validationsplit=0.25,
                seed=7,
            )
            reloaded = Lemur(output)

            self.assertEqual(lemur.selectionmetric, "validationloss")
            self.assertGreaterEqual(lemur.selectedepoch, 1)
            self.assertLess(lemur.selectedepoch, 20)
            self.assertTrue(np.isfinite(lemur.selectedloss))
            self.assertEqual(reloaded.selectedepoch, lemur.selectedepoch)
            self.assertEqual(reloaded.selectedloss, lemur.selectedloss)
            self.assertEqual(reloaded.selectionmetric, lemur.selectionmetric)

    def testMLM(self):
        """
        Test training a model with masked language modeling
        """

        trainer = HFTrainer()
        model, _ = trainer("hf-internal-testing/tiny-random-bert", self.data, task="language-modeling")

        # Test model completed successfully
        self.assertIsNotNone(model)

    def testMultiLabel(self):
        """
        Test training model with labels provided as a list
        """

        data = []
        for x in self.data:
            data.append({"text": x["text"], "label": [0.0, 1.0] if x["label"] else [1.0, 0.0]})

        trainer = HFTrainer()
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", data)

        labels = Labels((model, tokenizer), dynamic=False)
        self.assertEqual(labels("cat")[0][0], 1)

    def testPack(self):
        """
        Test packing rows into chunks up to maxlength
        """

        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-gpt2")

        rows = ["a b c d", "e f g h", "i j k l"]
        length = len(tokenizer(rows[0])["input_ids"])

        # Two rows fill maxlength exactly and are packed into one chunk
        packed = Texts(tokenizer, None, length * 2, "pack").process({"text": list(rows)})
        self.assertEqual([len(chunk) for chunk in packed["input_ids"]], [length * 2, length])

        # Rows are never split across chunks
        packed = Texts(tokenizer, None, length * 2 - 1, "pack").process({"text": list(rows)})
        self.assertEqual([len(chunk) for chunk in packed["input_ids"]], [length] * 3)

    def testPandas(self):
        """
        Test training a model with a pandas DataFrame
        """

        df = pd.DataFrame(self.data)

        # Split into train and validation sets, the train index doesn't start at 0
        train, validation = df.iloc[4:], df.iloc[:4]

        trainer = HFTrainer()
        model, tokenizer = trainer(
            "google/bert_uncased_L-2_H-128_A-2",
            train,
            validation=validation,
            do_eval=True,
            output_dir=os.path.join(tempfile.gettempdir(), "trainer"),
        )

        labels = Labels((model, tokenizer), dynamic=False)
        self.assertEqual(labels("cat")[0][0], 1)

    def testPEFT(self):
        """
        Test training a model with causal language modeling and PEFT
        """

        trainer = HFTrainer()
        model, _ = trainer(
            "hf-internal-testing/tiny-random-gpt2",
            self.data,
            maxlength=16,
            task="language-generation",
            quantize=True,
            lora=True,
        )

        # Test model completed successfully
        self.assertIsNotNone(model)

    def testQA(self):
        """
        Test training a QA model
        """

        # Training data
        data = [
            {"question": "What ingredient?", "context": "1 can whole tomatoes", "answers": "tomatoes"},
            {"question": "What ingredient?", "context": "Crush 1 tomato", "answers": "tomato"},
            {"question": "What ingredient?", "context": "1 yellow onion", "answers": "onion"},
            {"question": "What ingredient?", "context": "Unwrap 2 red onions", "answers": "onions"},
            {"question": "What ingredient?", "context": "1 red pepper", "answers": "pepper"},
            {"question": "What ingredient?", "context": "Clean 3 red peppers", "answers": "peppers"},
            {"question": "What ingredient?", "context": "1 clove garlic", "answers": "garlic"},
            {"question": "What ingredient?", "context": "Unwrap 3 cloves of garlic", "answers": "garlic"},
            {"question": "What ingredient?", "context": "3 pieces of ginger", "answers": "ginger"},
            {"question": "What ingredient?", "context": "Peel 1 orange", "answers": "orange"},
            {"question": "What ingredient?", "context": "1/2 lb beef", "answers": "beef"},
            {"question": "What ingredient?", "context": "Roast 3 lbs of beef", "answers": "beef"},
            {"question": "What ingredient?", "context": "1 pack of chicken", "answers": "chicken"},
            {"question": "What ingredient?", "context": "Forest through the trees", "answers": None},
        ]

        trainer = HFTrainer()
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", data, data, task="question-answering", num_train_epochs=40)

        questions = Questions((model, tokenizer), gpu=True)
        self.assertTrue("onion" in questions(["What ingredient?"], ["Peel 1 onion"])[0])

    def testQAContextEnd(self):
        """
        Test QA training labels when the answer is the last word of the context
        """

        tokenizer = AutoTokenizer.from_pretrained("google/bert_uncased_L-2_H-128_A-2")
        process = QuestionsData(tokenizer, None, 384, 128)

        # Answers at the end of the context are followed by the [SEP] token and padding for shorter rows
        data = {
            "question": ["What ingredient?"] * 3,
            "context": ["1 yellow onion", "Unwrap 3 cloves of garlic", "Peel 1 orange today"],
            "answers": ["onion", "garlic", "orange"],
        }

        labels = process.process(dict(data))
        for x, answer in enumerate(data["answers"]):
            tokens = labels["input_ids"][x][labels["start_positions"][x] : labels["end_positions"][x] + 1]
            self.assertEqual(tokenizer.decode(tokens), answer)

    def testQASpans(self):
        """
        Test QA training labels when a long context is split into multiple spans
        """

        tokenizer = AutoTokenizer.from_pretrained("google/bert_uncased_L-2_H-128_A-2")
        process = QuestionsData(tokenizer, None, 32, 8)

        # Context long enough to be split into overlapping spans, with the answer near the end
        context = " ".join(f"filler{x}" for x in range(9)) + " paris filler10 filler11"
        data = {"question": ["What is the capital?"], "context": [context], "answers": ["paris"]}

        spans = process.tokenize(dict(data))
        labels = process.process(dict(data))

        start, end = context.index("paris"), context.index("paris") + len("paris")
        inside = []
        for x, offsets in enumerate(spans["offset_mapping"]):
            # Character range of the context covered by this span
            covered = [offset for offset, sequence in zip(offsets, spans.sequence_ids(x)) if sequence == 1]
            inside.append(covered[0][0] <= start and covered[-1][1] >= end)

            tokens = labels["input_ids"][x][labels["start_positions"][x] : labels["end_positions"][x] + 1]
            if inside[-1]:
                self.assertEqual(tokenizer.decode(tokens), "paris")
            else:
                # Spans without the answer are labeled with the CLS token
                self.assertEqual((labels["start_positions"][x], labels["end_positions"][x]), (0, 0))

        # Both kinds of span must be present for this test to be meaningful
        self.assertIn(True, inside)
        self.assertIn(False, inside)

    def testRegression(self):
        """
        Test training a model with a regression (continuous) output
        """

        data = []
        for x in self.data:
            data.append({"text": x["text"], "label": x["label"] + 0.1})

        trainer = HFTrainer()
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", data)

        labels = Labels((model, tokenizer), dynamic=False)

        # Regression tasks return a single entry with the regression output
        self.assertGreater(labels("cat")[0][1], 0.5)

    def testRTD(self):
        """
        Test training a language model with replaced token detection
        """

        # Save directory
        output = os.path.join(tempfile.gettempdir(), "trainer.rtd")

        trainer = HFTrainer()
        model, _ = trainer("hf-internal-testing/tiny-random-electra", self.data, task="token-detection", output_dir=output)

        # Test model completed successfully
        self.assertIsNotNone(model)

        # Test output directories exist
        self.assertTrue(os.path.exists(os.path.join(output, "generator")))
        self.assertTrue(os.path.exists(os.path.join(output, "discriminator")))

    def testSeqSeq(self):
        """
        Test training a sequence-sequence model
        """

        data = [
            {"source": "Running again", "target": "Sleeping again"},
            {"source": "Run", "target": "Sleep"},
            {"source": "running", "target": "sleeping"},
        ]

        trainer = HFTrainer()
        model, tokenizer = trainer("t5-small", data, task="sequence-sequence", prefix="translate Run to Sleep: ", learning_rate=1e-3)

        # Run run-sleep translation
        sequences = Sequences((model, tokenizer))
        result = sequences("translate Run to Sleep: run")
        self.assertEqual(result.lower(), "sleep")

    def testSeqSeqTargets(self):
        """
        Test sequence-sequence labels are tokenized with the target tokenizer
        """

        tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")
        data = [{"source": "This is a small test", "target": "Das ist ein kleiner Test"}]

        train, _ = SequencesData(tokenizer, None, 512, None)(data, None, None, 1000)

        # Marian models have separate source and target vocabularies
        labels = tokenizer.convert_ids_to_tokens(train[0]["labels"])
        self.assertEqual(labels, ["▁Das", "▁ist", "▁ein", "▁kleiner", "▁Test", "</s>"])

    def testSparseLabels(self):
        """
        Test training a model with integer labels that skip ids
        """

        data = [{"text": x["text"], "label": x["label"] * 2} for x in self.data]

        trainer = HFTrainer()
        model, tokenizer = trainer("google/bert_uncased_L-2_H-128_A-2", data)

        # Labels 0 and 2 need 3 outputs
        self.assertEqual(model.config.num_labels, 3)

        labels = Labels((model, tokenizer), dynamic=False)
        self.assertEqual(labels("cat")[0][0], 2)
