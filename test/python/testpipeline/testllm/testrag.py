"""
RAG module tests
"""

import platform
import unittest

import numpy as np

from txtai.embeddings import Embeddings
from txtai.pipeline import Questions, RAG, Similarity


class TestRAG(unittest.TestCase):
    """
    RAG tests.
    """

    @classmethod
    def setUpClass(cls):
        """
        Create single rag instance.
        """

        cls.data = [
            "Giants hit 3 HRs to down Dodgers",
            "Giants 5 Dodgers 4 final",
            "Dodgers drop Game 2 against the Giants, 5-4",
            "Blue Jays beat Red Sox final score 2-1",
            "Red Sox lost to the Blue Jays, 2-1",
            "Blue Jays at Red Sox is over. Score: 2-1",
            "Phillies win over the Braves, 5-0",
            "Phillies 5 Braves 0 final",
            "Final: Braves lose to the Phillies in the series opener, 5-0",
            "Lightning goaltender pulled, lose to Flyers 4-1",
            "Flyers 4 Lightning 1 final",
            "Flyers win 4-1",
        ]

        # Create embeddings model, backed by sentence-transformers & transformers
        cls.embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2"})

        # Create rag instance
        cls.rag = RAG(cls.embeddings, "distilbert-base-cased-distilled-squad")

    @classmethod
    def tearDownClass(cls):
        """
        Cleanup data.
        """

        if cls.embeddings:
            cls.embeddings.close()

    def testAnswer(self):
        """
        Test qa extraction with an answer
        """

        questions = ["What team won the game?", "What was score?"]

        # pylint: disable=C3001
        execute = lambda query: self.rag([(question, query, question, False) for question in questions], self.data)

        answers = execute("Red Sox - Blue Jays")
        self.assertEqual("Blue Jays", answers[0][1])
        self.assertEqual("2-1", answers[1][1])

        # Ad-hoc questions
        question = "What hockey team won?"

        answers = self.rag([(question, question, question, False)], self.data)
        self.assertEqual("Flyers", answers[0][1])

    def testEmptyQuery(self):
        """
        Test an empty queries list
        """

        self.assertEqual(self.rag.query(None, None), [])

    def testNoAnswer(self):
        """
        Test qa extraction with no answer
        """

        question = ""

        answers = self.rag([(question, question, question, False)], self.data)
        self.assertIsNone(answers[0][1])

        question = "abcdef"
        answers = self.rag([(question, question, question, False)], self.data)
        self.assertIsNone(answers[0][1])

    def objectembeddings(self, documents):
        """
        Builds an objects index with a deterministic external transform.

        Args:
            documents: documents to index

        Returns:
            embeddings instance
        """

        vectors = {"query": [1.0, 0.0], "bright sky": [0.6, 0.8], "+sky": [0.6, 0.8], b"object": [0.8, 0.6]}

        def transform(data):
            rows = []
            for item in data:
                if item in vectors:
                    rows.append(np.array(vectors[item], dtype=np.float32))
                else:
                    rows.append(np.array([0.0, 1.0], dtype=np.float32))
            return rows

        embeddings = Embeddings({"method": "external", "transform": transform, "content": True, "objects": True})
        embeddings.index(documents)
        return embeddings

    def testObjects(self):
        """
        Test RAG skips search hits that have no text
        """

        embeddings = self.objectembeddings([{"id": "text", "text": "bright sky"}, {"id": "object", "object": b"object"}])
        rag = RAG(
            embeddings, lambda prompts: [prompt if isinstance(prompt, str) else prompt[-1]["content"] for prompt in prompts], template="{context}"
        )

        try:
            # Object hits rank first and must not abort context assembly
            self.assertEqual(rag("query"), {"answer": "bright sky"})
            self.assertEqual([[row[0] for row in result] for result in rag.query(["query"], None)], [["text"]])
        finally:
            embeddings.close()

    def testObjectsOnly(self):
        """
        Test RAG with an index that only stores objects
        """

        embeddings = self.objectembeddings([{"id": "object", "object": b"object"}])
        rag = RAG(embeddings, lambda prompts: ["ok"] * len(prompts), template="{context}")

        try:
            self.assertEqual(rag.query(["query"], None), [[]])
            self.assertEqual(rag("query"), {"answer": "ok"})
        finally:
            embeddings.close()

    def testObjectsRequiredTokens(self):
        """
        Test required query tokens when a search hit has no text
        """

        embeddings = self.objectembeddings([{"id": "text", "text": "bright sky"}, {"id": "object", "object": b"object"}])
        rag = RAG(embeddings, lambda prompts: ["ok"] * len(prompts), template="{context}")

        try:
            matches = rag.query(["+sky"], None)
            self.assertEqual([row[0] for row in matches[0]], ["text"])
        finally:
            embeddings.close()

    def testOutputs(self):
        """
        Test output formatting rules
        """

        question = "How many home runs?"

        # Test flatten to list of answers
        rag = RAG(self.embeddings, "distilbert-base-cased-distilled-squad", output="flatten")
        answers = rag([(question, question, question, True)], self.data)
        self.assertTrue(answers[0].startswith("Giants hit 3 HRs"))

        # Test reference field
        rag = RAG(self.embeddings, "distilbert-base-cased-distilled-squad", output="reference")
        answers = rag([(question, question, question, True)], self.data)
        self.assertTrue(self.data[answers[0][2]].startswith("Giants hit 3 HRs"))

        # Test reference field indexes into texts when empty texts are skipped
        data = [""] + self.data
        answers = rag([(question, question, question, True)], data)
        self.assertTrue(data[answers[0][2]].startswith("Giants hit 3 HRs"))

    def testOutputsReferenceSearch(self):
        """
        Test reference field with context sources that can't score text
        """

        embeddings = Embeddings(keyword=True, content=True)
        embeddings.index(self.data)

        def search(queries, limit):
            return embeddings.batchsearch(queries, limit)

        # Keyword-only index and search function, references use the best search match
        for similarity in [embeddings, search]:
            rag = RAG(similarity, lambda prompts: ["3"] * len(prompts), output="reference")
            answer = rag("How many home runs did the Giants hit?")
            self.assertEqual(answer, {"answer": "3", "reference": "0"})

        embeddings.close()

    def testPrompt(self):
        """
        Test a user prompt with templating
        """

        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": True})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        rag = RAG(
            embeddings,
            "google/flan-t5-small",
            template="""
              Answer the following question and return a number.
              Question: {question}
              Context:{context}""",
            output="flatten",
        )

        self.assertEqual(rag("How many HRs"), "3")

    def testPromptTemplates(self):
        """
        Test system and user prompt templates
        """

        rag = RAG(
            self.embeddings,
            "neuml/tiny-gpt2",
            system="You are a friendly assistant",
            template="""
              Answer the following question and return a number.
              Question: {question}
              Context:{context}""",
        )

        prompts = rag.prompts(["How many HRs?"], [self.data])[0]
        self.assertEqual([x["role"] for x in prompts], ["system", "user"])

    @unittest.skipIf(platform.system() == "Darwin", "Quantized models not supported on macOS")
    def testQuantize(self):
        """
        Test qa extraction backed by a quantized model
        """

        rag = RAG(self.embeddings, "distilbert-base-cased-distilled-squad", True)

        question = "How many home runs?"

        answers = rag([(question, question, question, True)], self.data)
        self.assertIsNotNone(answers[0][1])

    def testQueryTokens(self):
        """
        Test required and prohibited query tokens that end with the marker character
        """

        texts = ["C++ guide", "C guide", "well-known fact", "well done"]

        results = [[text for _, text, _ in result] for result in self.rag.query(["+C++", "-well-"], texts)]
        self.assertEqual(results[0], ["C++ guide"])
        self.assertIn("well done", results[1])
        self.assertNotIn("well-known fact", results[1])

    def testSearch(self):
        """
        Test qa extraction with an embeddings search for context
        """

        embeddings = Embeddings({"path": "sentence-transformers/nli-mpnet-base-v2", "content": True})
        embeddings.index([(uid, text, None) for uid, text in enumerate(self.data)])

        rag = RAG(embeddings, "distilbert-base-cased-distilled-squad")

        question = "How many home runs?"

        answers = rag([(question, question, question, True)])
        self.assertTrue(answers[0][1].startswith("Giants hit 3 HRs"))

    def testSearchNullScore(self):
        """
        Test an embeddings search with rows that don't have a score
        """

        embeddings = Embeddings(keyword=True, content=True)
        embeddings.index([("a", "alpha", None), ("b", "beta", None)])

        rag = RAG(embeddings, lambda prompts: prompts, output="flatten", template="{context}")

        # Rows only matched by a SQL filter have a null score
        query = "select id, text, score from txtai where id = 'b'"
        self.assertEqual(rag(query), "beta")

        # Scored rows are first
        query = "select id, text, score from txtai where id = 'b' or similar('alpha')"
        self.assertEqual(rag(query), "alpha beta")

        # A positive minimum score drops rows with a null score
        rag = RAG(embeddings, lambda prompts: prompts, output="flatten", template="{context}", minscore=0.1)
        self.assertEqual(rag(query), "alpha")

        embeddings.close()

    def testSimilarity(self):
        """
        Test qa extraction using a Similarity pipeline to build context
        """

        # Create rag instance
        similarity, questions = Similarity("prajjwal1/bert-medium-mnli"), Questions("distilbert-base-cased-distilled-squad")
        rag = RAG(similarity, questions)

        question = "How many home runs?"

        answers = rag([(question, "HRs", question, True)], self.data)
        self.assertTrue(answers[0][1].startswith("Giants hit 3 HRs"))

        # Test reference field with a Similarity pipeline
        rag = RAG(similarity, questions, output="reference")
        answers = rag([(question, "HRs", question, True)], self.data)
        self.assertTrue(self.data[answers[0][2]].startswith("Giants hit 3 HRs"))

    def testSnippet(self):
        """
        Test qa extraction with a full answer snippet
        """

        question = "How many home runs?"

        answers = self.rag([(question, question, question, True)], self.data)
        self.assertTrue(answers[0][1].startswith("Giants hit 3 HRs"))

    def testSnippetEmpty(self):
        """
        Test snippet method can handle empty parameters
        """

        self.assertEqual(self.rag.snippets(["name"], [None], [None], [None]), [("name", None)])

    def testStringInput(self):
        """
        Test with single string input
        """

        result = self.rag("How many home runs?", self.data)
        self.assertEqual(result["answer"], "3")

    def testTasks(self):
        """
        Test loading models with task parameter
        """

        for task, model in [
            ("language-generation", "hf-internal-testing/tiny-random-gpt2"),
            ("sequence-sequence", "hf-internal-testing/tiny-random-t5"),
        ]:
            rag = RAG(self.embeddings, model, task=task)
            self.assertIsNotNone(rag)
