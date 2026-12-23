"""
TFIDF module
"""

import math
import os

from collections import Counter
from multiprocessing.pool import ThreadPool

from ..pipeline import Tokenizer
from ..serialize import Serializer

from .base import Scoring
from .normalize import Normalize
from .terms import Terms

# Core library imports
from ..util import Library

np = Library().numpy()


class TFIDF(Scoring):
    """
    Term frequency-inverse document frequency (TF-IDF) scoring.
    """

    def __init__(self, config=None):
        super().__init__(config)

        # Document stats
        self.total = 0
        self.tokens = 0
        self.avgdl = 0

        # Word frequency
        self.docfreq = Counter()
        self.wordfreq = Counter()
        self.avgfreq = 0

        # IDF index
        self.idf = {}
        self.avgidf = 0

        # Tag boosting. tags is the filtered view used for boosting, tagcounts holds the
        # raw counts so filtering doesn't lose counts across index/delete cycles and
        # tagdocs records each document's tags so deletes can subtract them.
        self.tags = Counter()
        self.tagcounts = Counter()
        self.tagdocs = {}

        # Tokenizer, lazily loaded as needed
        self.tokenizer = None

        # Term index
        self.terms = Terms(self.config["terms"], self.score, self.idf) if self.config.get("terms") else None

        # Document data
        self.documents = {} if self.config.get("content") else None

        # Normalize scores
        self.normalize = self.config.get("normalize")
        self.normalizer = Normalize(self.normalize) if self.normalize else None
        self.avgscore = None

    def insert(self, documents, index=None, checkpoint=None):
        # Insert documents, calculate word frequency, total tokens and total documents
        for uid, document, tags in documents:
            # Extract text, if necessary
            if isinstance(document, dict):
                document = document[self.text] if document.get(self.text) is not None else document.get(self.object)

            if document is not None:
                # If index is passed, use indexid, otherwise use id
                uid = index if index is not None else uid

                # Add entry to index if the data type is accepted
                if isinstance(document, (str, list)):
                    # Store content
                    if self.documents is not None:
                        self.documents[uid] = document

                    # Convert to tokens, if necessary
                    tokens = self.tokenize(document) if isinstance(document, str) else document

                    # Add tokens for id to term index
                    if self.terms is not None:
                        self.terms.insert(uid, tokens)

                    # Add tokens and tags to stats
                    self.addstats(tokens, tags)

                    # Record tags for this document so a delete can subtract them
                    if tags:
                        self.tagdocs[uid] = tags

                # Increment index
                index = index + 1 if index is not None else None

    def delete(self, ids):
        # Collect the tokens for each deleted document. Document content is used when it's stored,
        # otherwise the tokens are read back from the terms index.
        documents = []
        if self.documents:
            for uid in ids:
                document = self.documents.pop(uid, None)
                if document is not None:
                    documents.append(self.tokenize(document) if isinstance(document, str) else document)
        elif self.terms:
            documents = self.terms.tokens(ids)

        # Subtract deleted document stats
        if documents:
            # Tags recorded at insert time for the deleted documents
            tags = [self.tagdocs.pop(uid) for uid in dict.fromkeys(ids) if uid in self.tagdocs]
            self.deletestats(documents, tags)

        # Delete from terms index
        if self.terms:
            self.terms.delete(ids)

        # Recompute aggregate stats
        if documents:
            if self.wordfreq and self.total > 0:
                self.index()
            else:
                self.tokens, self.avgfreq, self.avgdl, self.avgidf, self.avgscore = 0, 0, 0, 0, 0

                # No live terms remain, clear derived idf/tag state to match a fresh index
                # (a fresh index with only empty documents has no idf or filtered tags).
                # Clear idf in place as the terms index holds a reference to the same dict.
                self.idf.clear()
                self.tags = Counter()

                # Clear cached term weights as index() isn't called on this path
                if self.terms:
                    self.terms.weights.cache_clear()

    def index(self, documents=None):
        # Call base method
        super().index(documents)

        # Build index if tokens parsed
        if self.wordfreq:
            # Calculate total token frequency
            self.tokens = sum(self.wordfreq.values())

            # Calculate average frequency per token
            self.avgfreq = self.tokens / len(self.wordfreq.values())

            # Calculate average document length in tokens
            self.avgdl = self.tokens / self.total

            # Compute IDF scores. Rebuild in place so terms that no longer appear in any
            # live document don't keep stale idf weights after a delete. Clear in place
            # as the terms index holds a reference to the same dict.
            idfs = self.computeidf(np.array(list(self.docfreq.values())))
            self.idf.clear()
            for x, word in enumerate(self.docfreq):
                self.idf[word] = float(idfs[x])

            # Average IDF score per token
            self.avgidf = float(np.mean(idfs))

            # Calculate average score across index
            self.avgscore = self.score(self.avgfreq, self.avgidf, self.avgdl)

            # Filter for tags that appear in at least 0.5% of the documents. Derive the
            # filtered view from the raw counts so counts below the threshold aren't
            # lost across incremental index cycles.
            self.tags = Counter({tag: number for tag, number in self.tagcounts.items() if number >= self.total * 0.005})

        # Index terms, if available
        if self.terms:
            self.terms.index()

    def weights(self, tokens):
        # Document length
        length = len(tokens)

        # Calculate token counts
        freq = self.computefreq(tokens)
        freq = np.array([freq[token] for token in tokens])

        # Get idf scores
        idf = np.array([self.idf[token] if token in self.idf else self.avgidf for token in tokens])

        # Calculate score for each token, use as weight
        weights = self.score(freq, idf, length).tolist()

        # Boost weights of tag tokens to match the largest weight in the list
        if self.tags:
            tags = {token: self.tags[token] for token in tokens if token in self.tags}
            if tags:
                maxWeight = max(weights)
                maxTag = max(tags.values())

                weights = [max(maxWeight * (tags[tokens[x]] / maxTag), weight) if tokens[x] in tags else weight for x, weight in enumerate(weights)]

        return weights

    def search(self, query, limit=3):
        # Check if term index available
        if self.terms:
            # Escape query operators
            query = self.terms.escape(query) if isinstance(query, str) else [self.terms.escape(q) for q in query]

            # Parse query into terms
            query = self.tokenize(query) if isinstance(query, str) else query

            # Get topn term query matches
            scores = self.terms.search(query, limit)

            # Normalize scores, if enabled
            if self.normalizer and scores:
                scores = self.normalizer(scores, self.avgscore)

            # Add content, if available
            return self.results(scores)

        return None

    def batchsearch(self, queries, limit=3, threads=True):
        # Calculate number of threads using a thread per 25k records in index
        threads = math.ceil(self.count() / 25000) if isinstance(threads, bool) and threads else int(threads)
        threads = min(max(threads, 1), os.cpu_count())

        # This method is able to run as multiple threads due to a number of regex and numpy method calls that drop the GIL.
        results = []
        with ThreadPool(threads) as pool:
            for result in pool.starmap(self.search, [(x, limit) for x in queries]):
                results.append(result)

        return results

    def count(self):
        return self.terms.count() if self.terms else self.total

    def load(self, path):
        # Load scoring
        state = Serializer.load(path)

        # Convert to Counter instances
        for key in ["docfreq", "wordfreq", "tags", "tagcounts"]:
            if key in state:
                state[key] = Counter(state[key])

        # Convert documents to dict
        state["documents"] = dict(state["documents"]) if state["documents"] else state["documents"]

        # Convert per-document tags to dict. Indexes saved before tagcounts/tagdocs
        # existed fall back to the filtered tag view as the raw counts.
        state["tagdocs"] = dict(state["tagdocs"]) if state.get("tagdocs") else {}
        if "tagcounts" not in state:
            state["tagcounts"] = Counter(state["tags"])

        # Set parameters on this object
        self.__dict__.update(state)

        # Recreate normalizer
        self.normalizer = Normalize(self.normalize) if self.normalize else None

        # Load terms
        if self.config.get("terms"):
            self.terms = Terms(self.config["terms"], self.score, self.idf)
            self.terms.load(path + ".terms")

    def save(self, path):
        # Don't serialize following fields
        skipfields = ("config", "terms", "tokenizer", "normalizer")

        # Get object state
        state = {key: value for key, value in self.__dict__.items() if key not in skipfields}

        # Update documents to tuples
        state["documents"] = list(state["documents"].items()) if state["documents"] else state["documents"]

        # Update per-document tags to tuples
        state["tagdocs"] = list(state["tagdocs"].items()) if state.get("tagdocs") else {}

        # Save scoring
        Serializer.save(state, path)

        # Save terms
        if self.terms:
            self.terms.save(path + ".terms")

    def close(self):
        if self.terms:
            self.terms.close()

    def issparse(self):
        return self.terms is not None

    def isnormalized(self):
        return self.normalize

    def isbayes(self):
        return self.normalizer is not None and self.normalizer.isbayes()

    def computefreq(self, tokens):
        """
        Computes token frequency. Used for token weighting.

        Args:
            tokens: input tokens

        Returns:
            {token: count}
        """

        return Counter(tokens)

    def computeidf(self, freq):
        """
        Computes an idf score for word frequency.

        Args:
            freq: word frequency

        Returns:
            idf score
        """

        return np.log((self.total + 1) / (freq + 1)) + 1

    # pylint: disable=W0613
    def score(self, freq, idf, length):
        """
        Calculates a score for each token.

        Args:
            freq: token frequency
            idf: token idf score
            length: total number of tokens in source document

        Returns:
            token score
        """

        return idf * np.sqrt(freq) * (1 / np.sqrt(length))

    def addstats(self, tokens, tags):
        """
        Add tokens and tags to stats.

        Args:
            tokens: list of tokens
            tags: list of tags
        """

        # Total number of times token appears, count all tokens
        self.wordfreq.update(tokens)

        # Total number of documents a token is in, count unique tokens
        self.docfreq.update(set(tokens))

        # Get list of unique tags
        if tags:
            self.tagcounts.update(tags.split())

        # Total document count
        self.total += 1

    def deletestats(self, documents, tags=None):
        """
        Delete document tokens from stats.

        Args:
            documents: list of document token lists
            tags: list of tag strings for the deleted documents
        """

        for tokens in documents:
            self.wordfreq.subtract(tokens)
            self.docfreq.subtract(set(tokens))

        # Subtract deleted document tags from the raw tag counts
        for tag in tags or []:
            self.tagcounts.subtract(tag.split())

        # Clean up empty entries once for the whole batch
        self.wordfreq += Counter()
        self.docfreq += Counter()
        self.tagcounts += Counter()

        if not self.terms:
            for tokens in documents:
                for token in set(tokens):
                    if token not in self.docfreq:
                        self.idf.pop(token, None)

        self.total = max(0, self.total - len(documents))

    def tokenize(self, text):
        """
        Tokenizes text using default tokenizer.

        Args:
            text: input text

        Returns:
            tokens
        """

        # Load tokenizer
        if not self.tokenizer:
            self.tokenizer = self.loadtokenizer()

        return self.tokenizer(text)

    def loadtokenizer(self):
        """
        Load default tokenizer.

        Returns:
            tokenize method
        """

        # Custom tokenizer settings
        if self.config.get("tokenizer"):
            return Tokenizer(**self.config.get("tokenizer"))

        # Terms index use a standard tokenizer
        if self.config.get("terms"):
            return Tokenizer()

        # Standard scoring index without a terms index uses backwards compatible static tokenize method
        return Tokenizer.tokenize

    def results(self, scores):
        """
        Resolves a list of (id, score) with document content, if available. Otherwise, the original input is returned.

        Args:
            scores: list of (id, score)

        Returns:
            resolved results
        """

        # Convert to Python values
        scores = [(x, float(score)) for x, score in scores]

        if self.documents:
            return [{"id": x, "text": self.documents[x], "score": score} for x, score in scores]

        return scores
