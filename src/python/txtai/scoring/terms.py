"""
Terms module
"""

import functools
import logging
import os
import sqlite3
import sys

from array import array
from collections import Counter
from threading import RLock

# Core library imports
from ..serialize import SerializeFactory
from ..util import Library

np = Library().numpy()

# Logging configuration
logger = logging.getLogger(__name__)


class Terms:
    """
    Builds, searches and stores memory efficient term frequency sparse arrays for a scoring instance.
    """

    # Term frequency sparse arrays
    CREATE_TERMS = """
        CREATE TABLE IF NOT EXISTS terms (
            term TEXT PRIMARY KEY,
            ids BLOB,
            freqs BLOB
        )
    """

    INSERT_TERM = "INSERT OR REPLACE INTO terms VALUES (?, ?, ?)"
    SELECT_TERMS = "SELECT ids, freqs FROM terms WHERE term = ?"
    SELECT_ALL_TERMS = "SELECT term, ids, freqs FROM terms"
    SELECT_TERMS_CONTAINING = "SELECT term, ids, freqs FROM terms WHERE {clauses}"
    WILDCARD_TERMS = "SELECT term FROM terms WHERE term LIKE ? ESCAPE '\\'"

    # Documents table
    CREATE_DOCUMENTS = """
        CREATE TABLE IF NOT EXISTS documents (
            indexid INTEGER PRIMARY KEY,
            id TEXT,
            deleted INTEGER,
            length INTEGER
        )
    """

    DELETE_DOCUMENTS = "DELETE FROM documents"
    INSERT_DOCUMENT = "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?)"
    SELECT_DOCUMENTS = "SELECT indexid, id, deleted, length FROM documents ORDER BY indexid"

    # Maximum number of ids to match with instr in a single query
    POSTINGS_BATCH = 64

    # Operators
    ASTERISK = "__asterisk__"

    def __init__(self, config, score, idf):
        """
        Creates a new terms index.

        Args:
            config: configuration
            score: score function
            idf: idf weights
        """

        # Terms index configuration
        self.config = config if isinstance(config, dict) else {}
        self.cachelimit = self.config.get("cachelimit", 250000000)
        self.cutoff = self.config.get("cutoff", 0.1)

        # Scoring function
        self.score, self.idf = score, idf

        # Document attributes
        self.ids, self.deletes, self.lengths = [], [], array("q")

        # Terms cache
        self.terms, self.cachesize = {}, 0

        # Terms database
        self.connection, self.cursor, self.path = None, None, None

        # Database thread lock
        self.lock = RLock()

    def insert(self, uid, terms):
        """
        Insert term into index.

        Args:
            uid: document id
            terms: document terms
        """

        # Initialize database, if necessary
        self.initialize()

        # Get next internal index id
        indexid = len(self.ids)

        # Calculate term frequency and document length
        freqs, length = Counter(terms), len(terms)

        # Add document terms
        for term, count in freqs.items():
            # Add term entry
            self.add(indexid, term, count)

            # Each term and freq is a 8-bit signed long long
            self.cachesize += 16

        # Flush cached terms to the database
        if self.cachesize >= self.cachelimit:
            self.index()

        # Save id and length
        self.ids.append(uid)
        self.lengths.append(length)

    def delete(self, ids):
        """
        Mark ids as deleted. This prevents deleted results from showing up in search results.
        The data is not removed from the underlying term frequency sparse arrays.

        Args:
            ids: ids to delete
        """

        # Single pass over the ids to mark every index id for the requested ids, including re-added ids
        requested = set(ids)
        if not requested:
            return

        deletes = set(self.deletes)
        for indexid, uid in enumerate(self.ids):
            if uid in requested and indexid not in deletes:
                self.deletes.append(indexid)
                deletes.add(indexid)

    def tokens(self, ids):
        """
        Retrieves the tokens for each document id from the term index. Term frequencies are stored by term,
        so this scans the index once to build the reverse lookup.

        Args:
            ids: document ids to retrieve tokens for

        Returns:
            list of token lists, one per matching index id
        """

        # Resolve document ids to the index ids that aren't already deleted
        requested, deletes = set(ids), set(self.deletes)
        indexids = {x for x, uid in enumerate(self.ids) if uid in requested and x not in deletes}
        if not indexids:
            return []

        tokens = {}

        # Read the terms from the database
        if self.cursor:
            # Flush cached terms so the scan below sees every term
            self.index()

            # Storage format is always little endian
            dtype = ">i8" if sys.byteorder == "big" else "<i8"

            # Mark the index ids to collect so each term's postings are checked with one lookup
            lookup = np.zeros(len(self.ids), dtype=bool)
            lookup[sorted(indexids)] = True

            for term, uids, freqs in self.postings(sorted(indexids), dtype):
                matches = lookup[np.frombuffer(uids, dtype=dtype)]
                if matches.any():
                    ids = np.frombuffer(uids, dtype=dtype)[matches]
                    counts = np.frombuffer(freqs, dtype=dtype)[matches]
                    for uid, count in zip(ids.tolist(), counts.tolist()):
                        tokens.setdefault(uid, []).extend([term] * count)

        # Index ids with no terms are still counted as documents
        for indexid in indexids:
            tokens.setdefault(indexid, [])

        return list(tokens.values())

    def postings(self, indexids, dtype):
        """
        Selects the terms rows whose postings may contain any of indexids. For small batches, the ids are
        matched as byte strings against the stored ids blobs with SQLite instr, so only rows that can match
        are returned to Python. This can return rows where the bytes match across an id boundary. Callers must
        check matches against the decoded ids.

        Args:
            indexids: sorted list of index ids
            dtype: storage dtype

        Returns:
            cursor over (term, ids, freqs) rows
        """

        # Larger batches touch most of the terms table, read all rows
        if len(indexids) > Terms.POSTINGS_BATCH:
            return self.cursor.execute(Terms.SELECT_ALL_TERMS)

        patterns = [np.array([x], dtype=dtype).tobytes() for x in indexids]
        clauses = " OR ".join(["instr(ids, ?) > 0"] * len(patterns))
        return self.cursor.execute(Terms.SELECT_TERMS_CONTAINING.format(clauses=clauses), patterns)

    def index(self):
        """
        Saves any remaining cached terms to the database.
        """

        for term, (nuids, nfreqs) in self.terms.items():
            # Retrieve existing uids/freqs
            uids, freqs = self.lookup(term)

            if uids:
                uids.extend(nuids)
                freqs.extend(nfreqs)
            else:
                uids, freqs = nuids, nfreqs

            # Always save as little endian
            if sys.byteorder == "big":
                uids.byteswap()
                freqs.byteswap()

            # Insert or replace term
            self.cursor.execute(Terms.INSERT_TERM, [term, uids.tobytes(), freqs.tobytes()])

        # Clear cached weights
        self.weights.cache_clear()

        # Reset term cache size
        self.terms, self.cachesize = {}, 0

    def search(self, terms, limit):
        """
        Searches term index a term-at-a-time. Each term frequency sparse array is retrieved
        and used to calculate term match scores.

        This method calculates term scores in two steps as shown below.

          1. Query and score less common term scores first
          2. Merge in common term scores for all documents matching the first query

        This is similar to the common terms query in Apache Lucene.

        Args:
            terms: query terms, documents that match a term starting with "-" are excluded
            limit: maximum results

        Returns:
            list of (id, score)
        """

        # Nothing indexed - the term database was never initialized or every document is deleted
        if not self.count():
            return []

        # Initialize scores array
        scores = np.zeros(len(self.ids), dtype=np.float32)

        # Apply term expansion
        with self.lock:
            terms, excludes = self.split(terms)
            terms, excludes = self.expand(terms), [[self.expand([term]) for term in word] for word in excludes]

        # Debug logging for terms
        logger.debug(" ".join(["%s"] * len(terms)), *terms)

        # Score less common terms
        terms, skipped, hasscores = Counter(terms), {}, False
        for term, freq in terms.items():
            # Compute or lookup term weights
            uids, weights = self.weights(term)
            if uids is not None:
                # Term considered common if it appears in more than 10% of index
                if len(uids) <= self.cutoff * len(self.ids):
                    # Add scores
                    scores[uids] += freq * weights

                    # Set flag that scores have been calculated for at least one term
                    hasscores = True
                else:
                    skipped[term] = freq

        # Remove documents with excluded words. Adding common term scores to -inf can't restore them.
        for word in excludes:
            scores[functools.reduce(np.intersect1d, [self.matches(terms) for terms in word])] = -np.inf

        # Merge in common term scores and return top n matches
        return self.topn(scores, limit, hasscores, skipped)

    def escape(self, query):
        """
        Escapes query operators.

        Args:
            query: query

        Returns:
            query with query operators escaped
        """

        return query.replace("*", Terms.ASTERISK)

    def count(self):
        """
        Number of elements in the scoring index.

        Returns:
            count
        """

        return len(self.ids) - len(self.deletes)

    def load(self, path):
        """
        Loads terms database from path. This method loads document attributes into memory.

        Args:
            path: path to read terms database
        """

        # Load an existing terms database
        self.connection = self.connect(path)
        self.cursor = self.connection.cursor()
        self.path = path

        # Load document attributes
        self.ids, self.deletes, self.lengths = [], [], array("q")

        self.cursor.execute(Terms.SELECT_DOCUMENTS)
        for indexid, uid, deleted, length in self.cursor:
            # Index id - id
            self.ids.append(uid)

            # Deleted flag
            if deleted:
                self.deletes.append(indexid)

            # Index id - length
            self.lengths.append(length)

        # Retain integer inference for legacy indexes with plain TEXT ids.
        if all(isinstance(uid, str) and uid.isdigit() for uid in self.ids):
            self.ids = [int(uid) for uid in self.ids]
        else:
            # Serialized ids preserve types, including numeric strings and mixed string/integer ids.
            serializer = SerializeFactory.create()
            self.ids = [serializer.loadbytes(uid) if isinstance(uid, bytes) else uid for uid in self.ids]

        # Clear cache
        self.weights.cache_clear()

    def save(self, path):
        """
        Saves terms database to path. This method creates or replaces document attributes into the database.

        Args:
            path: path to write terms database
        """

        # Initialize database, if necessary
        self.initialize()

        # Clear documents table
        self.cursor.execute(Terms.DELETE_DOCUMENTS)

        # Serialize ids as BLOBs so SQLite TEXT affinity does not discard their types.
        serializer = SerializeFactory.create()
        deletes = set(self.deletes)
        for i, uid in enumerate(self.ids):
            self.cursor.execute(Terms.INSERT_DOCUMENT, [i, serializer.savebytes(uid), 1 if i in deletes else 0, self.lengths[i]])

        # Temporary database
        if not self.path:
            # Save temporary database
            self.connection.commit()

            # Copy data from current to new
            connection = self.copy(path)

            # Close temporary database
            self.connection.close()

            # Point connection to new connection
            self.connection = connection
            self.cursor = self.connection.cursor()
            self.path = path

        # Paths are equal, commit changes
        elif self.path == path:
            self.connection.commit()

        # New path is different from current path, copy data and continue using current connection
        else:
            self.copy(path).close()

    def close(self):
        """
        Close and free resources used by this instance.
        """

        # Close connection
        if self.connection:
            self.connection.close()

    def initialize(self):
        """
        Creates connection and initial database schema if no connection exists.
        """

        if not self.connection:
            # Create term database
            self.connection = self.connect()
            self.cursor = self.connection.cursor()

            # Create initial schema
            self.cursor.execute(Terms.CREATE_TERMS)
            self.cursor.execute(Terms.CREATE_DOCUMENTS)

    def connect(self, path=""):
        """
        Creates a new term database connection.

        Args:
            path: path to term database file

        Returns:
            connection
        """

        connection = sqlite3.connect(path, check_same_thread=False)

        # Enable WAL mode, if necessary
        if self.config.get("wal"):
            connection.execute("PRAGMA journal_mode=WAL")

        return connection

    def copy(self, path):
        """
        Copies content from current terms database into target.

        Args:
            path: target database path

        Returns:
            new database connection
        """

        # Delete existing file, if necessary
        if os.path.exists(path):
            os.remove(path)

        # Create new connection
        connection = self.connect(path)

        if self.connection.in_transaction:
            # The backup call will hang if there are uncommitted changes, need to copy over
            # with iterdump (which is much slower)
            for sql in self.connection.iterdump():
                connection.execute(sql)
        else:
            # Database is up to date, can do a more efficient copy with SQLite C API
            self.connection.backup(connection)

        return connection

    def add(self, indexid, term, freq):
        """
        Adds a term frequency entry.

        Args:
            indexid: internal index id
            term: term
            freq: term frequency
        """

        # Get or create uids and freqs arrays
        if term not in self.terms:
            self.terms[term] = (array("q"), array("q"))

        # Append uids and freqs
        ids, freqs = self.terms[term]
        ids.append(indexid)
        freqs.append(freq)

    def lookup(self, term):
        """
        Retrieves a term frequency sparse array.

        Args:
            term: term to lookup

        Returns:
            term frequency sparse array
        """

        uids, freqs = None, None

        result = self.cursor.execute(Terms.SELECT_TERMS, [term]).fetchone()
        if result:
            uids, freqs = (array("q"), array("q"))
            uids.frombytes(result[0])
            freqs.frombytes(result[1])

            # Storage format is always little endian
            if sys.byteorder == "big":
                uids.byteswap()
                freqs.byteswap()

        return uids, freqs

    def split(self, terms):
        """
        Splits terms into included and excluded terms. Excluded terms start with "-", a backslash escapes the "-".

        Args:
            terms: list of terms

        Returns:
            (included terms, list of terms per excluded word)
        """

        includes, excludes = [], []
        for term in terms:
            if len(term) > 1 and term[0] == "-":
                excludes.append(term[1:].split())
            else:
                includes.append(term[1:] if term.startswith("\\-") else term)

        return includes, excludes

    def expand(self, terms):
        """
        Expands a list of terms using the following term expansion rules.

          - Asterisks (*) for wildcard expressions
          - In wildcard expressions, SQL LIKE % and _ remain wildcards; backslash escapes literal characters

        Args:
            terms: list of terms

        Returns:
            expanded terms list
        """

        results = []
        for term in terms:
            # Wildcard expressions
            if Terms.ASTERISK in term:
                # Require a prefix or suffix
                if term.replace(Terms.ASTERISK, "").strip():
                    term = term.replace(Terms.ASTERISK, "%")
                    result = self.cursor.execute(Terms.WILDCARD_TERMS, [term])
                    results.extend([t for t, in result])
            else:
                results.append(term)

        return results

    def matches(self, terms):
        """
        Finds documents with at least one of the input terms.

        Args:
            terms: list of terms

        Returns:
            array of index ids
        """

        uids = [self.weights(term)[0] for term in terms]
        return np.concatenate([np.empty(0, dtype=np.int64)] + [x for x in uids if x is not None])

    @functools.lru_cache(maxsize=500)
    def weights(self, term):
        """
        Computes a term weights sparse array for term. This method is wrapped with a least recently used cache,
        which will return common term weights from the cache.

        Args:
            term: term

        Returns:
            term weights sparse array
        """

        lengths = np.frombuffer(self.lengths, dtype=np.int64)

        with self.lock:
            uids, freqs = self.lookup(term)
            weights = None

        if uids:
            uids, freqs = np.frombuffer(uids, dtype=np.int64), np.frombuffer(freqs, dtype=np.int64)

            # Deleted documents stay in the term frequency arrays, skip them so they don't count towards term weights
            if self.deletes:
                keep = ~np.isin(uids, self.deletes)
                uids, freqs = uids[keep], freqs[keep]

            weights = self.score(freqs, self.idf[term], lengths[uids]).astype(np.float32)

        return uids, weights

    def topn(self, scores, limit, hasscores, skipped):
        """
        Get topn scores from an partial scores array.

        Args:
            scores: partial scores array with scores for less common terms
            limit: maximum results
            hasscores: True if partial scores array has any nonzero scores, False otherwise
            skipped: terms skipped in initial query

        Returns:
            topn scores
        """

        # A nonpositive limit has no candidates
        if limit <= 0:
            return []

        # Calculate topn candidates to consider
        # Require at least one positive score, set topn to smaller of limit * 5 or number of scores
        topn = min(len(scores), limit * 5)

        # Get topn candidates, allows for score shifting when adding in common term scores
        matches = self.candidates(scores, topn)
        if hasscores and skipped and 0 < topn < len(scores):
            # The first partitioned candidate holds the cutoff score.
            cutoff = scores[matches[0]]
            if cutoff > 0 and np.count_nonzero(scores >= cutoff) > topn:
                matches = np.flatnonzero(scores >= cutoff)

        if hasscores:
            # Only keep candidates that match the less common terms. Other candidates have a zero score and are
            # picked by their position in the index.
            matches = matches[scores[matches] > 0]

            # Score the common terms for all documents when there aren't enough candidates to fill the limit
            hasscores = len(matches) >= limit

        # Merge in scores for more common terms
        self.merge(scores, matches, hasscores, skipped)

        # Get topn candidates since it was initially skipped above
        if not hasscores:
            matches = self.candidates(scores, topn)

        # Reorder matches using updated scores
        matches = matches[np.argsort(-scores[matches])]

        # Combine ids with scores. Require score > 0.
        return [(self.ids[x], float(scores[x])) for x in matches[:limit] if scores[x] > 0]

    def merge(self, scores, matches, hasscores, terms):
        """
        Merges common term scores into scores array.

        Args:
            scores: partial scores array
            matches: current matches, if any
            hasscores: True if scores has current matches, False otherwise
            terms: common terms
        """

        for term, freq in terms.items():
            # Compute or lookup term weights
            uids, weights = self.weights(term)

            # Filter to topn matches when partial scores array has nonzero scores
            if hasscores:
                # Find indices in match ids for uids
                indices = np.searchsorted(uids, matches)

                # Filter matches that don't exist in uids
                indices = [x for i, x in enumerate(indices) if x < len(uids) and uids[x] == matches[i]]

                # Filter to matching uids and weights
                uids, weights = uids[indices], weights[indices]

            # Update scores
            scores[uids] += freq * weights

        # Common term scores can restore deleted candidates; clear them after merging.
        scores[self.deletes] = 0

    def candidates(self, scores, topn):
        """
        Gets the topn scored candidates. This method ignores deleted documents.

        Args:
            scores: scores array
            topn: topn elements

        Returns:
            topn scored candidates
        """

        # Clear deletes
        scores[self.deletes] = 0

        # Get topn candidates
        return np.argpartition(scores, -topn)[-topn:]
