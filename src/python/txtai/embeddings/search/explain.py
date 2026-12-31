"""
Explain module
"""


class Explain:
    """
    Explains the importance of each token in an input text element for a query. This method creates n permutations of the input text, where n
    is the number of tokens in the input text. This effectively masks each token to determine its importance to the query.
    """

    def __init__(self, embeddings):
        """
        Creates a new explain action.

        Args:
            embeddings: embeddings instance
        """

        self.embeddings = embeddings
        self.content = embeddings.config.get("content")

        # Alias embeddings attributes
        self.database = embeddings.database

    def __call__(self, queries, texts, limit):
        """
        Explains the importance of each input token in text for a list of queries.

        Args:
            queries: input queries
            texts: optional list of (text|list of tokens), otherwise runs search queries
            limit: optional limit if texts is None

        Returns:
            list of dict per input text per query where a higher token scores represents higher importance relative to the query
        """

        # Construct texts elements per query
        texts = self.texts(queries, texts, limit)

        # Explain each query-texts combination
        return [self.explain(query, texts[x]) for x, query in enumerate(queries)]

    def texts(self, queries, texts, limit):
        """
        Constructs lists of dict for each input query.

        Args:
            queries: input queries
            texts: optional list of texts
            limit: optional limit if texts is None

        Returns:
            lists of dict for each input query
        """

        # Calculate similarity scores per query if texts present
        if texts:
            results = []
            for scores in self.embeddings.batchsimilarity(queries, texts):
                results.append([{"id": uid, "text": texts[uid], "score": score} for uid, score in scores])

            return results

        # Query for results if texts is None and content is enabled
        return self.embeddings.batchsearch(queries, limit) if self.content else [[]] * len(queries)

    def explain(self, query, texts):
        """
        Explains the importance of each input token in text for a list of queries.

        Args:
            query: input query
            texts: list of text

        Returns:
            list of {"id": value, "text": value, "score": value, "tokens": value} covering each input text element
        """

        # Explain results
        results = []

        # Parse out similar clauses, if necessary
        if self.database:
            # Parse query
            query = self.database.parse(query)

            # Extract query text from similar clauses. Only the first argument is query text, the rest are
            # candidates, index and weights.
            query = " ".join([clause[0] for clause in query["similar"]]) if "similar" in query else None

        # Return original texts if query, text or score not present
        if not query or not texts or "score" not in texts[0] or "text" not in texts[0]:
            return texts

        # Calculate result per input text element
        for result in texts:
            text = result["text"]

            # Results without text (i.e. objects) don't have tokens to explain
            if text is not None:
                tokens = text if isinstance(text, list) else text.split()

                # Create permutations of input text, masking each token to determine importance. Permutations have the same type
                # as the input text, so the vector model prepares them the same way as the full text (i.e. tokenization).
                permutations = []
                for i in range(len(tokens)):
                    data = tokens.copy()
                    data.pop(i)
                    permutations.append(data if isinstance(text, list) else " ".join(data))

                # Calculate similarity for the full text and each input text permutation. The full text similarity is the
                # baseline, since the result score can come from a different scoring method (i.e. hybrid or keyword scores).
                scores = dict(self.embeddings.similarity(query, [text] + permutations))
                baseline = scores.pop(0)

                # Append tokens to result, signed score delta is the importance
                result["tokens"] = [(token, baseline - scores[i + 1]) for i, token in enumerate(tokens)]

            # Add data sorted in index order
            results.append(result)

        # Sort by descending score, with rows matched only by a SQL filter last
        return sorted(results, key=lambda x: (x["score"] is not None, x["score"]), reverse=True)
