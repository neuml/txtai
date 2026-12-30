"""
Ids module
"""


class Ids:
    """
    Resolves internal ids for lists of ids.
    """

    def __init__(self, embeddings):
        """
        Create a new ids action.

        Args:
            embeddings: embeddings instance
        """

        self.database = embeddings.database
        self.ids = embeddings.ids

    def __call__(self, ids):
        """
        Resolve internal ids.

        Args:
            ids: ids

        Returns:
            internal ids
        """

        # Resolve ids using database if available, otherwise fallback to embeddings ids
        results = self.database.ids(ids) if self.database else self.scan(ids)

        # Create dict of id: [iids] given there is a one to many relationship
        # Keys are stringified: graph relationship resolution looks up ids
        # with str(id), and ids stored without content keep their original
        # type (e.g. int), which would otherwise never match.
        ids = {}
        for iid, uid in results:
            uid = str(uid)
            if uid not in ids:
                ids[uid] = []
            ids[uid].append(iid)

        return ids

    def scan(self, ids):
        """
        Scans embeddings ids array for matches when content is disabled.

        Args:
            ids: search ids

        Returns:
            internal ids
        """

        # Find existing ids, comparing string values since relationship ids and stored
        # ids can have different types (e.g. str vs int), like the database id column
        indices = []
        for uid in ids:
            if uid is not None:
                uid = str(uid)
                indices.extend([(index, value) for index, value in enumerate(self.ids) if value is not None and uid == str(value)])

        return indices
