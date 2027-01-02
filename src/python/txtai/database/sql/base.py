"""
SQL module
"""

from io import StringIO
from shlex import shlex
from uuid import uuid4

from .error import SQLError
from .expression import Expression
from .token import Token


class SQL:
    """
    Translates txtai SQL statements into database native queries.
    """

    # List of clauses to parse
    CLAUSES = ["select", "from", "where", "group", "having", "order", "limit", "offset"]

    # Placeholder used to keep escaped quotes in a string literal as a single token
    ESCAPEDQUOTE = "__ESCAPEDQUOTE__"

    def __init__(self, database=None, tolist=False):
        """
        Creates a new SQL query parser.

        Args:
            database: database instance that provides resolver callback, if any
            tolist: outputs expression lists if True, expression text otherwise, defaults to False
        """

        # Expression parser
        self.expression = Expression(database.resolve if database else self.defaultresolve, tolist)

    def __call__(self, query):
        """
        Parses an input SQL query and normalizes column names in the query clauses. This method will also embed
        similarity search placeholders into the query.

        Args:
            query: input query

        Returns:
            {clause name: clause text}
        """

        clauses = None
        if self.issql(query):
            # Multiple statements are not supported
            components = [x for x in query.split(";") if x.strip()]
            if len(components) > 1:
                raise SQLError("Multiple SQL statements are not supported. Pass values that contain a semicolon as a bind parameter.")
            query = components[0]

            # Tokenize query
            tokens, positions = self.tokenize(query)

            # Alias clauses and similar queries
            aliases, similar = {}, []

            # Parse SQL clauses
            clauses = {
                "select": self.parse(tokens, positions, "select", alias=True, aliases=aliases),
                "where": self.parse(tokens, positions, "where", aliases=aliases, similar=similar),
                "groupby": self.parse(tokens, positions, "group", offset=2, aliases=aliases),
                "having": self.parse(tokens, positions, "having", aliases=aliases),
                "orderby": self.parse(tokens, positions, "order", offset=2, aliases=aliases),
                "limit": self.parse(tokens, positions, "limit", aliases=aliases),
                "offset": self.parse(tokens, positions, "offset", aliases=aliases),
            }

            # Flag aggregate queries. These return a single row unless grouped, window functions don't aggregate rows.
            if "aggregate" in positions and "over" not in positions:
                clauses["aggregate"] = True

            # Add parsed similar queries, if any
            if similar:
                clauses["similar"] = similar

            # Add select column aliases, if any
            if aliases:
                clauses["aliases"] = aliases

            # Flag if the query is ordered by score desc first, the default order. A select alias named score replaces the similarity score.
            orderby = clauses["orderby"]
            order = (orderby if self.expression.tolist else orderby.split(","))[0].lower() if orderby else "score desc"
            clauses["scoreorder"] = Token.sortorder(order) == ("score", True, True) and "score" not in aliases

        # Return clauses, default to full query if this is not a SQL query
        return clauses if clauses else {"similar": [[query]]}

    # pylint: disable=W0613
    def defaultresolve(self, name, alias=None):
        """
        Default resolve function. Performs no processing, only returns name.

        Args:
            name: query column name
            alias: alias name, defaults to None

        Returns:
            name
        """

        return name

    def issql(self, query):
        """
        Detects if this is a SQL query.

        Args:
            query: input query

        Returns:
            True if this is a valid SQL query, False otherwise
        """

        if isinstance(query, str):
            # Reduce query to a lower-cased single line stripped of leading/trailing whitespace
            query = " ".join(query.lower().split()).strip(" ;")

            # Detect if this is a valid txtai SQL statement
            return query.startswith("select ") and (" from txtai " in query or query.endswith(" from txtai"))

        return False

    def snippet(self, text):
        """
        Parses a partial SQL snippet.

        Args:
            text: SQL snippet

        Returns:
            parsed snippet
        """

        tokens, _ = self.tokenize(text)
        return self.expression(tokens)

    def tokenize(self, query, whitespace=False):
        """
        Tokenizes SQL query into tokens.

        Args:
            query: input query
            whitespace: if True, whitespace is kept as tokens and joining the tokens returns the input query, defaults to False

        Returns:
            (tokenized query, token positions)
        """

        # Escaped quotes are read as adjacent quoted strings by shlex, which splits 'it''s' into 'it' and 's'.
        # Protect them with a placeholder unique to this call so each string literal stays a single token.
        placeholder = f"{SQL.ESCAPEDQUOTE}{uuid4().hex}"
        query = query.replace("''", placeholder)

        # Build a simple SQL lexer
        #   - Runs of punctuation chars are grouped, which builds multi-character comparison operators (<=, !=, ||)
        #   - Arithmetic operators are standalone tokens, so a sign never merges with an operator (a=-1 is a, =, -, 1).
        #     shlex adds - * / to wordchars when punctuation_chars is set, remove them.
        #   - Add additional wordchars to prevent splitting on those values
        #   - Add non-ASCII chars in the query, shlex wordchars are ASCII-only and names are otherwise split at each of those chars
        #   - Disable comments
        tokens = shlex(StringIO(query), punctuation_chars="=!<>|")
        tokens.wordchars = tokens.wordchars.translate(str.maketrans("", "", "-*/")) + ":@#"
        tokens.wordchars += "".join({char for char in query if not char.isascii() and not char.isspace()})
        tokens.commenters = ""
        tokens.whitespace = "" if whitespace else tokens.whitespace
        tokens = list(tokens)

        # Restore escaped quotes
        tokens = [token.replace(placeholder, "''") for token in tokens]

        # Rejoin signed exponents split on punctuation (1e-3 is tokenized as 1e, -, 3)
        x = 0
        while x < len(tokens) - 2:
            if tokens[x][-1] in "eE" and tokens[x + 1] in ("+", "-") and Token.NUMERIC.fullmatch("".join(tokens[x : x + 3])):
                tokens[x : x + 3] = ["".join(tokens[x : x + 3])]
            x += 1

        # Identify sql clause token positions
        positions = {}

        # Get position of clause keywords. For multi-term clauses, validate next token matches as well
        for x, token in enumerate(tokens):
            t = token.lower()
            if t not in positions and t in SQL.CLAUSES and (t not in ["group", "order"] or (x + 1 < len(tokens) and tokens[x + 1].lower() == "by")):
                positions[t] = x

            # Track aggregate function calls in the select clause and window functions (OVER)
            elif "from" not in positions and Token.isaggregate(tokens, x):
                positions.setdefault("aggregate", x)
            elif t == "over":
                positions.setdefault("over", x)

        return (tokens, positions)

    def parse(self, tokens, positions, name, offset=1, alias=False, aliases=None, similar=None):
        """
        Runs query column name to database column name mappings for clauses. This method will also
        parse SIMILAR() function calls, extract parameters for those calls and leave a placeholder
        to be filled in with similarity results.

        Args:
            tokens: query tokens
            positions: token positions - used to locate the start of sql clauses
            name: current query clause name
            offset: how many tokens are in the clause name
            alias: True if terms in the clause should be aliased (i.e. column as alias)
            aliases: dict of generated aliases, if present these tokens should NOT be resolved
            similar: list where parsed similar clauses should be stored

        Returns:
            formatted clause
        """

        clause = None
        if name in positions:
            # Find the next clause token
            end = [positions.get(x, len(tokens)) for x in SQL.CLAUSES[SQL.CLAUSES.index(name) + 1 :]]
            end = min(end) if end else len(tokens)

            # Start after current clause token and end before next clause or end of string
            clause = tokens[positions[name] + offset : end]

            # Parse and resolve parameters
            clause = self.expression(clause, alias, aliases, similar)

        return clause
