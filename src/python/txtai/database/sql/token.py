"""
Token module
"""

import re


class Token:
    """
    Methods to check for token type.
    """

    # Similar token replacement
    SIMILAR_TOKEN = "__SIMILAR__"

    # Default distinct token
    DISTINCT = ["distinct"]

    # Default alias token
    ALIAS = ["as"]

    # Functions that take a type name after an alias token, i.e. cast(a as integer)
    CAST = ["cast", "try_cast"]

    # Aggregate functions, these collapse rows into a single row when there is no GROUP BY clause
    AGGREGATES = ["avg", "count", "group_concat", "max", "min", "sum", "total"]

    # Default list of comparison operators
    OPERATORS = [
        "=",
        "==",
        "!=",
        "<>",
        ">",
        ">=",
        "<",
        "<=",
        "+",
        "-",
        "*",
        "/",
        "%",
        "||",
        "not",
        "between",
        "like",
        "is",
        "glob",
        "regexp",
        "escape",
        "collate",
    ]

    # Operator followed by a collation name, which is not a column, i.e. a collate nocase
    COLLATE = ["collate"]

    # Default list of logic separators
    LOGIC_SEPARATORS = ["and", "or"]

    # Default list of conditional keywords, i.e. case when a = 1 then b else c end
    CONDITIONALS = ["case", "when", "then", "else", "end"]

    # Default list of sort order operators
    SORT_ORDER = ["asc", "desc"]

    # Nulls sort order modifiers, i.e. order by score nulls last
    NULLS = ["nulls first", "nulls last"]

    # Default list of keyword literals
    LITERALS = ["true", "false", "null"]

    # Numeric literals, including exponent notation
    NUMERIC = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")

    @staticmethod
    def get(tokens, x):
        """
        Gets token at position x. This method will validate position is valid within tokens.

        Args:
            tokens: input tokens
            x: position to retrieve

        Returns:
            tokens[x] if x is a valid position, None otherwise
        """

        if 0 <= x < len(tokens):
            return tokens[x]

        return None

    @staticmethod
    def isaggregate(tokens, x):
        """
        Checks if tokens[x] is an aggregate function call.

        Args:
            tokens: input tokens
            x: current position

        Returns:
            True if tokens[x] is an aggregate function call, False otherwise
        """

        # True if an aggregate function name is followed by an open paren
        return tokens[x].lower() in Token.AGGREGATES and Token.get(tokens, x + 1) == "("

    @staticmethod
    def isalias(tokens, x, alias):
        """
        Checks if tokens[x] is an alias keyword.

        Args:
            tokens: input tokens
            x: current position
            alias: if column alias processing is enabled

        Returns:
            True if tokens[x] is an alias token, False otherwise
        """

        prior = Token.get(tokens, x - 1)
        token = tokens[x]

        # True if prior token is not a separator, grouping token, distinct token, operator, conditional keyword or logic separator and
        # current token is either a column token or quoted token. Conditional keywords open an expression, end closes it like ")".
        return (
            alias
            and x > 0
            and not Token.isseparator(prior)
            and not Token.isgroupstart(prior)
            and not Token.isdistinct(prior)
            and not Token.isoperator(prior)
            and not (Token.isconditional(prior) and prior.lower() != "end")
            and not Token.islogicseparator(prior)
            and (Token.iscolumn(token) or Token.isquoted(token))
        )

    @staticmethod
    def isaliastoken(token):
        """
        Checks if token is the alias keyword.

        Args:
            token: token to test

        Returns:
            True if this token is an alias keyword, False otherwise
        """

        # Token is the alias keyword
        return token and token.lower() in Token.ALIAS

    @staticmethod
    def isattribute(tokens, x):
        """
        Checks if tokens[x] is an attribute.

        Args:
            tokens: input tokens
            x: current position

        Returns:
            True if tokens[x] is an attribute, False otherwise
        """

        # True if token is a column and next token is not an operator
        return Token.iscolumn(tokens[x]) and not Token.isoperator(Token.get(tokens, x + 1))

    @staticmethod
    def isbracket(token):
        """
        Checks if token is an open bracket.

        Args:
            token: token to test

        Returns:
            True if token is an open bracket, False otherwise
        """

        # Token is a bracket
        return token == "["

    @staticmethod
    def iscast(token):
        """
        Checks if token is a cast function name.

        Args:
            token: token to test

        Returns:
            True if this token is a cast function, False otherwise
        """

        # Token is a cast function
        return token and token.lower() in Token.CAST

    @staticmethod
    def iscollate(token):
        """
        Checks if token is a collate operator.

        Args:
            token: token to test

        Returns:
            True if this token is a collate operator, False otherwise
        """

        # Token is a collate operator
        return token and token.lower() in Token.COLLATE

    @staticmethod
    def iscolumn(token):
        """
        Checks if token is a column name.

        Args:
            token: token to test

        Returns:
            True if this token is a column name token, False otherwise
        """

        # Columns are not operators, conditional keywords, logic separators, literals or sort order tokens
        return (
            token
            and not Token.isoperator(token)
            and not Token.isconditional(token)
            and not Token.islogicseparator(token)
            and not Token.isliteral(token)
            and not Token.issortorder(token)
        )

    @staticmethod
    def iscompound(tokens, x):
        """
        Checks if tokens[x] is a compound expression.

        Args:
            tokens: input tokens
            x: current position

        Returns:
            True if tokens[x] is a compound expression, False otherwise
        """

        # Compound expression is defined as: <column> <operator(s)> <column>
        return Token.isoperator(tokens[x]) and (Token.iscolumn(Token.get(tokens, x - 1)) or Token.iscolumn(Token.get(tokens, x + 1)))

    @staticmethod
    def isconditional(token):
        """
        Checks if token is a conditional keyword.

        Args:
            token: token to test

        Returns:
            True if this token is a conditional keyword, False otherwise
        """

        # Token is a conditional keyword
        return token and token.lower() in Token.CONDITIONALS

    @staticmethod
    def isdistinct(token):
        """
        Checks if token is the distinct keyword.

        Args:
            token: token to test

        Returns:
            True if this token is a distinct keyword, False otherwise
        """

        # Token is the distinct keyword
        return token and token.lower() in Token.DISTINCT

    @staticmethod
    def isfunction(tokens, x):
        """
        Checks if tokens[x] is a function.

        Args:
            tokens: input tokens
            x: current position

        Returns:
            True if tokens[x] is a function, False otherwise
        """

        # True if a column token is followed by an open paren
        return Token.iscolumn(tokens[x]) and Token.get(tokens, x + 1) == "("

    @staticmethod
    def isgroupstart(token):
        """
        Checks if token is a group start token.

        Args:
            token: token to test

        Returns:
            True if token is a group start token, False otherwise
        """

        # Token is a paren
        return token == "("

    @staticmethod
    def isliteral(token):
        """
        Checks if token is a literal.

        Args:
            token: token to test

        Returns:
            True if this token is a literal, False otherwise
        """

        # Literals are wrapped in quotes, parens, wildcards, numeric or keyword literals.
        return token and (token.startswith(("'", '"', ",", "(", ")", "*")) or Token.NUMERIC.fullmatch(token) or token.lower() in Token.LITERALS)

    @staticmethod
    def islogicseparator(token):
        """
        Checks if token is a logic separator token.

        Args:
            token: token to test

        Returns:
            True if this token is a logic separator, False otherwise
        """

        # Token is a logic separator
        return token and token.lower() in Token.LOGIC_SEPARATORS

    @staticmethod
    def isnulls(tokens, x):
        """
        Checks if tokens[x] starts a nulls sort order modifier.

        Args:
            tokens: input tokens
            x: current position

        Returns:
            True if tokens[x] and tokens[x + 1] are a nulls sort order modifier, False otherwise
        """

        # Nulls sort order modifier, i.e. nulls first or nulls last
        return " ".join(tokens[x : x + 2]).lower() in Token.NULLS

    @staticmethod
    def isoperator(token):
        """
        Checks if token is an operator token.

        Args:
            token: token to test

        Returns:
            True if this token is an operator, False otherwise
        """

        # Token is an operator
        return token and token.lower() in Token.OPERATORS

    @staticmethod
    def isquoted(token):
        """
        Checks if token is quoted.

        Args:
            token: token to test

        Returns:
            True if this token is quoted, False otherwise
        """

        # Token is quoted
        return token.startswith(("'", '"')) and token.endswith(("'", '"'))

    @staticmethod
    def isseparator(token):
        """
        Checks if token is a separator token.

        Args:
            token to test

        Returns:
            True if this token is a separator, False otherwise
        """

        # Token is a comma
        return token == ","

    @staticmethod
    def issimilar(tokens, x, similar):
        """
        Checks if tokens[x] is a similar() function.

        Args:
            tokens: input tokens
            x: current position
            similar: list where similar function call parameters are stored, can be None in which case similar processing is skipped

        Returns:
            True if tokens[x] is a similar clause
        """

        # True if a "similar" token is followed by an open paren
        return similar is not None and tokens[x].lower() == "similar" and Token.get(tokens, x + 1) == "("

    @staticmethod
    def issortorder(token):
        """
        Checks if token is a sort order token.

        Args:
            token: token to test

        Returns:
            True if this token is a sort order operator, False otherwise
        """

        # Token is a sort order operator
        return token and token.lower() in Token.SORT_ORDER

    @staticmethod
    def normalize(token):
        """
        Applies a normalization algorithm to the input token as follows:
            - Strip single and double quotes
            - Make lowercase

        Args:
            token: input token

        Returns:
            normalized token
        """

        # Lowercase, replace and return
        return token.lower().replace("'", "").replace('"', "")

    @staticmethod
    def sortorder(clause):
        """
        Splits an order by clause into the expression and sort order.

        Args:
            clause: order by clause

        Returns:
            (expression, True if descending, True if NULLs sort last)
        """

        # Read nulls sort order modifier
        nulls = None
        if clause.lower().endswith((" nulls first", " nulls last")):
            clause, _, nulls = clause.rsplit(None, 2)

        # Read sort order
        descending = clause.lower().endswith(" desc")
        if descending or clause.lower().endswith(" asc"):
            clause = clause.rsplit(None, 1)[0]

        # NULLs sort first by default like in some databases (last when descending)
        return clause.strip(), descending, nulls.lower() == "last" if nulls else descending

    @staticmethod
    def wrapspace(text, token):
        """
        Applies whitespace wrapping rules to token.

        Args:
            text: current text buffer
            token: token to add

        Returns:
            token with whitespace rules applied
        """

        # Wildcards have no whitespace. Need special case since * is also multiply which does have whitespace.
        if token in ["*"] and (not text or text.endswith((" ", "("))):
            return token

        # Operator whitespace
        if Token.isoperator(token) or Token.islogicseparator(token) or token.lower() in ["in"]:
            return f" {token} " if not text.endswith(" ") else f"{token} "

        # Comma whitespace
        if Token.isseparator(token):
            return f"{token} "

        # No whitespace if any of the following is True
        if not text or text.endswith((" ", "(", "[")) or token in ["(", "[", ")", "]"] or token.startswith("."):
            return token

        # Default is to add leading whitespace
        return f" {token}"
