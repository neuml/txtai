"""
Data module
"""

from .tokens import Tokens


class Data:
    """
    Base data tokenization class.
    """

    def __init__(self, tokenizer, columns, maxlength):
        """
        Creates new base instance for tokenizing data.

        Args:
            tokenizer: model tokenizer
            columns: column names
            maxlength: maximum sequence length
        """

        self.tokenizer = tokenizer
        self.columns = columns
        self.maxlength = maxlength

    def __call__(self, train, validation, workers, batch):
        """
        Tokenizes training and validation data and returns processed datasets.

        Args:
            train: training data
            validation: validation data
            workers: number of concurrent tokenizers when processing datasets, only main process used when set to None
            batch: tokenize batch size

        Returns:
            (train, validation)
        """

        return (
            self.prepare(train, self.process, workers, batch),
            self.prepare(validation, self.process, workers, batch) if validation is not None else None,
        )

    def prepare(self, data, fn, workers, batch):
        """
        Prepares and tokenizes data for training.

        Args:
            data: input data
            fn: tokenize processing function to apply
            workers: number of concurrent tokenizers when processing datasets, only main process used when set to None
            batch: tokenize batch size

        Returns:
            tokens
        """

        # Check for column_names, pandas DataFrames also have a map method
        if hasattr(data, "column_names"):
            # Hugging Face dataset
            tokens = data.map(fn, batched=True, batch_size=batch, num_proc=workers, remove_columns=data.column_names)
        else:
            # Re-orient data into columns for efficient batch tokenization
            columns = {}
            if hasattr(data, "columns"):
                # Polars/pandas DataFrame
                for column in data.columns:
                    columns[column] = list(data[column])
            else:
                # Iterable dicts, consumed once so generators are not held as
                # rows. A column first seen in a later row is backfilled with
                # None for the rows before it, and a row missing a key gets
                # None in that column, so later rows never shift into the
                # wrong position.
                count = 0
                for row in data:
                    for column in row.keys():
                        if column not in columns:
                            columns[column] = [None] * count

                    for column in columns:
                        columns[column].append(row.get(column))

                    count += 1

            # Process column-oriented data
            tokens = Tokens(fn(columns))

        return tokens

    def labels(self, data):
        """
        Extracts a list of unique labels from data.

        Args:
            data: input data

        Returns:
            list of unique labels
        """

        # Last column is label
        column = self.columns[-1]

        # Return length of labels if it's an array
        length = self.length(next(iter(data[column])) if hasattr(data, "columns") else data[0][column])
        if length:
            return length

        if hasattr(data, "column_names"):
            # Hugging Face dataset
            labels = sorted(data.unique(self.columns[-1]))
        elif hasattr(data, "columns"):
            # Polars/pandas DataFrame
            labels = sorted(data[self.columns[-1]].unique())
        else:
            # Iterable dicts
            labels = sorted({row[self.columns[-1]] for row in data})

        # Labels are single numeric values per entry
        #   - Consider a regression task if at least one label isn't an integer
        #   - Otherwise use the highest integer label plus one for a classification task
        return 1 if [x for x in labels if float(x) != int(x)] else max((int(x) for x in labels), default=-1) + 1

    def process(self, data):
        """
        Tokenizes batch of input data

        Args:
            data: input data batch

        Returns:
            tokenized data
        """

        return data

    def length(self, value):
        """
        Returns the length of value if value has a len function defined. Otherwise,
        None is returned.

        Args:
            value: value to check

        Returns:
            length of value if available, otherwise returns None
        """

        return len(value) if hasattr(value, "__len__") else None
