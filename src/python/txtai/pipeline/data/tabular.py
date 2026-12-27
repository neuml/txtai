"""
Tabular module
"""

import os

# Conditional import
try:
    import pandas as pd

    PANDAS = True
except ImportError:
    PANDAS = False

from ..base import Pipeline

from .safeopen import SafeOpen


class Tabular(Pipeline):
    """
    Splits tabular data into rows and columns.
    """

    def __init__(self, idcolumn=None, textcolumns=None, content=False, headers=None, safeopen=False, dtype=None):
        """
        Creates a new Tabular pipeline.

        Args:
            idcolumn: column name to use for row id
            textcolumns: list of columns to combine as a text field
            content: if True, a dict per row is generated with all fields. If content is a list, a subset of fields
                     is included in the generated rows.
            headers: optional HTTP headers, only used by the safeopen path validator
            safeopen: if safe validation checks should be enabled for local file reads. When set, only files
                      in the safeopen directory (defaults to the temp dir) can be read. Defaults to False so
                      direct library use is unchanged.
            dtype: optional data type(s) passed to pandas.read_csv when reading CSV files. Accepts a single type or
                   a dict of column name to type, e.g. {"postcode": str} to preserve leading zeros. Defaults to None,
                   which lets pandas infer column types.
        """

        if not PANDAS:
            raise ImportError('Tabular pipeline is not available - install "pipeline" extra to enable')

        self.idcolumn = idcolumn
        self.textcolumns = textcolumns
        self.content = content
        self.dtype = dtype

        # Safe open mode. When enabled, local file reads are confined to the safeopen directory. This mirrors
        # the textractor and urlretrieve pipelines, which already route reads through SafeOpen.
        self.safeopen = SafeOpen(headers, safeopen)

    def __call__(self, data):
        """
        Splits data into rows and columns.

        Args:
            data: input data

        Returns:
            list of (id, text, tag)
        """

        items = [data] if not isinstance(data, list) else data

        # Combine all rows into single return element
        results = []
        dicts = []

        for item in items:
            # Local CSV file
            if isinstance(item, str):
                _, extension = os.path.splitext(item)
                extension = extension.replace(".", "").lower()

                # Validate the path, applying safeopen confinement when enabled
                # (raises IOError if the path is outside the safeopen directory)
                # When safeopen is disabled this is a no-op.
                path, exists = self.safeopen.valid(item)

                if extension == "csv" and exists:
                    results.append(self.process(self.fromcsv(path)))
                else:
                    raise ValueError(f"Invalid local file path or file not found: {item}")

            # Dict
            if isinstance(item, dict):
                dicts.append(item)

            # List of dicts
            elif isinstance(item, list):
                results.append(self.process(self.fromrecords(item)))

        if dicts:
            rows = self.process(self.fromrecords(dicts))

            # A single dict input returns all of its rows, same as a single CSV file input
            if not isinstance(data, list):
                return rows

            results.extend(rows)

        return results[0] if not isinstance(data, list) else results

    def fromcsv(self, path):
        """
        Builds a dataframe from a CSV file without rounding IDs when a value is missing.

        Args:
            path: path to CSV file

        Returns:
            DataFrame
        """

        df = pd.read_csv(path, dtype=self.dtype)
        if self.dtype is None and df.dtypes.get(self.idcolumn) == float:
            # A missing ID makes pandas read integers as floats. Infer the type from the IDs that are present.
            ids = pd.read_csv(path, dtype=str)[self.idcolumn].dropna()
            df[self.idcolumn] = pd.to_numeric(ids).astype(object)

        return df

    def fromrecords(self, records):
        """
        Builds a dataframe from records without rounding IDs when a value is missing.
        """

        df = pd.DataFrame(records)
        if self.idcolumn is not None and self.idcolumn in df.columns and all(isinstance(record, dict) for record in records):
            # Read IDs from the original records, not from the already inferred dataframe.
            df[self.idcolumn] = pd.Series([record.get(self.idcolumn) for record in records], index=df.index, dtype=object)

        return df

    def process(self, df):
        """
        Extracts a list of (id, text, tag) tuples from a dataframe.

        Args:
            df: DataFrame to extract content from

        Returns:
            list of (id, text, tag)
        """

        rows = []

        # Columns to use for text
        columns = self.textcolumns
        if not columns:
            columns = list(df.columns)
            if self.idcolumn is not None and self.idcolumn in columns:
                columns.remove(self.idcolumn)

        # Transform into (id, text, tag) tuples
        # Tuple iteration preserves column types instead of coercing each row to one dtype.
        for index, values in zip(df.index, df.itertuples(index=False, name=None)):
            row = dict(zip(df.columns, values))
            # Coerce NaN ids to None so the row-index fallback applies.
            uid = self.column(row.get(self.idcolumn)) if self.idcolumn is not None else index
            uid = uid if uid is not None else index
            text = self.concat(row, columns)

            rows.append((uid, text, None))

            # Also add row for content
            if isinstance(self.content, list):
                row = {column: self.column(value) for column, value in row.items() if column in self.content}
                rows.append((uid, row, None))
            elif self.content:
                row = {column: self.column(value) for column, value in row.items()}
                rows.append((uid, row, None))

        return rows

    def concat(self, row, columns):
        """
        Builds a text field from row using columns.

        Args:
            row: input row
            columns: list of columns to join together

        Returns:
            text
        """

        parts = []
        for column in columns:
            column = self.column(row[column])
            if column is not None and not (isinstance(column, str) and column == ""):
                parts.append(str(column))

        return ". ".join(parts) if parts else None

    def column(self, value):
        """
        Applies column standardization logic:
            - Replace NaN values with None

        Args:
            value: input value

        Returns:
            formatted value
        """

        # Check for null - only scalars can be null, lists and arrays are kept as is
        return None if pd.api.types.is_scalar(value) and pd.isnull(value) else value
