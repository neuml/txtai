"""
HTMLToMarkdown module
"""

import re

from textwrap import indent

# Conditional import
try:
    from bs4 import BeautifulSoup, NavigableString

    SOUP = True
except ImportError:
    SOUP = False

from ..base import Pipeline


class HTMLToMarkdown(Pipeline):
    """
    HTML to Markdown pipeline.

    Markdown formatting is applied for headings, blockquotes, lists, code, tables and text. Visual formatting is also
    included (bold, italic etc).

    This pipeline searches for the best node that has relevant text, often found with an article, main or body tag.
    """

    def __init__(self, paragraphs=False, sections=False):
        """
        Create a new Extract instance.

        Args:
            paragraphs: True if paragraph parsing enabled, False otherwise
            sections: True if section parsing enabled, False otherwise
        """

        if not SOUP:
            raise ImportError('HTMLToMarkdown pipeline is not available - install "pipeline" extra to enable')

        self.paragraphs = paragraphs
        self.sections = sections

    def __call__(self, html):
        """
        Transforms input HTML into Markdown formatted text.

        Args:
            html: input html

        Returns:
            markdown formatted text
        """

        # HTML Parser
        soup = BeautifulSoup(html, features="html.parser")

        # Ignore script and style tags
        for script in soup.find_all(["script", "style"]):
            script.decompose()

        # Replace line breaks with newlines. Table cells and headings must stay on a single line, use a space there.
        for br in soup.find_all("br"):
            parent = br.parent
            br.replace_with(" " if br.find_parent(["th", "td", "h1", "h2", "h3", "h4", "h5", "h6"]) else "\n")

            # Merge the line break with the text around it
            parent.smooth()

        # Check for article sections
        article = next((x for x in ["article", "main"] if soup.find(x)), None)

        # Select section elements. Skip article sections without paragraphs or already included in a parent section.
        # This must run before text is extracted, as that detaches nested lists from their parents.
        nodes = [x for x in soup.find_all(article if article else "body") if not article or (x.find("p") and not x.find_parent(article))]

        # Extract text from each section element
        nodes = [self.process(node, article) for node in nodes]

        # Return extracted text, fallback to default text extraction if no nodes found
        return "\n".join(self.metadata(soup) + nodes) if nodes else self.default(soup)

    def process(self, node, article):
        """
        Extracts text from a node. This method applies transforms for headings, blockquotes, lists, code, tables and text.
        Page breaks are detected and reflected in the output text as a page break character.

        Args:
            node: input node
            article: True if the main section node is an article

        Returns:
            node text
        """

        if self.isheader(node):
            return self.header(node, article)

        if node.name in ("blockquote", "q"):
            return self.block(node, article)

        if node.name in ("ul", "ol"):
            return self.items(node, article)

        if node.name in ("code", "pre"):
            # Code inside a paragraph, list item, table cell or heading is inline code, not a code block
            return f"`{node.text.strip()}`" if self.isinline(node) else self.code(node)

        if node.name == "table":
            return self.table(node, article)

        # Nodes to skip
        if node.name in ("aside",) + (() if article else ("header", "footer")):
            return ""

        # Get page break symbol, if available
        page = node.name and node.get("class") and "page" in node.get("class")

        # Get node children
        children = self.children(node)

        # Join elements into text
        if self.iscontainer(node, children):
            texts = [self.process(node, article) for node in children]
            text = "\n".join(text for text in texts if text or not article)

            # Apply paragraph formatting to article paragraphs that only have element children
            text = self.articletext(node, text) if article and node.name == "p" else text
        else:
            text = self.text(node, article)

        # Add page breaks, if section parsing enabled. Otherwise add node text.
        return f"{text}\f" if page and self.sections else text

    def metadata(self, node):
        """
        Builds a metadata section. The metadata section consists of the title and
        description fields.

        Args:
            node: input document node

        Returns:
            metadata as a list
        """

        title = node.find("title")
        metadata = [f"**{title.text.strip()}**"] if title and title.text else []

        description = node.find("meta", attrs={"name": "description"})
        if description and description.get("content"):
            metadata.append(f"\n*{description['content'].strip()}*")

        # Add separator
        if metadata:
            metadata.append("\f" if self.sections else "\n\n")

        return metadata

    def default(self, soup):
        """
        Default text handler when valid HTML isn't detected.

        Args:
            soup: BeautifulSoup object

        Returns:
            text
        """

        lines = []
        for line in soup.get_text().split("\n"):
            # Detect markdown headings and add page breaks
            lines.append(f"\f{line}" if self.sections and re.search(r"^#+ ", line) else line)

        return "\n".join(lines)

    def text(self, node, article):
        """
        Text handler. This method flattens a node and it's children to text.

        Args:
            node: input node
            article: True if the main section node is an article

        Returns:
            node text
        """

        # Get node children if available, otherwise use node as item
        items = self.children(node)
        items = items if items else [node]

        # Apply emphasis and link formatting
        texts = []
        for x in items:
            target, text = x if x.name else node, x.text

            if text.strip():
                # Leading whitespace separates this text from the previous word, keep it outside of the formatting
                space = " " if text[0].isspace() and texts and not texts[-1][-1:].isspace() else ""
                # Trailing whitespace separates this text from the next word, keep it outside of the formatting
                trailing = " " if text[-1].isspace() else ""

                if target.name in ("b", "strong"):
                    text = f"{space}**{text.strip()}**{trailing}"
                elif target.name in ("i", "em"):
                    text = f"{space}*{text.strip()}*{trailing}"
                elif target.name == "code":
                    text = f"{space}`{text.strip()}`{trailing}"
                elif target.name == "a":
                    # Links without a target are added as plain text
                    href = target.get("href")
                    text = f"{space}[{text.strip()}]({href}){trailing}" if href else f"{space}{text.strip()}{trailing}"

            texts.append(text)

        # Join text elements
        text = "".join(texts)

        # Article text processing
        text = self.articletext(node, text) if article else text

        # Return text, strip leading/trailing whitespace if this is a string only node
        text = text if node.name and text else text.strip()

        return text

    def header(self, node, article):
        """
        Header handler. This method transforms a HTML heading into a Markdown formatted heading.

        Args:
            node: input node
            article: True if the main section node is an article

        Returns:
            heading as markdown
        """

        # Get heading level and text
        level = "#" * int(node.name[1])
        text = self.text(node, article)

        # Add section break or newline, if necessary
        level = f"\f{level}" if self.sections else f"\n{level}"

        # Return formatted header. Remove leading whitespace as it was added before level in step above.
        return f"{level} {text.lstrip()}" if text.strip() else ""

    def block(self, node, article):
        """
        Blockquote handler. This method transforms a HTML blockquote or q block into a Markdown formatted
        blockquote

        Args:
            node: input node
            article: True if the main section node is an article

        Returns:
            block as markdown
        """

        # Start each paragraph and list on its own line, even when the HTML has no whitespace between them
        text, newline = "", False
        for child in node.children:
            if child.name or child.text.strip():
                if (child.name in ("p", "div", "ul", "ol") or newline) and text and not text.endswith("\n"):
                    text += "\n"
                newline = child.name in ("p", "div", "ul", "ol")

            # Lists keep their markers, with one item per line
            text += self.items(child, article) if child.name in ("ul", "ol") else child.text

        text = "\n".join(f"> {x}" for x in text.strip().split("\n"))
        return f"{text}\n\n" if self.paragraphs else f"{text}\n"

    def items(self, node, article):
        """
        List handler. This method transforms a HTML ordered/unordered list into a Markdown formatted list.

        Args:
            node: input node
            article: True if the main section node is an article

        Returns:
            list as markdown
        """

        elements, count, step = [], 0, 1
        if node.name == "ol":
            step = -1 if node.has_attr("reversed") else 1
            start = len(node.find_all("li", recursive=False)) if step < 0 else 1
            try:
                start = int(node.get("start", start))
            except ValueError:
                pass

            count = start - step

        for element in node.find_all(("li", "ul", "ol"), recursive=False):
            # Nested list that is a direct child of this list
            if element.name != "li":
                self.nested(element, article, elements)
            else:
                # Unordered lists use dashes. Ordered lists use numbers.
                count += step
                if node.name == "ol" and element.has_attr("value"):
                    try:
                        count = int(element["value"])
                    except ValueError:
                        pass

                prefix = "-" if node.name == "ul" else f"{count}."

                # Detach nested lists, these are formatted separately
                nested = [child.extract() for child in element.find_all(("ul", "ol"), recursive=False)]

                # List item text
                text = self.process(element, article)

                # Add list element
                if text:
                    elements.append(f"{prefix} {text}")

                # Add nested lists
                for child in nested:
                    self.nested(child, article, elements)

        # Join elements together as string
        return "\n".join(elements)

    def nested(self, node, article, elements):
        """
        Nested list handler. Formats a nested list and adds it to elements indented with a tab,
        which is preserved by text cleaning.

        Args:
            node: nested list node
            article: True if the main section node is an article
            elements: list of formatted list elements
        """

        text = self.items(node, article)
        if text:
            elements.append(indent(text, "\t"))

    def code(self, node):
        """
        Code block handler. This method transforms a HTML pre or code block into a Markdown formatted
        code block.

        Args:
            node: input node

        Returns:
            code as markdown
        """

        text = f"```\n{node.text.strip()}\n```"
        return f"{text}\n\n" if self.paragraphs else f"{text}\n"

    def table(self, node, article):
        """
        Table handler. This method transforms a HTML table into a Markdown formatted table.

        Args:
            node: input node
            article: True if the main section node is an article

        Returns:
            table as markdown
        """

        # Process all rows of this table. Rows and cells of a table nested in a cell belong to that cell.
        rows = [row for row in node.find_all("tr") if row.find_parent("table") is node]

        # Expand colspan/rowspan into empty placeholder cells. Markdown tables have no spanning, so without
        # placeholders a spanned cell shifts every following cell into the wrong column.
        grid, spans = [], {}
        for index, row in enumerate(rows):
            cells, column, pending = [], 0, {}
            for cell in row.find_all(["th", "td"], recursive=False):
                # Skip columns still covered by a rowspan from an earlier row
                while column in spans:
                    cells.append("")
                    column += 1

                # Cap colspan at the HTML limit of 1000. A rowspan of 0 spans the remaining rows.
                colspan = min(self.span(cell, "colspan"), 1000)
                rowspan = self.span(cell, "rowspan")
                rowspan = len(rows) - index if rowspan == 0 else min(rowspan, len(rows) - index)

                cells.append(self.cell(cell, article))
                cells.extend([""] * (colspan - 1))
                for offset in range(colspan):
                    if rowspan > 1:
                        pending[column + offset] = rowspan - 1
                column += colspan

            # Fill columns covered by a rowspan after the last cell in this row
            if spans:
                cells.extend([""] * (max(spans) + 1 - len(cells)))

            grid.append(cells)

            # Age rowspans by one row, then add the rowspans starting in this row
            spans = {column: remaining - 1 for column, remaining in spans.items() if remaining > 1}
            spans.update(pending)

        # Pad ragged rows so every row has the same number of columns as the widest row
        width = max((len(cells) for cells in grid), default=0)
        elements = []
        for index, cells in enumerate(grid):
            elements.append(f"|{'|'.join(cells + [''] * (width - len(cells)))}|")

            # If there are multiple rows, add header format row
            if index == 0 and len(grid) > 1:
                elements.append(f"{'|---' * width}|")

        # Join elements together as string
        return "\n".join(elements)

    def span(self, node, name):
        """
        Reads a colspan/rowspan attribute. Missing or invalid values count as a single cell.

        Args:
            node: input cell node
            name: attribute name

        Returns:
            span value, at least 0 for rowspan and at least 1 for colspan
        """

        try:
            value = int(node.get(name, 1))
        except (TypeError, ValueError):
            return 1

        # Only a rowspan of exactly 0 is special, other values below 1 count as a single cell
        return value if value > 0 or (name == "rowspan" and value == 0) else 1

    def cell(self, node, article):
        """
        Table cell handler. This method formats a cell's text and reduces it to a single line, as a
        Markdown table row cannot span lines.

        Args:
            node: input node
            article: True if the main section node is an article

        Returns:
            cell text
        """

        # Escape pipes so they don't start a new column
        text = self.process(node, article).replace("|", r"\|")

        # Join the cell's lines with a space, same as the handling for line breaks in cells
        return re.sub(r"\s*\n\s*", " ", text).strip()

    def iscontainer(self, node, children):
        """
        Analyzes a node and it's children to determine if this is a container element. A container
        element is defined as being a div, body, article, main or not having any string elements as children.

        Args:
            node: input node
            children: input node's children

        Returns:
            True if this is a container element, False otherwise
        """

        return children and (node.name in ("div", "body", "article", "main") or not any(isinstance(x, NavigableString) for x in children))

    def children(self, node):
        """
        Gets the node children, if available.

        Args:
            node: input node

        Returns:
            node children or None if not available
        """

        if node.name and node.contents:
            # Iterate over children and remove whitespace-only string nodes
            return [node for node in node.contents if node.name or node.text.strip()]

        return None

    def articletext(self, node, text):
        """
        Transforms node text using article parsing rules. Article parsing is designed to extract text content from web articles.
        It ignores navigation headers and other superfluous elements.

        Args:
            node: input node
            text: current text

        Returns:
            article text
        """

        # List of valid text nodes. Definition list terms and descriptions hold content such as API signatures in Sphinx docs.
        valid = ("p", "th", "td", "li", "dt", "dd", "a", "b", "strong", "i", "em")

        # Check if this node is valid or it's part of a paragraph, list item, table cell or definition list item
        valid = node.name in valid or node.find_parent(("p", "li", "th", "td", "dt", "dd")) is not None

        # Check if text is valid article text
        text = text if (valid or self.isheader(node)) and not self.islink(node) else ""
        if text:
            # Replace non-breaking space plus newline with double newline
            text = text.replace("\xa0\n", "\n\n")

            # Format paragraph whitespace
            if node.name in ("p", "dt", "dd"):
                text = f"{text.strip()}\n\n" if self.paragraphs else f"{text.strip()}\n"

        return text

    def isinline(self, node):
        """
        Checks if node is an inline code node, a code element inside a paragraph, list item, table cell or heading.

        Args:
            node: input node

        Returns:
            True if node is an inline code node, False otherwise
        """

        return node.name == "code" and node.parent is not None and (node.parent.name in ("p", "li", "td", "th", "a") or self.isheader(node.parent))

    def isheader(self, node):
        """
        Checks if node is a header node.

        Args:
            node: input node

        Returns:
            True if node is a header node, False otherwise
        """

        return node.name in ("h1", "h2", "h3", "h4", "h5", "h6")

    def islink(self, node):
        """
        Checks if node is a link node. This method does not consider links without tables as link nodes.

        Args:
            node: input node

        Returns:
            True if node is a link node, False otherwise
        """

        # Check if this is a link node or link container
        link, parent = False, node
        while parent:
            if parent.name == "a":
                link = True
                break

            parent = parent.parent

        # Return if this node or any parents are a link. Ignore links in table cells.
        return link and node.parent.name not in ("th", "td")
