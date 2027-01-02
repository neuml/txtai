"""
Textractor module tests
"""

import os
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from txtai.pipeline import HTMLToMarkdown, Textractor

# pylint: disable=C0411
from utils import Utils


class TestTextractor(unittest.TestCase):
    """
    Textractor tests.
    """

    def testChonkie(self):
        """
        Test a chonkie chunker
        """

        # Test chonkie chunking
        textractor = Textractor(chunker="sentence", chunk_size=7, chunk_overlap=0)
        self.assertEqual(textractor("This is a test. And another test."), ["This is a test.", "And another test."])

        # Test bad chunker throws an exception
        with self.assertRaises(AttributeError):
            textractor = Textractor(chunker="badchunker")

    def testClean(self):
        """
        Test text cleaning method
        """

        # Default text cleaning
        textractor = Textractor()
        self.assertEqual(textractor(" a  b  c "), "a b c")

        # Require text to be minlength
        textractor = Textractor(minlength=10)
        self.assertEqual(textractor(" a  b  c "), None)

        # Disable text cleaning
        textractor = Textractor(cleantext=False, minlength=5)
        self.assertEqual(textractor(" a  b  c "), " a  b  c ")

    def testConversionError(self):
        """
        Test failed conversion removes the downloaded temporary file
        """

        textractor = Textractor(backend=None)
        error = RuntimeError("conversion failed")

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("tempfile.tempdir", directory),
                patch.object(textractor.safeopen, "retrieve", return_value=b"document"),
                patch.object(textractor, "html", side_effect=error),
            ):
                with self.assertRaises(RuntimeError) as raised:
                    textractor("https://example.com/document.pdf")

            self.assertIs(raised.exception, error)
            self.assertEqual(os.listdir(directory), [])

    def testDefault(self):
        """
        Test default text extraction
        """

        # Text input
        textractor = Textractor(backend=None)
        text = textractor(Utils.PATH + "/tabular.csv")
        self.assertEqual(len(text), 125)

        # Markdown input
        textractor = Textractor(sections=True)
        sections = textractor("# Heading 1\nText1\n\n# Heading 2\nText2\n")

        # Check number of sections is as expected
        self.assertEqual(len(sections), 2)

    def testDocling(self):
        """
        Test docling backend
        """

        textractor = Textractor(backend="docling")

        # Extract text and check for Markdown formatting
        text = textractor(Utils.PATH + "/article.pdf")
        self.assertTrue("## Introducing txtai" in text)

    def testDownloadError(self):
        """
        Test failed remote retrieval leaves no temporary file
        """

        textractor = Textractor()
        error = URLError("download failed")

        with tempfile.TemporaryDirectory() as directory:
            with patch("tempfile.tempdir", directory), patch.object(textractor.safeopen, "retrieve", side_effect=error):
                with self.assertRaises(URLError) as raised:
                    textractor("https://example.com/missing.pdf")

            self.assertIs(raised.exception, error)
            self.assertEqual(os.listdir(directory), [])

    def testFileURI(self):
        """
        Test encoded file URIs and plain paths with literal percent sequences
        """

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes %20 #1.html"
            path.write_text("<html><body><p>research note</p></body></html>", encoding="utf-8")
            textractor = Textractor(backend=None)

            self.assertEqual(textractor(str(path)), "research note")
            self.assertEqual(textractor(path.as_uri()), "research note")

    def testHTML(self):
        """
        Test HTML to Markdown
        """

        # Headings
        self.assertMarkdown("<h1>This is a test</h1>", "# This is a test")
        self.assertMarkdown("<h6>This is a test</h6>", "###### This is a test")

        # Blockquotes
        self.assertMarkdown("<blockquote>This is a test</blockquote>", "> This is a test")
        self.assertMarkdown("<blockquote><p>Test1</p><p>Test2</p></blockquote>", "> Test1\n> Test2")
        self.assertMarkdown("<blockquote>Test1<p>Test2</p>Test3</blockquote>", "> Test1\n> Test2\n> Test3")
        self.assertMarkdown("<blockquote><ul><li>Test1</li><li>Test2</li></ul></blockquote>", "> - Test1\n> - Test2")
        self.assertMarkdown("<blockquote><p>Test1</p><ol><li>Test2</li><li>Test3</li></ol></blockquote>", "> Test1\n> 1. Test2\n> 2. Test3")

        # Lists
        self.assertMarkdown("<ul><li>Test1</li><li>Test2</li></ul>", "- Test1\n- Test2")
        self.assertMarkdown("<ol><li>Test1</li><li>Test2</li></ol>", "1. Test1\n2. Test2")

        # Nested lists
        self.assertMarkdown("<ul><li>Test1<ul><li>Test2</li></ul></li><li>Test3</li></ul>", "- Test1\n\t- Test2\n- Test3")
        self.assertMarkdown(
            "<ol><li>Test1<ol><li>Test2</li><li>Test3</li></ol></li><li>Test4</li></ol>", "1. Test1\n\t1. Test2\n\t2. Test3\n2. Test4"
        )
        self.assertMarkdown(
            "<ul><li>Test1<ol><li>Test2<ul><li>Test3</li><li>Test4</li></ul></li><li>Test5</li></ol></li><li>Test6</li></ul>",
            "- Test1\n\t1. Test2\n\t\t- Test3\n\t\t- Test4\n\t2. Test5\n- Test6",
        )

        # Nested list that is a direct child of the parent list
        self.assertMarkdown("<ol><li>Test1</li><ol><li>Test2</li></ol><li>Test3</li></ol>", "1. Test1\n\t1. Test2\n2. Test3")

        # Code
        self.assertMarkdown("<code>This is a test</code>", "```\nThis is a test\n```")
        self.assertMarkdown("<pre>This is a test</pre>", "```\nThis is a test\n```")

        # Inline code keeps its backticks, also when it is all a list item, table cell or heading holds
        self.assertMarkdown("<p>Run <code>a*b*c</code> now</p>", "Run `a*b*c` now")
        self.assertMarkdown("<ul><li><code>pip install txtai</code></li></ul>", "- `pip install txtai`")
        self.assertMarkdown(
            "<table><tr><th>Option</th><th>Default</th></tr><tr><td><code>path</code></td><td>None</td></tr></table>",
            "|Option|Default|\n|---|---|\n|`path`|None|",
        )
        self.assertMarkdown("<h2>The <code>config</code> file</h2>", "## The `config` file")

        # Tables
        self.assertMarkdown(
            "<table><tr><th>Header1</th><th>Header2</th></tr><tr><td>Test1</td><td>Test2</td></tr></table>",
            "|Header1|Header2|\n|---|---|\n|Test1|Test2|",
        )

        # Pipes in table cells are escaped so they stay in the cell
        self.assertMarkdown(
            "<table><tr><th>Header1</th><th>Header2</th></tr><tr><td>Test1 | Test2</td><td><code>a|b</code></td></tr></table>",
            "|Header1|Header2|\n|---|---|\n|Test1 \\| Test2|`a\\|b`|",
        )

        # Cells with more than one block are joined with a space so the row stays on one line
        self.assertMarkdown(
            "<table><tr><th>Header1</th><th>Header2</th></tr><tr><td>Test1</td><td><p>Test2</p><p>Test3</p></td></tr></table>",
            "|Header1|Header2|\n|---|---|\n|Test1|Test2 Test3|",
        )
        self.assertMarkdown(
            "<table><tr><th>Header1</th><th>Header2</th></tr><tr><td>Test1</td><td><ul><li>Test2</li><li>Test3</li></ul></td></tr></table>",
            "|Header1|Header2|\n|---|---|\n|Test1|- Test2 - Test3|",
        )
        self.assertMarkdown(
            "<table><tr><th>Header1</th><th>Header2</th></tr><tr><td>Test1</td><td><dl><dt>Test2</dt><dd>Test3</dd></dl></td></tr></table>",
            "|Header1|Header2|\n|---|---|\n|Test1|Test2 Test3|",
        )

        # Ignore list
        self.assertMarkdown("<aside>This is a test</aside>", "")

        # Text formatting
        self.assertMarkdown("<p>This is a test</p>", "This is a test")
        self.assertMarkdown("<p>This is a <b>test</b</p>", "This is a **test**")
        self.assertMarkdown("<p>This is a <strong>test</strong></p>", "This is a **test**")
        self.assertMarkdown("<p>This is a <i>test</i></p>", "This is a *test*")
        self.assertMarkdown("<p>This is a <em>test</em></p>", "This is a *test*")
        self.assertMarkdown("<p>This is a <a href='link'>test</a>", "This is a [test](link)")

        # Leading whitespace inside a formatting tag
        self.assertMarkdown("<p>This is<b> a test</b></p>", "This is **a test**")
        self.assertMarkdown("<p>This is<em> a test</em></p>", "This is *a test*")
        self.assertMarkdown("<p>This is<a href='link'> a test</a></p>", "This is [a test](link)")
        self.assertMarkdown("<p>This is a te<b>st</b></p>", "This is a te**st**")
        self.assertMarkdown("<p>This is\n<b> a test</b></p>", "This is\n**a test**")

        # Links without a target are plain text
        self.assertMarkdown("<p>This is a <a name='anchor'>test</a></p>", "This is a test")
        self.assertMarkdown("<p>This is<a name='anchor'> a test</a></p>", "This is a test")
        self.assertMarkdown("<h2><a id='anchor'>This is a test</a></h2>", "## This is a test")

        # Collapse to outer tag
        self.assertMarkdown("<p>This is a <strong><em>test</em></strong></p>", "This is a **test**")
        self.assertMarkdown("<p>This is a <em><strong>test</strong></em></p>", "This is a *test*")

        # Line breaks
        self.assertMarkdown("<p>Test1<br>Test2</p>", "Test1\nTest2")
        self.assertMarkdown("<p>This is a <b>test<br/>case</b></p>", "This is a **test\ncase**")
        self.assertMarkdown("<pre>Test1<br>Test2</pre>", "```\nTest1\nTest2\n```")

        # Line breaks in headings and table cells are replaced with a space
        self.assertMarkdown("<h1>This is<br>a test</h1>", "# This is a test")
        self.assertMarkdown(
            "<table><tr><th>Header1</th><th>Header2</th></tr><tr><td>Test1<br>Test2</td><td>Test3</td></tr></table>",
            "|Header1|Header2|\n|---|---|\n|Test1 Test2|Test3|",
        )

    def testHTMLArticleDefinitionList(self):
        """
        Test article definition lists, such as the API signatures in Sphinx documentation
        """

        textractor = Textractor()

        # Definition terms are kept along with their descriptions
        html = (
            "<html><body><article><p>Functions</p><dl><dt><span>json.</span><span>dump</span>(<em>obj</em>)</dt>"
            "<dd><p>Serialize obj</p></dd></dl><dl><dt>Term</dt><dd>Definition</dd></dl></article></body></html>"
        )
        self.assertEqual(textractor(html), "Functions\n\njson.dump(*obj*)\n\nSerialize obj\n\nTerm\n\nDefinition")

        self.assertMarkdown("<dl><dt><code>get(id)</code></dt><dd><code>Document</code></dd></dl>", "`get(id)`\n`Document`")

    def testHTMLArticleListSpan(self):
        """
        Test article list items with text wrapped in inline elements
        """

        textractor = Textractor()

        for section in ["article", "main"]:
            with self.subTest(section=section):
                html = f"<html><body><{section}><p>Test</p><ul><li><span>Test1</span></li><li><span>Test2</span></li></ul></{section}></body></html>"
                self.assertEqual(textractor(html), "Test\n\n- Test1\n- Test2")

        # Nested lists
        html = "<html><body><article><p>Test</p><ol><li><span>Test1</span><ul><li><span>Test2</span></li></ul></li></ol></article></body></html>"
        self.assertEqual(textractor(html), "Test\n\n1. Test1\n\t- Test2")

        # Link only list items are still skipped
        html = (
            "<html><body><article><p>Test</p><ul><li><span>Test1</span></li>"
            "<li><span><a href='link'>Home</a></span></li></ul></article></body></html>"
        )
        self.assertEqual(textractor(html), "Test\n\n- Test1")

    def testHTMLArticleLooseText(self):
        """
        Test article sections that mix text placed directly in the section with paragraphs
        """

        textractor = Textractor()

        for section in ["article", "main"]:
            with self.subTest(section=section):
                html = f"<html><body><{section}><h1>Title</h1>Updated today<p>Test</p><ul><li>Test1</li></ul></{section}></body></html>"
                self.assertEqual(textractor(html), "# Title\nTest\n\n- Test1")

    def testHTMLArticleNested(self):
        """
        Test article sections nested in another section are only extracted once
        """

        textractor = Textractor()

        for section in ["article", "main"]:
            for name, html in [
                ("section", f"Text<{section}><p>Nested</p></{section}>"),
                ("list", f"Text<ul><li>Item<ul><li><{section}><p>Nested</p></{section}></li></ul></li></ul>"),
            ]:
                with self.subTest(section=section, name=name):
                    text = textractor(f"<html><body><{section}><p>Test</p>{html}</{section}></body></html>")
                    self.assertEqual((text.count("Test"), text.count("Nested")), (1, 1))

    def testHTMLArticleSpan(self):
        """
        Test article paragraphs with text wrapped in inline elements
        """

        textractor = Textractor()

        for section in ["article", "main"]:
            with self.subTest(section=section):
                html = f"<html><body><{section}><p><span>This is a test</span></p></{section}></body></html>"
                self.assertEqual(textractor(html), "This is a test")

        # Mixed paragraphs, nested spans and formatting inside a span
        html = "<html><body><article><p>Test1</p><p><span><span>Test2</span></span></p><p><span>Test <b>3</b></span></p></article></body></html>"
        self.assertEqual(textractor(html), "Test1\n\nTest2\n\nTest **3**")

        # Link only paragraphs and asides are still skipped
        html = (
            "<html><body><article><p><span>This is a test</span></p><p><span><a href='link'>Home</a></span></p>"
            "<aside><p>Skip</p></aside></article></body></html>"
        )
        self.assertEqual(textractor(html), "This is a test")

        # Each paragraph is kept separate
        textractor = Textractor(paragraphs=True)
        html = "<html><body><article><p><span>Test1</span></p><p><span>Test2</span></p></article></body></html>"
        self.assertEqual(textractor(html), ["Test1", "Test2"])

    def testHTMLInlineSpacing(self):
        """
        Test whitespace between inline elements separates words
        """

        textractor = Textractor()

        for html, expected in [
            ("<p>Hello <b>big</b> <i>world</i></p>", "Hello **big** *world*"),
            ("<p>See <a href='u'>one</a> <a href='v'>two</a></p>", "See [one](u) [two](v)"),
            ("<p>Test <b>1</b><br><b>2</b></p>", "Test **1**\n**2**"),
            ("<p>Test <b>1</b><i>2</i></p>", "Test **1***2*"),
            ("<h2><span>1.</span>\n  <span>Overview</span></h2>", "## 1. Overview"),
        ]:
            with self.subTest(html=html):
                self.assertEqual(textractor(f"<html><body>{html}</body></html>"), expected)
                self.assertEqual(textractor(f"<html><body><article><p>Test</p>{html}</article></body></html>").split("\n\n")[-1].strip(), expected)

    def testHTMLKoreanEncoding(self):
        """
        Test HTML files whose declared encoding fails to decode are detected with charset-normalizer
        """

        text = "똠방각하 뷁 공지사항입니다"
        textractor = Textractor(backend=None)

        with tempfile.TemporaryDirectory() as directory:
            for label in ["euc-kr", "EUC-KR", "ks_c_5601-1987", "korean"]:
                path = Path(directory) / "korean.html"
                path.write_bytes(f"<html><head><meta charset='{label}'></head><body><p>{text}</p></body></html>".encode("cp949"))
                self.assertEqual(textractor(str(path)), text)

            # A UTF-8 file with a wrong EUC-KR label is still read as UTF-8
            path = Path(directory) / "utf8.html"
            path.write_bytes(f"<html><head><meta charset='euc-kr'></head><body><p>{text}</p></body></html>".encode("utf-8"))
            self.assertEqual(textractor(str(path)), text)

    def testHTMLListStart(self):
        """
        Test ordered lists retain their starting number
        """

        for start, expected in [("5", "5. Test1\n6. Test2"), ("0", "0. Test1\n1. Test2"), ("1", "1. Test1\n2. Test2")]:
            with self.subTest(start=start):
                self.assertMarkdown(f"<ol start='{start}'><li>Test1</li><li>Test2</li></ol>", expected)

        self.assertMarkdown(
            "<ol start='5'><li>Test1<ol start='3'><li>Test2</li></ol></li><li>Test3</li></ol>",
            "5. Test1\n\t3. Test2\n6. Test3",
        )

        for start in ["", "invalid", "1.5"]:
            with self.subTest(start=start):
                self.assertMarkdown(f"<ol start='{start}'><li>Test1</li><li>Test2</li></ol>", "1. Test1\n2. Test2")

        self.assertMarkdown("<ul start='invalid'><li>Test1</li><li>Test2</li></ul>", "- Test1\n- Test2")

        self.assertMarkdown("<ol reversed><li>Test1</li><li>Test2</li><li>Test3</li></ol>", "3. Test1\n2. Test2\n1. Test3")
        self.assertMarkdown("<ol reversed start='10'><li>Test1</li><li>Test2</li></ol>", "10. Test1\n9. Test2")

    def testHTMLListValue(self):
        """Test explicit list item numbers reset subsequent numbering."""
        for value, number in [("7", 7), ("0", 0), ("invalid", 3)]:
            with self.subTest(value=value):
                self.assertMarkdown(
                    f"<ol start='2'><li>A</li><li value='{value}'>B</li><li>C</li></ol>",
                    f"2. A\n{number}. B\n{number + 1}. C",
                )

        self.assertMarkdown(
            "<ol reversed><li>A</li><li value='7'>B</li><li>C</li></ol>",
            "3. A\n7. B\n6. C",
        )

    def testHTMLMetadataNoContent(self):
        """
        Test HTML with a meta description tag that has no content attribute
        """

        # A <meta name="description"> without a content attribute must not crash
        textractor = Textractor()
        html = "<html><head><meta name='description'></head><body><p>This is a test</p></body></html>"
        self.assertEqual(textractor(html), "This is a test")

    def testHTMLNestedArticles(self):
        """
        Test nested articles are processed once while independent articles are kept
        """

        textractor = Textractor(backend=None, paragraphs=True)
        for html, expected in [
            ("<article><p>Post</p><article><p>Comment</p></article></article>", ["Post", "Comment"]),
            ("<article><p>Comment</p></article><article><p>Comment</p></article>", ["Comment", "Comment"]),
        ]:
            with self.subTest(html=html):
                self.assertEqual(textractor(f"<html><body>{html}</body></html>"), expected)

    def testHTMLNestedLinks(self):
        """
        Test links nested in inline elements keep their target
        """

        self.assertMarkdown("<p>See <b>all<a href='link'> docs</a></b> now.</p>", "See **all [docs](link)** now.")

        # Links in code are plain text
        self.assertMarkdown("<p>See <span><code><a href='link'>docs</a></code></span> now.</p>", "See docs now.")

    def testHTMLNestedTable(self):
        """
        Test a table nested in a cell stays in that cell and its rows are not repeated in the outer table
        """

        self.assertMarkdown(
            "<table><tr><th>A</th><th>B</th></tr>"
            "<tr><td>x</td><td><table><tr><td>in1</td><td>in2</td></tr></table></td></tr>"
            "<tr><td>y</td><td>z</td></tr></table>",
            "|A|B|\n|---|---|\n|x|\\|in1\\|in2\\||\n|y|z|",
        )

        # Rows in thead, tbody and tfoot are read
        self.assertMarkdown(
            "<table><thead><tr><th>A</th></tr></thead><tbody><tr><td>1</td></tr></tbody><tfoot><tr><td>2</td></tr></tfoot></table>",
            "|A|\n|---|\n|1|\n|2|",
        )

    def testHTMLSuperscript(self):
        """
        Test superscript and subscript tags are kept, 10<sup>5</sup> must not be read as 105
        """

        md = HTMLToMarkdown()

        self.assertEqual(md("<body><p>10<sup>5</sup> H<sub>2</sub>O<sup></sup></p></body>"), "10<sup>5</sup> H<sub>2</sub>O")

        # Formatted text, links, headings, table cells and nested tags
        self.assertEqual(md("<body><p>a <b>10<sup>5</sup></b></p></body>"), "a **10<sup>5</sup>**")
        self.assertEqual(md("<article><p>Text<sup><a href='#1'>[1]</a></sup></p></article>"), "Text<sup>[1]</sup>\n")
        self.assertEqual(md("<body><h2>mc<sup>2</sup></h2></body>"), "\n## mc<sup>2</sup>")
        self.assertEqual(md("<body><table><tr><td>m<sup>2</sup></td></tr></table></body>"), "|m<sup>2</sup>|")
        self.assertEqual(md("<body><p>x<sup>i<sub>j</sub></sup></p></body>"), "x<sup>ij</sup>")
        self.assertEqual(md("<body><p><i>10<sup>5</sup></i></p></body>"), "*10<sup>5</sup>*")
        self.assertEqual(md("<body><blockquote><p>10<sup>5</sup></p></blockquote></body>"), "> 10<sup>5</sup>\n")

        # Code is kept as is
        self.assertEqual(md("<body><pre>a<sup>2</sup></pre></body>"), "```\na2\n```\n")

    def testLines(self):
        """
        Test extraction to lines
        """

        textractor = Textractor(lines=True)

        # Extract text as lines
        lines = textractor(Utils.PATH + "/article.pdf")

        # Check number of lines is as expected
        self.assertEqual(len(lines), 35)

    def testLiteParse(self):
        """
        Test liteparse backend
        """

        textractor = Textractor(backend="liteparse")

        # Extract text and check for Markdown formatting
        text = textractor(Utils.PATH + "/article.pdf")
        self.assertTrue("# Introducing txtai" in text)

    def testMarkdownList(self):
        """
        Test HTML to Markdown with a list
        """

        self.assertEqual(HTMLToMarkdown()(["<p>a</p>", "<p>b</p>"]), ["a", "b"])

    def testOpenDocKit(self):
        """
        Test opendockit backend
        """

        textractor = Textractor(backend="opendockit")

        # Extract text and check for Markdown formatting
        text = textractor(Utils.PATH + "/article.pdf")
        self.assertTrue("# Introducing txtai" in text)

        with tempfile.TemporaryDirectory() as directory:
            # Test text that looks like markup stays text
            path = Path(directory) / "markup.txt"
            path.write_text("<b>not bold</b> & <tag>", encoding="utf-8")
            self.assertEqual(textractor(str(path)), "<b>not bold</b> & <tag>")

            # Test line breaks in table cells are replaced with spaces
            path = Path(directory) / "table.csv"
            path.write_text('id,text\n0,"first line\nsecond line"\n', encoding="utf-8")
            self.assertTrue("| first line second line |" in textractor(str(path)))

            # Test a document without text returns empty text
            path = Path(directory) / "empty.csv"
            path.write_text(",,\n,,\n", encoding="utf-8")
            self.assertEqual(textractor(str(path)), "")

        # Test PDFs are split into pages and other documents into Markdown sections
        textractor = Textractor(backend="opendockit", sections=True)
        self.assertEqual(len(textractor(Utils.PATH + "/document.pdf")), 2)
        self.assertEqual(len(textractor(Utils.PATH + "/document.docx")), 4)

        # Test the last paragraph of a page is not joined with the first paragraph of the next page
        textractor = Textractor(backend="opendockit", paragraphs=True)
        self.assertTrue("## Model guide" in textractor(Utils.PATH + "/document.pdf"))

    def testParagraphs(self):
        """
        Test extraction to paragraphs
        """

        textractor = Textractor(paragraphs=True)

        # Extract text as paragraphs
        paragraphs = textractor(Utils.PATH + "/article.pdf")

        # Check number of paragraphs is as expected
        self.assertEqual(len(paragraphs), 11)

    def testSections(self):
        """
        Test extraction to sections
        """

        textractor = Textractor(sections=True)

        # Extract as sections
        sections = textractor(Utils.PATH + "/document.pdf")

        # Check number of sections is as expected
        self.assertEqual(len(sections), 3)

    def testSentences(self):
        """
        Test extraction to sentences
        """

        textractor = Textractor(sentences=True)

        # Extract text as sentences
        sentences = textractor(Utils.PATH + "/article.pdf")

        # Check number of sentences is as expected
        self.assertEqual(len(sentences), 17)

    def testSingle(self):
        """
        Test a single extraction with no tokenization of the results
        """

        textractor = Textractor()

        # Extract text as a single block
        text = textractor(Utils.PATH + "/article.pdf")

        # Check length of text is as expected
        self.assertEqual(len(text), 2468)

    def testTable(self):
        """
        Test table extraction
        """

        textractor = Textractor()

        # Extract text as a single block
        for name in ["document.docx", "spreadsheet.xlsx"]:
            text = textractor(f"{Utils.PATH}/{name}")

            # Check for table header
            self.assertTrue("|---|" in text)

    def testTikaFlag(self):
        """
        Test legacy tika flag
        """

        textractor = Textractor(tika=True)
        self.assertIsNotNone(textractor.html)

        textractor = Textractor(tika=False)
        self.assertIsNone(textractor.html)

    def testTuples(self):
        """
        Test output tuples
        """

        # Default text cleaning
        textractor = Textractor(tuples=True)

        path, text = textractor(Utils.PATH + "/article.pdf")
        self.assertEqual(path, Utils.PATH + "/article.pdf")
        self.assertEqual(len(text), 2468)

    def testURL(self):
        """
        Test parsing a remote URL
        """

        # Test parsing URLs for each backend
        for backend in ["docling", "liteparse", "opendockit", "tika"]:
            textractor = Textractor(backend=backend)
            text = textractor("https://github.com/neuml/txtai")
            self.assertTrue("txtai is an all-in-one AI framework" in text)

    def assertMarkdown(self, html, expected):
        """
        Helper method to assert generated markdown is as expected.

        Args:
            html: input html snippet
            expected: expected markdown text
        """

        textractor = Textractor()
        self.assertEqual(textractor(f"<html><body>{html}</body></html>"), expected)
