# Changelog

All notable changes to this project are documented here.

## [v9.16.0](https://github.com/neuml/txtai/releases/tag/v9.16.0) - 2026-12-22

**This release introduces a new multi-vector embeddings component for exact MaxSim search, a Pydantic AI agent backend, a generic MCP tool with FastMCP integration, an Anthropic Messages API-compatible endpoint, Model2Vec sparse model support, OpenDocKit text extraction, and dissimilar search operators for embeddings searches.**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------

- Add an optional stored multi-vector component ([#1517](https://github.com/neuml/txtai/issues/1517)) ([#1712](https://github.com/neuml/txtai/pull/1712)) [@morgan-coded](https://github.com/morgan-coded)
- Add new Agent backend ([#1641](https://github.com/neuml/txtai/issues/1641))
- Add pydantic ai agent backend ([#1651](https://github.com/neuml/txtai/pull/1651)) ([#1669](https://github.com/neuml/txtai/issues/1669)) [@visy-ani](https://github.com/visy-ani)
- Add generic MCP tool ([#1685](https://github.com/neuml/txtai/issues/1685)) ([#1759](https://github.com/neuml/txtai/pull/1759)) [@phanindra798](https://github.com/phanindra798)
- Migrate MCP service from fastapi-mcp to FastMCP ([#1694](https://github.com/neuml/txtai/issues/1694)) ([#1763](https://github.com/neuml/txtai/pull/1763)) [@adhikbuilds](https://github.com/adhikbuilds)
- Add Anthropic Messages API-compatible endpoint to API ([#1784](https://github.com/neuml/txtai/issues/1784)) ([#1785](https://github.com/neuml/txtai/pull/1785)) [@0xArx](https://github.com/0xArx)
- Add support for Model2Vec SparseStaticModel ([#1809](https://github.com/neuml/txtai/issues/1809)) ([#1825](https://github.com/neuml/txtai/pull/1825)) [@phanindra798](https://github.com/phanindra798)
- Add text extraction with OpenDocKit ([#1840](https://github.com/neuml/txtai/issues/1840)) ([#1848](https://github.com/neuml/txtai/pull/1848)) [@hyeonsang010716](https://github.com/hyeonsang010716)
- Add - query operator for dissimilar search with dense indexes ([#1886](https://github.com/neuml/txtai/pull/1886)) [@AWaleed-Ahmed](https://github.com/AWaleed-Ahmed)
- Release v9.16 ([#2005](https://github.com/neuml/txtai/issues/2005))

Improvements
--------------------------

- Make smolagents optional, closes #1670 ([#1670](https://github.com/neuml/txtai/issues/1670)) ([#1684](https://github.com/neuml/txtai/pull/1684)) [@Detoy](https://github.com/Detoy)
- Bound memory use when normalizing batches of sparse search results ([#1676](https://github.com/neuml/txtai/issues/1676)) ([#1677](https://github.com/neuml/txtai/pull/1677)) [@ErenAta16](https://github.com/ErenAta16)
- Assemble sparse vector batches in a single CSR stack ([#1682](https://github.com/neuml/txtai/issues/1682)) ([#1683](https://github.com/neuml/txtai/pull/1683)) [@ErenAta16](https://github.com/ErenAta16)
- Add new pre-commit hook for sorting test methods ([#1698](https://github.com/neuml/txtai/issues/1698))
- Skip thread pool setup for single-worker IVFSparse searches ([#1699](https://github.com/neuml/txtai/pull/1699)) [@ErenAta16](https://github.com/ErenAta16)
- Enable Embeddings search for component-only indexes ([#1718](https://github.com/neuml/txtai/issues/1718)) ([#1730](https://github.com/neuml/txtai/pull/1730)) [@morgan-coded](https://github.com/morgan-coded)
- Allow at most one CI build to run per PR / main branch ([#1737](https://github.com/neuml/txtai/issues/1737))
- Skip default dense models for multivector indexes ([#1741](https://github.com/neuml/txtai/pull/1741)) [@morgan-coded](https://github.com/morgan-coded)
- Add NVIDIA NIM to LLM API examples ([#1745](https://github.com/neuml/txtai/issues/1745)) ([#1756](https://github.com/neuml/txtai/pull/1756)) [@richa-nvidia](https://github.com/richa-nvidia)
- Document UUID auto-IDs for clustered indexes ([#1760](https://github.com/neuml/txtai/pull/1760)) [@xieliii](https://github.com/xieliii)
- Document SQLite content ID coercion ([#1761](https://github.com/neuml/txtai/pull/1761)) [@JackyHsu-X](https://github.com/JackyHsu-X)
- Add default SQLite REGEXP support ([#1769](https://github.com/neuml/txtai/issues/1769)) ([#1770](https://github.com/neuml/txtai/pull/1770)) [@Chen-dreamyu](https://github.com/Chen-dreamyu)
- Split API dependencies into component extras ([#1772](https://github.com/neuml/txtai/issues/1772)) ([#1782](https://github.com/neuml/txtai/pull/1782)) [@its-amann](https://github.com/its-amann)
- Name, select and annotate MCP tools ([#1776](https://github.com/neuml/txtai/issues/1776)) ([#1777](https://github.com/neuml/txtai/pull/1777)) [@adhikbuilds](https://github.com/adhikbuilds)
- Send headers to MCP servers from MCPTool ([#1778](https://github.com/neuml/txtai/pull/1778)) [@adhikbuilds](https://github.com/adhikbuilds)
- Serve MCP over stdio ([#1779](https://github.com/neuml/txtai/issues/1779)) ([#1791](https://github.com/neuml/txtai/pull/1791)) [@adhikbuilds](https://github.com/adhikbuilds)
- Return structured results from MCP tools ([#1795](https://github.com/neuml/txtai/issues/1795)) ([#1805](https://github.com/neuml/txtai/pull/1805)) [@adhikbuilds](https://github.com/adhikbuilds)
- Add charset-normalizer to pipeline-data so HTML with a failing declared encoding is detected ([#1797](https://github.com/neuml/txtai/pull/1797)) [@RionHwang0](https://github.com/RionHwang0)
- Add Flat and IVF index types to the zvec backends ([#1808](https://github.com/neuml/txtai/issues/1808)) ([#1810](https://github.com/neuml/txtai/pull/1810)) [@masatakashiwagi](https://github.com/masatakashiwagi)
- Describe the application in a txtai://application MCP resource ([#1811](https://github.com/neuml/txtai/pull/1811)) [@adhikbuilds](https://github.com/adhikbuilds)
- Add SafeOpen to the tabular pipeline ([#1817](https://github.com/neuml/txtai/pull/1817)) [@Emiyelbarto](https://github.com/Emiyelbarto)
- Add a torch backend for multivector storage ([#1821](https://github.com/neuml/txtai/issues/1821)) ([#1847](https://github.com/neuml/txtai/pull/1847)) [@morgan-coded](https://github.com/morgan-coded)
- Parse the == equality operator in SQL queries ([#1858](https://github.com/neuml/txtai/pull/1858)) [@sarankumar1325](https://github.com/sarankumar1325)
- Document the PGText url, table and language settings ([#1887](https://github.com/neuml/txtai/pull/1887)) [@wfatih](https://github.com/wfatih)
- Share models across multivector tests ([#1927](https://github.com/neuml/txtai/issues/1927)) ([#1941](https://github.com/neuml/txtai/pull/1941)) [@morgan-coded](https://github.com/morgan-coded)
- Split the agent tests into a testagent package ([#1950](https://github.com/neuml/txtai/issues/1950)) ([#1953](https://github.com/neuml/txtai/pull/1953)) [@leninworld](https://github.com/leninworld)
- Add llama-cpp-python documentation link ([#1982](https://github.com/neuml/txtai/issues/1982)) ([#1985](https://github.com/neuml/txtai/pull/1985)) [@bradl3e](https://github.com/bradl3e)
- Avoid copying live vectors when counting NumPy and Torch ANN rows ([#1991](https://github.com/neuml/txtai/pull/1991)) [@zzhseu1108](https://github.com/zzhseu1108)
- Fix the Uvicorn deployment guide link ([#1994](https://github.com/neuml/txtai/pull/1994)) [@ZadhidPowell](https://github.com/ZadhidPowell)
- Document how manual relationships work with upserts ([#1995](https://github.com/neuml/txtai/issues/1995)) ([#1999](https://github.com/neuml/txtai/pull/1999)) [@AWaleed-Ahmed](https://github.com/AWaleed-Ahmed)
- Add Rapid-MLX to OpenAI client LLM examples ([#2002](https://github.com/neuml/txtai/issues/2002)) ([#2004](https://github.com/neuml/txtai/pull/2004)) [@raullenchai](https://github.com/raullenchai)
- Use a set for delete checks in IVFSparse and GGML ([#2011](https://github.com/neuml/txtai/issues/2011)) ([#2012](https://github.com/neuml/txtai/pull/2012)) [@DEVJHAWAR11](https://github.com/DEVJHAWAR11)
- Filter each topic once in Graph.delete ([#2013](https://github.com/neuml/txtai/issues/2013)) ([#2015](https://github.com/neuml/txtai/pull/2015)) [@DEVJHAWAR11](https://github.com/DEVJHAWAR11)
- Resolve graph search result ids with a single scan ([#2014](https://github.com/neuml/txtai/issues/2014)) ([#2016](https://github.com/neuml/txtai/pull/2016)) [@DEVJHAWAR11](https://github.com/DEVJHAWAR11)

Bug Fixes
--------------------------

- Normalize precomputed vectors in batchtransform, closes #1572 ([#1572](https://github.com/neuml/txtai/issues/1572)) ([#1573](https://github.com/neuml/txtai/pull/1573)) [@Babyy-dev](https://github.com/Babyy-dev)
- Keep a table row on one line when a cell holds more than one block ([#1574](https://github.com/neuml/txtai/issues/1574)) ([#1575](https://github.com/neuml/txtai/pull/1575)) [@Krushil-Dhankecha](https://github.com/Krushil-Dhankecha)
- Require `huggingface-hub>2` ([#1594](https://github.com/neuml/txtai/issues/1594))
- Handle mixed SQL types in cluster result aggregation ([#1642](https://github.com/neuml/txtai/issues/1642)) ([#1643](https://github.com/neuml/txtai/pull/1643)) [@HuaTNA](https://github.com/HuaTNA)
- Score quantized vectors by hamming distance in similarity, closes #1649 ([#1649](https://github.com/neuml/txtai/issues/1649)) ([#1650](https://github.com/neuml/txtai/pull/1650)) [@prassu017](https://github.com/prassu017)
- Strip thinking text when the chat template opens the think tag in the prompt ([#1652](https://github.com/neuml/txtai/issues/1652)) ([#1653](https://github.com/neuml/txtai/pull/1653)) [@MaiAditya](https://github.com/MaiAditya)
- Pass call keyword arguments to the model in the Summary pipeline ([#1654](https://github.com/neuml/txtai/pull/1654)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Preserve graph communities with colliding topic labels ([#1657](https://github.com/neuml/txtai/pull/1657)) [@Nikhila-Dhevi-R](https://github.com/Nikhila-Dhevi-R)
- Fix inconsistent label filtering in the Labels pipeline ([#1658](https://github.com/neuml/txtai/issues/1658)) ([#1659](https://github.com/neuml/txtai/pull/1659)) [@Chanuth412-pixel](https://github.com/Chanuth412-pixel)
- Upload files in subdirectories when saving an index to cloud storage ([#1662](https://github.com/neuml/txtai/pull/1662)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Preserve combining marks inside words during ngram tokenization ([#1665](https://github.com/neuml/txtai/issues/1665)) ([#1666](https://github.com/neuml/txtai/pull/1666)) [@ErenAta16](https://github.com/ErenAta16)
- Skip empty filtered batches in ServiceTask ([#1667](https://github.com/neuml/txtai/issues/1667)) ([#1668](https://github.com/neuml/txtai/pull/1668)) [@Chanuth412-pixel](https://github.com/Chanuth412-pixel)
- Keep IVFSparse's automatic probe count above zero ([#1671](https://github.com/neuml/txtai/issues/1671)) ([#1672](https://github.com/neuml/txtai/pull/1672)) [@ErenAta16](https://github.com/ErenAta16)
- Normalize embeddings after removing principal components ([#1673](https://github.com/neuml/txtai/pull/1673)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Apply Faiss probe settings to wrapped IVF indexes ([#1674](https://github.com/neuml/txtai/issues/1674)) ([#1675](https://github.com/neuml/txtai/pull/1675)) [@ErenAta16](https://github.com/ErenAta16)
- Checksum precomputed vector contents when resuming an index ([#1678](https://github.com/neuml/txtai/issues/1678)) ([#1679](https://github.com/neuml/txtai/pull/1679)) [@ErenAta16](https://github.com/ErenAta16)
- Pin mcp below 2.0 for the api extra ([#1680](https://github.com/neuml/txtai/issues/1680)) ([#1681](https://github.com/neuml/txtai/pull/1681)) [@prassu017](https://github.com/prassu017)
- Match task select patterns case-insensitively ([#1686](https://github.com/neuml/txtai/issues/1686)) ([#1687](https://github.com/neuml/txtai/pull/1687)) [@manobhisriram](https://github.com/manobhisriram)
- Cap IVFSparse's cluster count at the training set size ([#1689](https://github.com/neuml/txtai/issues/1689)) ([#1690](https://github.com/neuml/txtai/pull/1690)) [@NayanBhut](https://github.com/NayanBhut)
- Search at least one block when IVFSparse's nprobe is zero ([#1691](https://github.com/neuml/txtai/issues/1691)) ([#1692](https://github.com/neuml/txtai/pull/1692)) [@NayanBhut](https://github.com/NayanBhut)
- Store falsy and array objects alongside document text ([#1695](https://github.com/neuml/txtai/pull/1695)) [@1AbdullahButt](https://github.com/1AbdullahButt)
- Measure explain token importance against the full text similarity ([#1696](https://github.com/neuml/txtai/pull/1696)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Use the configured revision when updating .gitattributes in HuggingFaceHub.save ([#1697](https://github.com/neuml/txtai/pull/1697)) [@maxnze1](https://github.com/maxnze1)
- Exclude deleted rows from IVFSparse top-k results ([#1700](https://github.com/neuml/txtai/pull/1700)) [@ErenAta16](https://github.com/ErenAta16)
- Apply the search limit lower bound to numeric zero ([#1701](https://github.com/neuml/txtai/pull/1701)) [@ErenAta16](https://github.com/ErenAta16)
- Check the document queue under the index write lock ([#1703](https://github.com/neuml/txtai/pull/1703)) [@ErenAta16](https://github.com/ErenAta16)
- Prevent ID-less upserts from overwriting documents after reindex ([#1704](https://github.com/neuml/txtai/pull/1704)) [@ErenAta16](https://github.com/ErenAta16)
- Start a new DuckDB transaction after saving to the current path ([#1705](https://github.com/neuml/txtai/issues/1705)) ([#1706](https://github.com/neuml/txtai/pull/1706)) [@manobhisriram](https://github.com/manobhisriram)
- Close the previous scoring instance on reindex ([#1707](https://github.com/neuml/txtai/issues/1707)) ([#1708](https://github.com/neuml/txtai/pull/1708)) [@manobhisriram](https://github.com/manobhisriram)
- Persist attribute removal in the RDBMS graph ([#1709](https://github.com/neuml/txtai/issues/1709)) ([#1710](https://github.com/neuml/txtai/pull/1710)) [@manobhisriram](https://github.com/manobhisriram)
- Resolve bound LIMIT and OFFSET values for similar() candidates ([#1713](https://github.com/neuml/txtai/pull/1713)) [@Pranesh-2005](https://github.com/Pranesh-2005)
- Resolve a bound LIMIT when slicing merged Cluster results ([#1714](https://github.com/neuml/txtai/pull/1714)) [@Pranesh-2005](https://github.com/Pranesh-2005)
- Recreate expression indexes after a reindex ([#1715](https://github.com/neuml/txtai/issues/1715)) ([#1716](https://github.com/neuml/txtai/pull/1716)) [@manobhisriram](https://github.com/manobhisriram)
- Return False from HuggingFaceHub.exists for a missing file or revision ([#1717](https://github.com/neuml/txtai/pull/1717)) [@maxnze1](https://github.com/maxnze1)
- Skip LiteLLM stream chunks without choices ([#1719](https://github.com/neuml/txtai/pull/1719)) [@imeerkhurram](https://github.com/imeerkhurram)
- Accept max_tokens in the OpenAI-compatible chat completions endpoint ([#1720](https://github.com/neuml/txtai/pull/1720)) [@imeerkhurram](https://github.com/imeerkhurram)
- Reject an empty search string in the edit tool ([#1721](https://github.com/neuml/txtai/pull/1721)) [@imeerkhurram](https://github.com/imeerkhurram)
- Fix workflow task documentation examples ([#1723](https://github.com/neuml/txtai/pull/1723)) [@manobhisriram](https://github.com/manobhisriram)
- Fix broken code examples in the documentation ([#1724](https://github.com/neuml/txtai/pull/1724)) [@manobhisriram](https://github.com/manobhisriram)
- Fix typos and outdated links in the documentation ([#1725](https://github.com/neuml/txtai/pull/1725)) [@manobhisriram](https://github.com/manobhisriram)
- Delete ids when only subindexes are enabled ([#1726](https://github.com/neuml/txtai/pull/1726)) [@manobhisriram](https://github.com/manobhisriram)
- Return empty results for an empty sparse scoring index ([#1727](https://github.com/neuml/txtai/pull/1727)) [@manobhisriram](https://github.com/manobhisriram)
- Return plain text from the OpenAI-compatible audio endpoints when response_format is text ([#1728](https://github.com/neuml/txtai/pull/1728)) [@manobhisriram](https://github.com/manobhisriram)
- Exit the console at the end of input ([#1729](https://github.com/neuml/txtai/pull/1729)) [@manobhisriram](https://github.com/manobhisriram)
- Replace documents with the same id in the client database ([#1731](https://github.com/neuml/txtai/pull/1731)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Raise an error when scalar quantization is combined with pca ([#1732](https://github.com/neuml/txtai/pull/1732)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Bound Cluster search limits below one, matching a single index ([#1733](https://github.com/neuml/txtai/issues/1733)) ([#1734](https://github.com/neuml/txtai/pull/1734)) [@NayanBhut](https://github.com/NayanBhut)
- Copy the configuration dictionary passed to Embeddings ([#1735](https://github.com/neuml/txtai/pull/1735)) [@pierceluu10](https://github.com/pierceluu10)
- Raise an error before updating a memory-mapped Faiss IVF index ([#1736](https://github.com/neuml/txtai/pull/1736)) [@pierceluu10](https://github.com/pierceluu10)
- Fix image task handling of encoded file extensions ([#1738](https://github.com/neuml/txtai/pull/1738)) [@Nikhila-Dhevi-R](https://github.com/Nikhila-Dhevi-R)
- Enable old_implicit_casting in DuckDB connections (#1742) ([#1742](https://github.com/neuml/txtai/issues/1742)) ([#1744](https://github.com/neuml/txtai/pull/1744)) [@Yin123-ybh](https://github.com/Yin123-ybh)
- Fix StreamTask iterator input validation ([#1746](https://github.com/neuml/txtai/pull/1746)) [@akashyadav1284](https://github.com/akashyadav1284)
- Number reversed ordered lists in descending order ([#1747](https://github.com/neuml/txtai/pull/1747)) [@adityajai119](https://github.com/adityajai119)
- Keep tied sparse weights up to the pgvector limit ([#1749](https://github.com/neuml/txtai/issues/1749)) ([#1750](https://github.com/neuml/txtai/pull/1750)) [@ErenAta16](https://github.com/ErenAta16)
- Fix bracketed and nested JSON fields with client databases ([#1751](https://github.com/neuml/txtai/issues/1751)) ([#1752](https://github.com/neuml/txtai/pull/1752)) [@VarunTx](https://github.com/VarunTx)
- Keep tied keyword candidates until common terms are scored ([#1755](https://github.com/neuml/txtai/issues/1755)) ([#1766](https://github.com/neuml/txtai/pull/1766)) [@ErenAta16](https://github.com/ErenAta16)
- Return an empty string for LLM responses without content ([#1762](https://github.com/neuml/txtai/pull/1762)) [@mmporong](https://github.com/mmporong)
- Fix SQL clauses that start with a unary operator ([#1764](https://github.com/neuml/txtai/pull/1764)) [@yuefdev](https://github.com/yuefdev)
- Fix HNSW search raising when the limit reaches the indexed row count ([#1767](https://github.com/neuml/txtai/issues/1767)) ([#1775](https://github.com/neuml/txtai/pull/1775)) [@MohamedO6](https://github.com/MohamedO6)
- Create ANN when parameters are set for external vectors ([#1768](https://github.com/neuml/txtai/issues/1768)) ([#1771](https://github.com/neuml/txtai/pull/1771)) [@Timtr1x](https://github.com/Timtr1x)
- Validate tar and zip archive entries against the output directory ([#1774](https://github.com/neuml/txtai/pull/1774)) [@TranHoaiPhu](https://github.com/TranHoaiPhu)
- Batch MaxSim scoring for supplied multi-vector candidates ([#1780](https://github.com/neuml/txtai/issues/1780)) ([#1781](https://github.com/neuml/txtai/pull/1781)) [@LowmistLMT](https://github.com/LowmistLMT)
- Update retired model ids in the LLM APIs notebook ([#1783](https://github.com/neuml/txtai/pull/1783)) [@leninworld](https://github.com/leninworld)
- Keep the Questions answer span end at or after its start ([#1786](https://github.com/neuml/txtai/pull/1786)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- fix(scoring): update TFIDF/BM25 stats on delete when document tokens are stored ([#1787](https://github.com/neuml/txtai/pull/1787)) [@themanoj-025](https://github.com/themanoj-025)
- Separate translated lines and chunks with a space ([#1788](https://github.com/neuml/txtai/issues/1788)) ([#1789](https://github.com/neuml/txtai/pull/1789)) [@MaiAditya](https://github.com/MaiAditya)
- Pass stop strings to non-streaming Hugging Face LLM generation ([#1793](https://github.com/neuml/txtai/issues/1793)) ([#1794](https://github.com/neuml/txtai/pull/1794)) [@MaiAditya](https://github.com/MaiAditya)
- Run lists of texts with different lengths in the Sequences pipeline ([#1796](https://github.com/neuml/txtai/pull/1796)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Keep a nested HTML table's rows out of the outer Markdown table ([#1799](https://github.com/neuml/txtai/pull/1799)) [@RionHwang0](https://github.com/RionHwang0)
- Fix frequent Windows build errors on Textractor ([#1800](https://github.com/neuml/txtai/issues/1800))
- Accept tuple, set and frozenset stop words in Tokenizer ([#1801](https://github.com/neuml/txtai/issues/1801)) ([#1822](https://github.com/neuml/txtai/pull/1822)) [@longmao623](https://github.com/longmao623)
- Replace `Tika.available()` with more efficient method ([#1802](https://github.com/neuml/txtai/issues/1802))
- Update the retiring OpenAI model id in the LLM APIs notebook ([#1803](https://github.com/neuml/txtai/pull/1803)) [@leninworld](https://github.com/leninworld)
- Group and order merged cluster results by column position ([#1806](https://github.com/neuml/txtai/pull/1806)) [@varunbhandarii](https://github.com/varunbhandarii)
- Match numeric values with the default SQLite REGEXP function ([#1807](https://github.com/neuml/txtai/pull/1807)) [@varunbhandarii](https://github.com/varunbhandarii)
- Label QA training answers at the end of the context ([#1812](https://github.com/neuml/txtai/pull/1812)) [@varunbhandarii](https://github.com/varunbhandarii)
- Remove only the echoed prompt from raw prompt LLM output ([#1813](https://github.com/neuml/txtai/pull/1813)) [@varunbhandarii](https://github.com/varunbhandarii)
- Set SSE content-type and support content parts in OpenAI chat endpoint ([#1814](https://github.com/neuml/txtai/pull/1814)) [@amanhammadK](https://github.com/amanhammadK)
- Convert hyphenated tool names to Python identifiers for smolagents ([#1815](https://github.com/neuml/txtai/issues/1815)) ([#1816](https://github.com/neuml/txtai/pull/1816)) [@saquibjawedbit](https://github.com/saquibjawedbit)
- Initialize the document database on search when an index was built with no documents ([#1818](https://github.com/neuml/txtai/pull/1818)) [@MohamedO6](https://github.com/MohamedO6)
- Validate BM25 k1 and b parameters ([#1819](https://github.com/neuml/txtai/pull/1819)) [@MohamedO6](https://github.com/MohamedO6)
- Validate normalize method in scoring normalization ([#1820](https://github.com/neuml/txtai/pull/1820)) [@MohamedO6](https://github.com/MohamedO6)
- Accept device strings for the gpu parameter ([#1823](https://github.com/neuml/txtai/pull/1823)) [@varunbhandarii](https://github.com/varunbhandarii)
- Keep empty texts in place when translating a batch ([#1824](https://github.com/neuml/txtai/pull/1824)) [@varunbhandarii](https://github.com/varunbhandarii)
- Keep decimal numbers in Summary pipeline output ([#1826](https://github.com/neuml/txtai/pull/1826)) [@varunbhandarii](https://github.com/varunbhandarii)
- Match multi-line edit tool searches in files with CRLF line endings ([#1827](https://github.com/neuml/txtai/pull/1827)) [@varunbhandarii](https://github.com/varunbhandarii)
- Record id offset in the Annoy backend so saved indexes pass exists() ([#1828](https://github.com/neuml/txtai/issues/1828)) ([#1829](https://github.com/neuml/txtai/pull/1829)) [@areebaf29](https://github.com/areebaf29)
- Keep the MCP test servers from enabling INFO logging, closes #1830 ([#1830](https://github.com/neuml/txtai/issues/1830)) ([#1920](https://github.com/neuml/txtai/pull/1920)) [@omerfarukkzl](https://github.com/omerfarukkzl)
- Update retired Groq and deprecated Voyage model ids in the LLM APIs notebook ([#1832](https://github.com/neuml/txtai/pull/1832)) [@leninworld](https://github.com/leninworld)
- Convert images to RGB before generating captions ([#1833](https://github.com/neuml/txtai/pull/1833)) [@varunbhandarii](https://github.com/varunbhandarii)
- Only take Questions answer spans from the context ([#1834](https://github.com/neuml/txtai/pull/1834)) [@varunbhandarii](https://github.com/varunbhandarii)
- Skip lines with only whitespace when translating text ([#1835](https://github.com/neuml/txtai/pull/1835)) [@varunbhandarii](https://github.com/varunbhandarii)
- Keep subindex ids aligned when the top level only has a multi-vector index ([#1836](https://github.com/neuml/txtai/pull/1836)) [@varunbhandarii](https://github.com/varunbhandarii)
- Count sparse integer labels by their highest ID ([#1839](https://github.com/neuml/txtai/pull/1839)) [@waterdoog](https://github.com/waterdoog)
- Bound Faiss ANN search limit to count ([#1841](https://github.com/neuml/txtai/issues/1841)) [@xixi-box](https://github.com/xixi-box) - _Credit to [@AbdallahAbudiab](https://github.com/AbdallahAbudiab) for reporting_
- Rollback failed DuckDB transactions ([#1843](https://github.com/neuml/txtai/issues/1843)) ([#1846](https://github.com/neuml/txtai/pull/1846)) [@AbsSadhu](https://github.com/AbsSadhu)  - _Credit to [@AbdallahAbudiab](https://github.com/AbdallahAbudiab) for reporting_
- Add additional IP checks to URLRetrieve pipeline ([#1844](https://github.com/neuml/txtai/issues/1844)) - _Credit to [@AbdallahAbudiab](https://github.com/AbdallahAbudiab) for reporting_
- Don't annotate the OpenAI and Anthropic chat tools as read-only ([#1845](https://github.com/neuml/txtai/issues/1845)) ([#1849](https://github.com/neuml/txtai/pull/1849)) [@amengnew](https://github.com/amengnew)
- Support fractional chunk sizes in Transcription with join=False, Fixes #1850 ([#1850](https://github.com/neuml/txtai/issues/1850)) ([#1851](https://github.com/neuml/txtai/pull/1851)) [@Mukassir-Ahmed-Farooqui](https://github.com/Mukassir-Ahmed-Farooqui)
- Create expression indexes on the documents table when a JSON field is wrapped in a function ([#1852](https://github.com/neuml/txtai/pull/1852)) [@Nafay-0](https://github.com/Nafay-0)
- Merge group by and distinct rows from each shard in cluster queries ([#1853](https://github.com/neuml/txtai/pull/1853)) [@Nafay-0](https://github.com/Nafay-0)
- Register builtin and bound method SQL functions under their own names ([#1854](https://github.com/neuml/txtai/pull/1854)) [@Nafay-0](https://github.com/Nafay-0)
- fix(search): return no results for nonpositive limits ([#1857](https://github.com/neuml/txtai/pull/1857)) [@Twiink](https://github.com/Twiink)
- Preserve explicit list item numbers in HTML to Markdown conversion ([#1861](https://github.com/neuml/txtai/pull/1861)) [@luxiaoyu070](https://github.com/luxiaoyu070)
- Skip the default score ordering for grouped similar() queries ([#1863](https://github.com/neuml/txtai/issues/1863)) ([#1864](https://github.com/neuml/txtai/pull/1864)) [@wfatih](https://github.com/wfatih)
- Apply SQL OFFSET to merged cluster search results ([#1865](https://github.com/neuml/txtai/pull/1865)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Recompute a partially written batch during vector recovery ([#1866](https://github.com/neuml/txtai/issues/1866)) ([#1867](https://github.com/neuml/txtai/pull/1867)) [@leninworld](https://github.com/leninworld)
- Accept bound methods and other callables as external vectors transforms ([#1869](https://github.com/neuml/txtai/pull/1869)) [@Nafay-0](https://github.com/Nafay-0)
- Apply minlength in Segmentation whether or not text cleaning is enabled ([#1870](https://github.com/neuml/txtai/pull/1870)) [@sohamsk13](https://github.com/sohamsk13)
- Raise the pgvector HNSW ef_search to the search limit ([#1871](https://github.com/neuml/txtai/issues/1871)) ([#1873](https://github.com/neuml/txtai/pull/1873)) [@wfatih](https://github.com/wfatih)
- Match PGText wildcard terms as prefixes ([#1872](https://github.com/neuml/txtai/issues/1872)) ([#1874](https://github.com/neuml/txtai/pull/1874)) [@wfatih](https://github.com/wfatih)
- Add an `rrf` setting for the hybrid Reciprocal Rank Fusion constant ([#1875](https://github.com/neuml/txtai/issues/1875)) ([#1876](https://github.com/neuml/txtai/pull/1876)) [@bhaskargurram-ai](https://github.com/bhaskargurram-ai)
- Handle NumPy arrays when building Tabular text ([#1877](https://github.com/neuml/txtai/pull/1877)) [@yuefdev](https://github.com/yuefdev)
- Prefix Python keywords in smolagents tool names ([#1878](https://github.com/neuml/txtai/issues/1878)) ([#1879](https://github.com/neuml/txtai/pull/1879)) [@happiness-cheng](https://github.com/happiness-cheng)
- Store final answers from streamed agent runs in memory ([#1881](https://github.com/neuml/txtai/issues/1881)) ([#1882](https://github.com/neuml/txtai/pull/1882)) [@happiness-cheng](https://github.com/happiness-cheng)
- Store object storage files relative to the prefix when loading ([#1883](https://github.com/neuml/txtai/pull/1883)) [@alialrikabi313](https://github.com/alialrikabi313)
- Keep each query's own limit in batch SQL searches ([#1884](https://github.com/neuml/txtai/pull/1884)) [@alialrikabi313](https://github.com/alialrikabi313)
- Return local text files as is from the agent read tool ([#1885](https://github.com/neuml/txtai/pull/1885)) [@Nafay-0](https://github.com/Nafay-0)
- Fix llama.cpp vectors truncating inputs to encodebatch tokens ([#1888](https://github.com/neuml/txtai/pull/1888)) [@abhishekacharya200](https://github.com/abhishekacharya200)
- Escape double quotes in generated column aliases, closes #1889 ([#1889](https://github.com/neuml/txtai/issues/1889)) ([#1890](https://github.com/neuml/txtai/pull/1890)) [@Mukassir-Ahmed-Farooqui](https://github.com/Mukassir-Ahmed-Farooqui)
- Run every scheduled workflow and log scheduler errors, closes #1891 ([#1891](https://github.com/neuml/txtai/issues/1891)) ([#1892](https://github.com/neuml/txtai/pull/1892)) [@Mukassir-Ahmed-Farooqui](https://github.com/Mukassir-Ahmed-Farooqui)
- Handle empty batches in LLM generation ([#1895](https://github.com/neuml/txtai/pull/1895)) [@leninworld](https://github.com/leninworld)
- Normalize custom stop words with tokenizer casing ([#1897](https://github.com/neuml/txtai/pull/1897)) [@leninworld](https://github.com/leninworld)
- Recognize uncompressed tar index archives ([#1898](https://github.com/neuml/txtai/issues/1898)) ([#1899](https://github.com/neuml/txtai/pull/1899)) [@leninworld](https://github.com/leninworld)
- Trim entirely silent audio to an empty waveform ([#1900](https://github.com/neuml/txtai/issues/1900)) ([#1901](https://github.com/neuml/txtai/pull/1901)) [@leninworld](https://github.com/leninworld)
- Stream agent answers as text through the API ([#1902](https://github.com/neuml/txtai/issues/1902)) ([#1903](https://github.com/neuml/txtai/pull/1903)) [@happiness-cheng](https://github.com/happiness-cheng)
- Handle NumPy arrays in workflow concat merges ([#1904](https://github.com/neuml/txtai/issues/1904)) ([#1905](https://github.com/neuml/txtai/pull/1905)) [@happiness-cheng](https://github.com/happiness-cheng)
- Cap SQLite ANN search limit at the sqlite-vec maximum ([#1906](https://github.com/neuml/txtai/pull/1906)) [@MEGH06](https://github.com/MEGH06)
- Apply the API limit default and cap to explain and batchexplain ([#1907](https://github.com/neuml/txtai/pull/1907)) [@MEGH06](https://github.com/MEGH06)
- Resolve reranker as the similarity for rag and extractor in application configs ([#1908](https://github.com/neuml/txtai/pull/1908)) [@MEGH06](https://github.com/MEGH06)
- Use the best search match as the RAG reference when the context source can't score text ([#1909](https://github.com/neuml/txtai/pull/1909)) [@Nafay-0](https://github.com/Nafay-0)
- Remove stop words before splitting words into ngrams ([#1910](https://github.com/neuml/txtai/pull/1910)) [@MEGH06](https://github.com/MEGH06)
- Prepare explain permutations the same way as the full text ([#1911](https://github.com/neuml/txtai/pull/1911)) [@MEGH06](https://github.com/MEGH06)
- Mix empty audio waveforms without crashing ([#1913](https://github.com/neuml/txtai/issues/1913)) ([#1914](https://github.com/neuml/txtai/pull/1914)) [@leninworld](https://github.com/leninworld)
- Fall back to row indexes when the tabular ID column is absent ([#1915](https://github.com/neuml/txtai/issues/1915)) ([#1916](https://github.com/neuml/txtai/pull/1916)) [@leninworld](https://github.com/leninworld)
- Keep ellipses and periods before closing quotes in Summary pipeline output ([#1919](https://github.com/neuml/txtai/pull/1919)) [@MEGH06](https://github.com/MEGH06)
- Check for index files under the prefix when an object storage index exists ([#1922](https://github.com/neuml/txtai/issues/1922)) ([#1946](https://github.com/neuml/txtai/pull/1946)) [@MaiAditya](https://github.com/MaiAditya)
- Handle tuple inputs the same as lists in workflow tasks ([#1926](https://github.com/neuml/txtai/pull/1926)) [@Nafay-0](https://github.com/Nafay-0)
- Accept string and unset speaker ids with multi-speaker ESPnet models ([#1928](https://github.com/neuml/txtai/issues/1928)) ([#1943](https://github.com/neuml/txtai/pull/1943)) [@AWaleed-Ahmed](https://github.com/AWaleed-Ahmed)
- Fix various build errors ([#1934](https://github.com/neuml/txtai/issues/1934))
- Update keyword index stats on delete from the terms index ([#1935](https://github.com/neuml/txtai/issues/1935)) ([#1937](https://github.com/neuml/txtai/pull/1937)) [@UPavankumar](https://github.com/UPavankumar)
- Lower default log level for LiteRT vectors component ([#1936](https://github.com/neuml/txtai/issues/1936)) ([#1940](https://github.com/neuml/txtai/pull/1940)) [@m3tinbekar](https://github.com/m3tinbekar)
- Preserve large integer IDs when a Tabular record omits an ID ([#1942](https://github.com/neuml/txtai/pull/1942)) [@yuefdev](https://github.com/yuefdev)
- Allow ConsoleTask to print non-JSON-serializable values ([#1944](https://github.com/neuml/txtai/pull/1944)) [@Nafay-0](https://github.com/Nafay-0)
- Tokenize sequence-sequence training targets with the target tokenizer ([#1952](https://github.com/neuml/txtai/pull/1952)) [@Nafay-0](https://github.com/Nafay-0)
- Skip quoted literals, identifiers and type casts in DuckDB bind parameter formatting ([#1954](https://github.com/neuml/txtai/pull/1954)) [@Nafay-0](https://github.com/Nafay-0)
- Apply the default scale when sparse scoring normalize is a non-Bayesian method name ([#1955](https://github.com/neuml/txtai/pull/1955)) [@MEGH06](https://github.com/MEGH06)
- Keep raw prompt text inside non-echoing LLM completions ([#1956](https://github.com/neuml/txtai/pull/1956)) [@huarunkai](https://github.com/huarunkai)
- Bound temporary memory for quantized NumPy and Torch searches ([#1957](https://github.com/neuml/txtai/issues/1957)) ([#1958](https://github.com/neuml/txtai/pull/1958)) [@dcaayushd](https://github.com/dcaayushd)
- Update graph topic ranks after a delete ([#1959](https://github.com/neuml/txtai/issues/1959)) ([#1960](https://github.com/neuml/txtai/pull/1960)) [@nachiiiket](https://github.com/nachiiiket)
- Propagate generation errors to streaming callers ([#1963](https://github.com/neuml/txtai/issues/1963)) ([#1964](https://github.com/neuml/txtai/pull/1964)) [@dcaayushd](https://github.com/dcaayushd)
- Drop credential headers on cross-origin redirects in URLRetrieve ([#1965](https://github.com/neuml/txtai/pull/1965)) [@atr-one](https://github.com/atr-one)
- Run workflow finalizers on early exit/errors and handle mapping and empty-task workflows ([#1966](https://github.com/neuml/txtai/pull/1966)) [@krishna-bairagi](https://github.com/krishna-bairagi)
- fix: return empty results for nonpositive limits in Annoy search ([#1967](https://github.com/neuml/txtai/pull/1967)) [@pcbeingused33](https://github.com/pcbeingused33)
- Keep the text of each section on reindex when sections share an id ([#1968](https://github.com/neuml/txtai/issues/1968)) ([#1969](https://github.com/neuml/txtai/pull/1969)) [@nachiiiket](https://github.com/nachiiiket)
- Handle empty scores and non-positive maxscore in Normalize.default ([#1970](https://github.com/neuml/txtai/issues/1970)) ([#1971](https://github.com/neuml/txtai/pull/1971)) [@TheCaptainUniverse](https://github.com/TheCaptainUniverse)
- Return similarity results in query order when queries repeat ([#1972](https://github.com/neuml/txtai/issues/1972)) ([#1973](https://github.com/neuml/txtai/pull/1973)) [@skssingh-source](https://github.com/skssingh-source)
- Keep quoted literals after an operator out of SQL aliases ([#1974](https://github.com/neuml/txtai/issues/1974)) ([#1975](https://github.com/neuml/txtai/pull/1975)) [@skssingh-source](https://github.com/skssingh-source)
- Only pass quality=keep for quantized JPEG images in ImageEncoder ([#1977](https://github.com/neuml/txtai/pull/1977)) [@751836594](https://github.com/751836594)
- Guard empty queues and close file handle in Documents ([#1978](https://github.com/neuml/txtai/pull/1978)) [@751836594](https://github.com/751836594)
- Return empty results for nonpositive IVFSparse search limits ([#1980](https://github.com/neuml/txtai/issues/1980)) ([#1981](https://github.com/neuml/txtai/pull/1981)) [@Chen-dreamyu](https://github.com/Chen-dreamyu)
- fix: return empty results for nonpositive limits in GGML search ([#1983](https://github.com/neuml/txtai/pull/1983)) [@pcbeingused33](https://github.com/pcbeingused33)
- fix(agent): paginate MCP tools/list responses in MCPTool.load ([#1984](https://github.com/neuml/txtai/pull/1984)) [@pcbeingused33](https://github.com/pcbeingused33)
- fix: keep the source spacing around inline formatting in HTML to Markdown ([#1986](https://github.com/neuml/txtai/issues/1986)) ([#1987](https://github.com/neuml/txtai/pull/1987)) [@dpgaharwal](https://github.com/dpgaharwal)
- Skip deleted documents when computing terms index weights ([#1988](https://github.com/neuml/txtai/pull/1988)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Return empty results for negative limits in SQLite ANN search ([#1989](https://github.com/neuml/txtai/issues/1989)) ([#1990](https://github.com/neuml/txtai/pull/1990)) [@wfatih](https://github.com/wfatih)
- Keep escaped quotes in SQL string literals as a single token ([#1992](https://github.com/neuml/txtai/issues/1992)) ([#1993](https://github.com/neuml/txtai/pull/1993)) [@UPavankumar](https://github.com/UPavankumar)
- Skip relationships when building graph search results ([#1997](https://github.com/neuml/txtai/issues/1997)) ([#1998](https://github.com/neuml/txtai/pull/1998)) [@wfatih](https://github.com/wfatih)
- Preserve CRLF when an edit inserts lines after an exact match (#2000) ([#2000](https://github.com/neuml/txtai/issues/2000)) ([#2001](https://github.com/neuml/txtai/pull/2001)) [@nivelux](https://github.com/nivelux)
- fix: return empty results for nonpositive limits in RabitQ search ([#2003](https://github.com/neuml/txtai/pull/2003)) [@pcbeingused33](https://github.com/pcbeingused33)
- Keep llama.cpp vectors defaults out of the embeddings config ([#2006](https://github.com/neuml/txtai/pull/2006)) [@abhishekacharya200](https://github.com/abhishekacharya200)
- Keep node id and data when graph copyattributes is enabled ([#2007](https://github.com/neuml/txtai/pull/2007)) [@abhishekacharya200](https://github.com/abhishekacharya200)
- fix: return empty results for nonpositive limits in PGVector search ([#2018](https://github.com/neuml/txtai/pull/2018)) [@pcbeingused33](https://github.com/pcbeingused33)

New Contributors
--------------------------

- [@Babyy-dev](https://github.com/Babyy-dev) made their first contribution in [#1573](https://github.com/neuml/txtai/issues/1573)
- [@Krushil-Dhankecha](https://github.com/Krushil-Dhankecha) made their first contribution in [#1575](https://github.com/neuml/txtai/issues/1575)
- [@prassu017](https://github.com/prassu017) made their first contribution in [#1650](https://github.com/neuml/txtai/issues/1650)
- [@visy-ani](https://github.com/visy-ani) made their first contribution in [#1651](https://github.com/neuml/txtai/issues/1651)
- [@Nikhila-Dhevi-R](https://github.com/Nikhila-Dhevi-R) made their first contribution in [#1657](https://github.com/neuml/txtai/issues/1657)
- [@Chanuth412-pixel](https://github.com/Chanuth412-pixel) made their first contribution in [#1659](https://github.com/neuml/txtai/issues/1659)
- [@ErenAta16](https://github.com/ErenAta16) made their first contribution in [#1666](https://github.com/neuml/txtai/issues/1666)
- [@Detoy](https://github.com/Detoy) made their first contribution in [#1684](https://github.com/neuml/txtai/issues/1684)
- [@NayanBhut](https://github.com/NayanBhut) made their first contribution in [#1690](https://github.com/neuml/txtai/issues/1690)
- [@Pranesh-2005](https://github.com/Pranesh-2005) made their first contribution in [#1713](https://github.com/neuml/txtai/issues/1713)
- [@imeerkhurram](https://github.com/imeerkhurram) made their first contribution in [#1719](https://github.com/neuml/txtai/issues/1719)
- [@pierceluu10](https://github.com/pierceluu10) made their first contribution in [#1735](https://github.com/neuml/txtai/issues/1735)
- [@Yin123-ybh](https://github.com/Yin123-ybh) made their first contribution in [#1744](https://github.com/neuml/txtai/issues/1744)
- [@akashyadav1284](https://github.com/akashyadav1284) made their first contribution in [#1746](https://github.com/neuml/txtai/issues/1746)
- [@adityajai119](https://github.com/adityajai119) made their first contribution in [#1747](https://github.com/neuml/txtai/issues/1747)
- [@VarunTx](https://github.com/VarunTx) made their first contribution in [#1752](https://github.com/neuml/txtai/issues/1752)
- [@richa-nvidia](https://github.com/richa-nvidia) made their first contribution in [#1756](https://github.com/neuml/txtai/issues/1756)
- [@phanindra798](https://github.com/phanindra798) made their first contribution in [#1759](https://github.com/neuml/txtai/issues/1759)
- [@xieliii](https://github.com/xieliii) made their first contribution in [#1760](https://github.com/neuml/txtai/issues/1760)
- [@JackyHsu-X](https://github.com/JackyHsu-X) made their first contribution in [#1761](https://github.com/neuml/txtai/issues/1761)
- [@mmporong](https://github.com/mmporong) made their first contribution in [#1762](https://github.com/neuml/txtai/issues/1762)
- [@adhikbuilds](https://github.com/adhikbuilds) made their first contribution in [#1763](https://github.com/neuml/txtai/issues/1763)
- [@yuefdev](https://github.com/yuefdev) made their first contribution in [#1764](https://github.com/neuml/txtai/issues/1764)
- [@Chen-dreamyu](https://github.com/Chen-dreamyu) made their first contribution in [#1770](https://github.com/neuml/txtai/issues/1770)
- [@Timtr1x](https://github.com/Timtr1x) made their first contribution in [#1771](https://github.com/neuml/txtai/issues/1771)
- [@TranHoaiPhu](https://github.com/TranHoaiPhu) made their first contribution in [#1774](https://github.com/neuml/txtai/issues/1774)
- [@MohamedO6](https://github.com/MohamedO6) made their first contribution in [#1775](https://github.com/neuml/txtai/issues/1775)
- [@LowmistLMT](https://github.com/LowmistLMT) made their first contribution in [#1781](https://github.com/neuml/txtai/issues/1781)
- [@its-amann](https://github.com/its-amann) made their first contribution in [#1782](https://github.com/neuml/txtai/issues/1782)
- [@leninworld](https://github.com/leninworld) made their first contribution in [#1783](https://github.com/neuml/txtai/issues/1783)
- [@0xArx](https://github.com/0xArx) made their first contribution in [#1785](https://github.com/neuml/txtai/issues/1785)
- [@themanoj-025](https://github.com/themanoj-025) made their first contribution in [#1787](https://github.com/neuml/txtai/issues/1787)
- [@RionHwang0](https://github.com/RionHwang0) made their first contribution in [#1797](https://github.com/neuml/txtai/issues/1797)
- [@varunbhandarii](https://github.com/varunbhandarii) made their first contribution in [#1806](https://github.com/neuml/txtai/issues/1806)
- [@masatakashiwagi](https://github.com/masatakashiwagi) made their first contribution in [#1810](https://github.com/neuml/txtai/issues/1810)
- [@amanhammadK](https://github.com/amanhammadK) made their first contribution in [#1814](https://github.com/neuml/txtai/issues/1814)
- [@saquibjawedbit](https://github.com/saquibjawedbit) made their first contribution in [#1816](https://github.com/neuml/txtai/issues/1816)
- [@Emiyelbarto](https://github.com/Emiyelbarto) made their first contribution in [#1817](https://github.com/neuml/txtai/issues/1817)
- [@longmao623](https://github.com/longmao623) made their first contribution in [#1822](https://github.com/neuml/txtai/issues/1822)
- [@areebaf29](https://github.com/areebaf29) made their first contribution in [#1829](https://github.com/neuml/txtai/issues/1829)
- [@waterdoog](https://github.com/waterdoog) made their first contribution in [#1839](https://github.com/neuml/txtai/issues/1839)
- [@AbsSadhu](https://github.com/AbsSadhu) made their first contribution in [#1846](https://github.com/neuml/txtai/issues/1846)
- [@hyeonsang010716](https://github.com/hyeonsang010716) made their first contribution in [#1848](https://github.com/neuml/txtai/issues/1848)
- [@Mukassir-Ahmed-Farooqui](https://github.com/Mukassir-Ahmed-Farooqui) made their first contribution in [#1851](https://github.com/neuml/txtai/issues/1851)
- [@Nafay-0](https://github.com/Nafay-0) made their first contribution in [#1852](https://github.com/neuml/txtai/issues/1852)
- [@Twiink](https://github.com/Twiink) made their first contribution in [#1857](https://github.com/neuml/txtai/issues/1857)
- [@luxiaoyu070](https://github.com/luxiaoyu070) made their first contribution in [#1861](https://github.com/neuml/txtai/issues/1861)
- [@wfatih](https://github.com/wfatih) made their first contribution in [#1864](https://github.com/neuml/txtai/issues/1864)
- [@sohamsk13](https://github.com/sohamsk13) made their first contribution in [#1870](https://github.com/neuml/txtai/issues/1870)
- [@bhaskargurram-ai](https://github.com/bhaskargurram-ai) made their first contribution in [#1876](https://github.com/neuml/txtai/issues/1876)
- [@happiness-cheng](https://github.com/happiness-cheng) made their first contribution in [#1879](https://github.com/neuml/txtai/issues/1879)
- [@alialrikabi313](https://github.com/alialrikabi313) made their first contribution in [#1883](https://github.com/neuml/txtai/issues/1883)
- [@AWaleed-Ahmed](https://github.com/AWaleed-Ahmed) made their first contribution in [#1886](https://github.com/neuml/txtai/issues/1886)
- [@abhishekacharya200](https://github.com/abhishekacharya200) made their first contribution in [#1888](https://github.com/neuml/txtai/issues/1888)
- [@MEGH06](https://github.com/MEGH06) made their first contribution in [#1906](https://github.com/neuml/txtai/issues/1906)
- [@omerfarukkzl](https://github.com/omerfarukkzl) made their first contribution in [#1920](https://github.com/neuml/txtai/issues/1920)
- [@UPavankumar](https://github.com/UPavankumar) made their first contribution in [#1937](https://github.com/neuml/txtai/issues/1937)
- [@m3tinbekar](https://github.com/m3tinbekar) made their first contribution in [#1940](https://github.com/neuml/txtai/issues/1940)
- [@huarunkai](https://github.com/huarunkai) made their first contribution in [#1956](https://github.com/neuml/txtai/issues/1956)
- [@dcaayushd](https://github.com/dcaayushd) made their first contribution in [#1958](https://github.com/neuml/txtai/issues/1958)
- [@nachiiiket](https://github.com/nachiiiket) made their first contribution in [#1960](https://github.com/neuml/txtai/issues/1960)
- [@atr-one](https://github.com/atr-one) made their first contribution in [#1965](https://github.com/neuml/txtai/issues/1965)
- [@krishna-bairagi](https://github.com/krishna-bairagi) made their first contribution in [#1966](https://github.com/neuml/txtai/issues/1966)
- [@pcbeingused33](https://github.com/pcbeingused33) made their first contribution in [#1967](https://github.com/neuml/txtai/issues/1967)
- [@TheCaptainUniverse](https://github.com/TheCaptainUniverse) made their first contribution in [#1971](https://github.com/neuml/txtai/issues/1971)
- [@skssingh-source](https://github.com/skssingh-source) made their first contribution in [#1973](https://github.com/neuml/txtai/issues/1973)
- [@751836594](https://github.com/751836594) made their first contribution in [#1977](https://github.com/neuml/txtai/issues/1977)
- [@bradl3e](https://github.com/bradl3e) made their first contribution in [#1985](https://github.com/neuml/txtai/issues/1985)
- [@dpgaharwal](https://github.com/dpgaharwal) made their first contribution in [#1987](https://github.com/neuml/txtai/issues/1987)
- [@zzhseu1108](https://github.com/zzhseu1108) made their first contribution in [#1991](https://github.com/neuml/txtai/issues/1991)
- [@ZadhidPowell](https://github.com/ZadhidPowell) made their first contribution in [#1994](https://github.com/neuml/txtai/issues/1994)
- [@nivelux](https://github.com/nivelux) made their first contribution in [#2001](https://github.com/neuml/txtai/issues/2001)
- [@raullenchai](https://github.com/raullenchai) made their first contribution in [#2004](https://github.com/neuml/txtai/issues/2004)

Contributors (85)
--------------------------

[@0xArx](https://github.com/0xArx) [@1AbdullahButt](https://github.com/1AbdullahButt) [@751836594](https://github.com/751836594) [@abhishekacharya200](https://github.com/abhishekacharya200) [@AbsSadhu](https://github.com/AbsSadhu) [@adhikbuilds](https://github.com/adhikbuilds) [@adityajai119](https://github.com/adityajai119) [@akashyadav1284](https://github.com/akashyadav1284) [@alialrikabi313](https://github.com/alialrikabi313) [@amanhammadK](https://github.com/amanhammadK) [@amengnew](https://github.com/amengnew) [@areebaf29](https://github.com/areebaf29) [@atr-one](https://github.com/atr-one) [@AWaleed-Ahmed](https://github.com/AWaleed-Ahmed) [@Babyy-dev](https://github.com/Babyy-dev) [@bhaskargurram-ai](https://github.com/bhaskargurram-ai) [@bradl3e](https://github.com/bradl3e) [@Chanuth412-pixel](https://github.com/Chanuth412-pixel) [@Chen-dreamyu](https://github.com/Chen-dreamyu) [@davidmezzetti](https://github.com/davidmezzetti) [@dcaayushd](https://github.com/dcaayushd) [@Detoy](https://github.com/Detoy) [@DEVJHAWAR11](https://github.com/DEVJHAWAR11) [@dpgaharwal](https://github.com/dpgaharwal) [@Emiyelbarto](https://github.com/Emiyelbarto) [@ErenAta16](https://github.com/ErenAta16) [@happiness-cheng](https://github.com/happiness-cheng) [@huarunkai](https://github.com/huarunkai) [@HuaTNA](https://github.com/HuaTNA) [@hyeonsang010716](https://github.com/hyeonsang010716) [@imeerkhurram](https://github.com/imeerkhurram) [@its-amann](https://github.com/its-amann) [@JackyHsu-X](https://github.com/JackyHsu-X) [@krishna-bairagi](https://github.com/krishna-bairagi) [@Krushil-Dhankecha](https://github.com/Krushil-Dhankecha) [@leninworld](https://github.com/leninworld) [@longmao623](https://github.com/longmao623) [@LowmistLMT](https://github.com/LowmistLMT) [@luxiaoyu070](https://github.com/luxiaoyu070) [@m3tinbekar](https://github.com/m3tinbekar) [@MaiAditya](https://github.com/MaiAditya) [@manobhisriram](https://github.com/manobhisriram) [@masatakashiwagi](https://github.com/masatakashiwagi) [@maxnze1](https://github.com/maxnze1) [@MEGH06](https://github.com/MEGH06) [@mmporong](https://github.com/mmporong) [@MohamedO6](https://github.com/MohamedO6) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) [@morgan-coded](https://github.com/morgan-coded) [@Mukassir-Ahmed-Farooqui](https://github.com/Mukassir-Ahmed-Farooqui) [@nachiiiket](https://github.com/nachiiiket) [@Nafay-0](https://github.com/Nafay-0) [@NayanBhut](https://github.com/NayanBhut) [@Nikhila-Dhevi-R](https://github.com/Nikhila-Dhevi-R) [@nivelux](https://github.com/nivelux) [@omerfarukkzl](https://github.com/omerfarukkzl) [@pcbeingused33](https://github.com/pcbeingused33) [@phanindra798](https://github.com/phanindra798) [@pierceluu10](https://github.com/pierceluu10) [@Pranesh-2005](https://github.com/Pranesh-2005) [@prassu017](https://github.com/prassu017) [@raullenchai](https://github.com/raullenchai) [@richa-nvidia](https://github.com/richa-nvidia) [@RionHwang0](https://github.com/RionHwang0) [@saquibjawedbit](https://github.com/saquibjawedbit) [@sarankumar1325](https://github.com/sarankumar1325) [@skssingh-source](https://github.com/skssingh-source) [@sohamsk13](https://github.com/sohamsk13) [@TheCaptainUniverse](https://github.com/TheCaptainUniverse) [@themanoj-025](https://github.com/themanoj-025) [@Timtr1x](https://github.com/Timtr1x) [@TranHoaiPhu](https://github.com/TranHoaiPhu) [@Twiink](https://github.com/Twiink) [@UPavankumar](https://github.com/UPavankumar) [@varunbhandarii](https://github.com/varunbhandarii) [@VarunTx](https://github.com/VarunTx) [@visy-ani](https://github.com/visy-ani) [@waterdoog](https://github.com/waterdoog) [@wfatih](https://github.com/wfatih) [@xieliii](https://github.com/xieliii) [@xixi-box](https://github.com/xixi-box) [@Yin123-ybh](https://github.com/Yin123-ybh) [@yuefdev](https://github.com/yuefdev) [@ZadhidPowell](https://github.com/ZadhidPowell) [@zzhseu1108](https://github.com/zzhseu1108)

**Full Changelog**: https://github.com/neuml/txtai/compare/v9.15.0...v9.16.0

---

## [v9.15.0](https://github.com/neuml/txtai/releases/tag/v9.15.0) - 2026-11-23

**This release adds new OpenAI client providers, a Milvus Lite sparse ANN backend and a wide range of improvements to SQL queries, graph search, workflows, indexing, RAG and HTML extraction, along with numerous bug fixes.**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------

- Add Milvus Lite sparse ANN backend ([#1420](https://github.com/neuml/txtai/issues/1420)) [@W1nnnd](https://github.com/W1nnnd)
- Add OpenAI client LLM and Vectors providers ([#1640](https://github.com/neuml/txtai/issues/1640)) [@MaiAditya](https://github.com/MaiAditya)

Improvements
--------------------------

- Replace HTML line breaks with newlines in HTMLToMarkdown ([#1345](https://github.com/neuml/txtai/issues/1345)) [@L4XB](https://github.com/L4XB)
- Keep word spacing and drop empty link targets in HTMLToMarkdown ([#1347](https://github.com/neuml/txtai/issues/1347)) [@L4XB](https://github.com/L4XB)
- Preserve ordered-list start values in HTMLToMarkdown ([#1356](https://github.com/neuml/txtai/issues/1356)) [@gauravch-code](https://github.com/gauravch-code)
- Use each query's hybrid weights when batching similar clauses ([#1359](https://github.com/neuml/txtai/issues/1359)) [@Yuilona](https://github.com/Yuilona)
- Honor an empty allow list in the bash agent tool ([#1362](https://github.com/neuml/txtai/issues/1362)) [@Winoren](https://github.com/Winoren)
- Preserve partial audio windows in Signal.trim ([#1375](https://github.com/neuml/txtai/issues/1375)) [@HuaTNA](https://github.com/HuaTNA)
- Preserve workflow and task configuration dictionaries ([#1377](https://github.com/neuml/txtai/issues/1377)) [@leeshengis](https://github.com/leeshengis)
- Forward backend options during streaming speech generation ([#1390](https://github.com/neuml/txtai/issues/1390)) [@HuaTNA](https://github.com/HuaTNA)
- Respect numeric zero label flattening thresholds ([#1399](https://github.com/neuml/txtai/issues/1399)) [@HuaTNA](https://github.com/HuaTNA)
- Use native RaBitQ point counts ([#1402](https://github.com/neuml/txtai/issues/1402)) [@gouyt13](https://github.com/gouyt13)
- Respect numeric zero entity flattening thresholds ([#1406](https://github.com/neuml/txtai/issues/1406)) [@HuaTNA](https://github.com/HuaTNA)
- Keep the paragraphs of a blockquote on separate lines in HTMLToMarkdown ([#1408](https://github.com/neuml/txtai/issues/1408)) [@RavSinghChandan](https://github.com/RavSinghChandan)
- Keep text wrapped in inline elements inside article paragraphs ([#1409](https://github.com/neuml/txtai/issues/1409)) [@george07-t](https://github.com/george07-t)
- Keep list items wrapped in inline elements in article mode ([#1421](https://github.com/neuml/txtai/issues/1421)) [@george07-t](https://github.com/george07-t)
- Keep lists inside a blockquote as Markdown lists in HTMLToMarkdown ([#1422](https://github.com/neuml/txtai/issues/1422)) [@RavSinghChandan](https://github.com/RavSinghChandan)
- Preserve line endings when editing files ([#1426](https://github.com/neuml/txtai/issues/1426)) [@amengnew](https://github.com/amengnew)
- Weight cluster avg() by the non-NULL count of the averaged column ([#1434](https://github.com/neuml/txtai/issues/1434)) [@digit50](https://github.com/digit50)
- Keep batchterms output aligned when a query has no similar() clause ([#1440](https://github.com/neuml/txtai/issues/1440)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Build the deletes set once in Terms.save ([#1448](https://github.com/neuml/txtai/issues/1448)) [@moneebullah25](https://github.com/moneebullah25)
- Mark deleted ids in a single pass in Terms.delete ([#1454](https://github.com/neuml/txtai/issues/1454)) [@DEVJHAWAR11](https://github.com/DEVJHAWAR11)
- Select top results instead of sorting every score in numpy and torch ANN search ([#1456](https://github.com/neuml/txtai/issues/1456)) [@DEVJHAWAR11](https://github.com/DEVJHAWAR11)
- Select top results instead of sorting every score in GGML ANN search ([#1459](https://github.com/neuml/txtai/issues/1459)) [@serhiizghama](https://github.com/serhiizghama)
- Keep the backticks of inline code in HTMLToMarkdown ([#1461](https://github.com/neuml/txtai/issues/1461)) [@L4XB](https://github.com/L4XB)
- Preserve stereo channels when AudioStream resamples playback ([#1465](https://github.com/neuml/txtai/issues/1465)) [@HuaTNA](https://github.com/HuaTNA)
- Encode images without a format as PNG in ImageEncoder ([#1467](https://github.com/neuml/txtai/issues/1467)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Export all workflow batches in ExportTask ([#1481](https://github.com/neuml/txtai/issues/1481)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Add a datatype setting to the zvec backends ([#1493](https://github.com/neuml/txtai/issues/1493)) [@PerryLink](https://github.com/PerryLink)
- Find appended best matches when IVFSparse probes only some blocks ([#1499](https://github.com/neuml/txtai/issues/1499)) [@morgan-coded](https://github.com/morgan-coded)
- Find ids to delete in a single pass when content is disabled ([#1505](https://github.com/neuml/txtai/issues/1505)) [@tanishqbaweja](https://github.com/tanishqbaweja)
- Apply the API limit default and bounds to batchsearch ([#1510](https://github.com/neuml/txtai/issues/1510)) [@Fahmid-Arman](https://github.com/Fahmid-Arman)
- Renumber sections with ROW_NUMBER() when reindexing ([#1514](https://github.com/neuml/txtai/issues/1514)) [@tanishqbaweja](https://github.com/tanishqbaweja)
- Search graph SIMILAR() clauses by index ids when content is disabled ([#1516](https://github.com/neuml/txtai/issues/1516)) [@Fahmid-Arman](https://github.com/Fahmid-Arman)
- Use each similar clause's own number of candidates when batching ([#1523](https://github.com/neuml/txtai/issues/1523)) [@MaiAditya](https://github.com/MaiAditya)
- Recognize Cypher keyword formatting in graph search ([#1533](https://github.com/neuml/txtai/issues/1533)) [@HuaTNA](https://github.com/HuaTNA)
- Make batched workflow task result packing linear ([#1537](https://github.com/neuml/txtai/issues/1537)) [@FOWEPJF255](https://github.com/FOWEPJF255)
- Keep definition list terms in HTMLToMarkdown article text ([#1547](https://github.com/neuml/txtai/issues/1547)) [@DheerajPiduru52](https://github.com/DheerajPiduru52)
- Extract nested HTML articles once ([#1552](https://github.com/neuml/txtai/issues/1552)) [@HuaTNA](https://github.com/HuaTNA)
- Use the SQL LIMIT clause when slicing merged Cluster results ([#1579](https://github.com/neuml/txtai/issues/1579)) [@MaiAditya](https://github.com/MaiAditya)
- Keep mixed uncommon/common keyword results independent of insertion order ([#1591](https://github.com/neuml/txtai/issues/1591)) [@0z5a](https://github.com/0z5a)
- Give stopword-only communities a generated topic name ([#1609](https://github.com/neuml/txtai/issues/1609)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Merge, group and order aliased columns in cluster results, closes [#1613](https://github.com/neuml/txtai/issues/1613) ([#1614](https://github.com/neuml/txtai/issues/1614)) [@67-luck](https://github.com/67-luck)
- Use the rabitqlib 0.8 index API in the RaBitQ backend ([#1616](https://github.com/neuml/txtai/issues/1616)) [@gouyt13](https://github.com/gouyt13)
- Create function tools from docstrings when smolagents rejects their type hints ([#1621](https://github.com/neuml/txtai/issues/1621)) [@MaiAditya](https://github.com/MaiAditya)
- Use the default weight for unweighted edges in Graph.showpath ([#1622](https://github.com/neuml/txtai/issues/1622)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Use the configured name and description for typed function tools ([#1624](https://github.com/neuml/txtai/issues/1624)) [@MaiAditya](https://github.com/MaiAditya)
- Keep NumPy array values in Tabular rows, closes [#1629](https://github.com/neuml/txtai/issues/1629) ([#1630](https://github.com/neuml/txtai/issues/1630)) [@nurlanmnn](https://github.com/nurlanmnn)
- Keep prompt text in LLM responses to chat messages ([#1631](https://github.com/neuml/txtai/issues/1631)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Only remove the leading marker from required and prohibited RAG query terms ([#1635](https://github.com/neuml/txtai/issues/1635)) [@abhiishek-sharma](https://github.com/abhiishek-sharma)
- Match configured topic stopwords case-insensitively ([#1636](https://github.com/neuml/txtai/issues/1636)) [@anubhavlal07](https://github.com/anubhavlal07)
- Pass stripthink=False through the LLM and RAG API endpoints ([#1638](https://github.com/neuml/txtai/issues/1638)) [@MaiAditya](https://github.com/MaiAditya)
- Use the compression format passed to Archive.save for tar files ([#1644](https://github.com/neuml/txtai/issues/1644)) [@1AbdullahButt](https://github.com/1AbdullahButt)
- Keep unique ngrams in the order they first appear ([#1646](https://github.com/neuml/txtai/issues/1646)) [@maxnze1](https://github.com/maxnze1)

Bug Fixes
--------------------------

- fix(recovery): verify recovered checkpoint batches against the current run's ids ([#1293](https://github.com/neuml/txtai/issues/1293)) [@Ashfaqbs](https://github.com/Ashfaqbs)
- Explain DuckDB query errors that abort the transaction ([#1341](https://github.com/neuml/txtai/issues/1341)) [@devYRPauli](https://github.com/devYRPauli)
- Fix StorageTask listing failing on tagged storage inputs ([#1348](https://github.com/neuml/txtai/issues/1348)) [@rtmalikian](https://github.com/rtmalikian)
- Return no results from Reranker when a search has no matches ([#1350](https://github.com/neuml/txtai/issues/1350)) [@CodeWithMoin](https://github.com/CodeWithMoin)
- Merge aggregate columns written in uppercase across shards ([#1352](https://github.com/neuml/txtai/issues/1352)) [@raashish1601](https://github.com/raashish1601)
- Sort NULL values like SQLite when merging ordered results ([#1353](https://github.com/neuml/txtai/issues/1353)) [@raashish1601](https://github.com/raashish1601)
- Write RDBMS graph attribute changes to the database ([#1361](https://github.com/neuml/txtai/issues/1361)) [@kartsan03](https://github.com/kartsan03)
- Fix LogOdds.calibrate to compute the mean once instead of per score ([#1365](https://github.com/neuml/txtai/issues/1365)) [@rtmalikian](https://github.com/rtmalikian)
- Fall back to row index when Tabular IDs are NaN ([#1366](https://github.com/neuml/txtai/issues/1366)) [@amengnew](https://github.com/amengnew)
- Use only the query argument of similar() clauses in terms and explain ([#1367](https://github.com/neuml/txtai/issues/1367)) [@jipeng6036-del](https://github.com/jipeng6036-del)
- Fix infertopics ignoring topiced neighbors when untopiced ones outnumber them ([#1373](https://github.com/neuml/txtai/issues/1373)) [@moneebullah25](https://github.com/moneebullah25)
- Fix graph similar() clause truncating text with commas and dropping apostrophes ([#1376](https://github.com/neuml/txtai/issues/1376)) [@moneebullah25](https://github.com/moneebullah25)
- Fix cluster group by merge for mixed case columns and NULL group keys ([#1381](https://github.com/neuml/txtai/issues/1381)) [@moneebullah25](https://github.com/moneebullah25)
- Parse exponent notation numbers as literals in SQL queries ([#1382](https://github.com/neuml/txtai/issues/1382)) [@moneebullah25](https://github.com/moneebullah25)
- Switch SQLite ANN connections when load() is given a new path ([#1385](https://github.com/neuml/txtai/issues/1385)) [@kartsan03](https://github.com/kartsan03)
- Replace continue statement in HTMLToMarkdown list handler ([#1386](https://github.com/neuml/txtai/issues/1386)) [@RizgarOzan](https://github.com/RizgarOzan)
- Handle ServiceTask responses without a Content-Type or body ([#1387](https://github.com/neuml/txtai/issues/1387)) [@RizgarOzan](https://github.com/RizgarOzan)
- Reject a semicolon in a SQL query instead of cutting the statement ([#1388](https://github.com/neuml/txtai/issues/1388)) [@PerryLink](https://github.com/PerryLink)
- Escape search result text in the console so it isn't parsed as markup ([#1392](https://github.com/neuml/txtai/issues/1392)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- fix(workflow): write a URL without a filename to a file, not to the directory ([#1400](https://github.com/neuml/txtai/issues/1400)) [@PerryLink](https://github.com/PerryLink)
- fix(scoring): surface sparse model errors from stop() instead of failing silently ([#1403](https://github.com/neuml/txtai/issues/1403)) [@rtmalikian](https://github.com/rtmalikian)
- Allow empty index and upsert batches with subindexes ([#1413](https://github.com/neuml/txtai/issues/1413)) [@kartsan03](https://github.com/kartsan03)
- Return no answer for unmapped QA span tokens ([#1430](https://github.com/neuml/txtai/issues/1430)) [@HuaTNA](https://github.com/HuaTNA)
- Fix Segmentation paragraph and section splits on whitespace-only blank lines ([#1441](https://github.com/neuml/txtai/issues/1441)) [@spicysharkco](https://github.com/spicysharkco)
- Skip unreadable files in the grep tool, closes [#1419](https://github.com/neuml/txtai/issues/1419) ([#1443](https://github.com/neuml/txtai/issues/1443)) [@pacocartones](https://github.com/pacocartones)
- Keep documents with a None text field and an object in all stores ([#1435](https://github.com/neuml/txtai/issues/1435)) [@digit50](https://github.com/digit50)
- Score cross-encoder labels by class probability instead of raw logit ([#1436](https://github.com/neuml/txtai/issues/1436)) [@digit50](https://github.com/digit50)
- Preserve agent dependency import errors ([#1450](https://github.com/neuml/txtai/issues/1450)) [@original4422](https://github.com/original4422)
- Raise FileNotFoundError in ReadTool when file does not exist ([#1444](https://github.com/neuml/txtai/issues/1444)) ([#1449](https://github.com/neuml/txtai/issues/1449)) [@ace-ify](https://github.com/ace-ify)
- Skip PGText insert when a batch has no text rows ([#1447](https://github.com/neuml/txtai/issues/1447)) [@moneebullah25](https://github.com/moneebullah25)
- Validate object storage download paths ([#1410](https://github.com/neuml/txtai/issues/1410)) [@r4venrudy](https://github.com/r4venrudy)
- Avoid negative sleeps when workflow deadlines pass ([#1424](https://github.com/neuml/txtai/issues/1424)) [@HuaTNA](https://github.com/HuaTNA)
- Keep RAG reference ids aligned with texts when empty texts are skipped ([#1473](https://github.com/neuml/txtai/issues/1473)) [@r0h1tb](https://github.com/r0h1tb)
- Store classification labels under the label key for custom label columns ([#1477](https://github.com/neuml/txtai/issues/1477)) [@r0h1tb](https://github.com/r0h1tb)
- fix(graph): resolve integer ids when content is disabled ([#1476](https://github.com/neuml/txtai/issues/1476)) [@rtmalikian](https://github.com/rtmalikian)
- Fix dead Dockerfile and Apache Tika links in docs ([#1485](https://github.com/neuml/txtai/issues/1485)) [@sarankumar1325](https://github.com/sarankumar1325)
- Handle IVFSparse searches with mixed float dtypes ([#1484](https://github.com/neuml/txtai/issues/1484)) [@morgan-coded](https://github.com/morgan-coded)
- Fix typos in docstrings, comments and docs ([#1486](https://github.com/neuml/txtai/issues/1486)) [@sarankumar1325](https://github.com/sarankumar1325)
- Write a URL with no path to a file when RetrieveTask keeps the directory structure ([#1487](https://github.com/neuml/txtai/issues/1487)) [@sarankumar1325](https://github.com/sarankumar1325)
- Remove downloaded temporary files after extraction errors ([#1489](https://github.com/neuml/txtai/issues/1489)) [@HuaTNA](https://github.com/HuaTNA)
- Ubuntu 26 breaks the build ([#1492](https://github.com/neuml/txtai/issues/1492))
- Latest version of RaBitQ breaks macOS build ([#1494](https://github.com/neuml/txtai/issues/1494))
- Fix empty reindex when columns.store doesn't include the `text` column ([#1496](https://github.com/neuml/txtai/issues/1496)) [@tanishqbaweja](https://github.com/tanishqbaweja)
- Decode local file URIs in FileTask ([#1508](https://github.com/neuml/txtai/issues/1508)) [@HuaTNA](https://github.com/HuaTNA)
- Fix limit=0 being treated as unset in search and graph query ([#1521](https://github.com/neuml/txtai/issues/1521)) [@arzharch](https://github.com/arzharch)
- Match whole similar placeholders in SQL and graph queries ([#1512](https://github.com/neuml/txtai/issues/1512)) [@Fahmid-Arman](https://github.com/Fahmid-Arman)
- Decode local file URIs before SafeOpen validation ([#1525](https://github.com/neuml/txtai/issues/1525)) [@HuaTNA](https://github.com/HuaTNA)
- fix(sql): keep the type name in cast() out of column resolution ([#1520](https://github.com/neuml/txtai/issues/1520)) [@serhiizghama](https://github.com/serhiizghama)
- fix: use midpoint median in log-odds calibration ([#1519](https://github.com/neuml/txtai/issues/1519)) [@flysheep-ai](https://github.com/flysheep-ai)
- Split signs from operators when tokenizing SQL ([#1535](https://github.com/neuml/txtai/issues/1535)) [@MaiAditya](https://github.com/MaiAditya)
- fix(workflow): raise on HTTP error responses in ServiceTask ([#1542](https://github.com/neuml/txtai/issues/1542)) [@Aftabbs](https://github.com/Aftabbs)
- Escape pipes in HTMLToMarkdown table cells, closes [#1317](https://github.com/neuml/txtai/issues/1317) ([#1543](https://github.com/neuml/txtai/issues/1543)) [@kevin9327](https://github.com/kevin9327)
- Check that the ANN backend supports upserts and deletes before changing any data ([#1545](https://github.com/neuml/txtai/issues/1545)) [@rishi02102017](https://github.com/rishi02102017)
- Update LiteLLM test to add finish_reason for streaming ([#1548](https://github.com/neuml/txtai/issues/1548))
- docs: replace dead faiss-wheels issue link in the FAQ ([#1541](https://github.com/neuml/txtai/issues/1541)) [@sarankumar1325](https://github.com/sarankumar1325)
- Track nested parentheses in SQL function arguments ([#1550](https://github.com/neuml/txtai/issues/1550)) [@MaiAditya](https://github.com/MaiAditya)
- Keep an empty documents queue instead of replacing it ([#1555](https://github.com/neuml/txtai/issues/1555)) [@arindam77](https://github.com/arindam77)
- fix(workflow): preserve falsy ServiceTask params ([#1559](https://github.com/neuml/txtai/issues/1559)) [@Harbor404](https://github.com/Harbor404)
- Resolve bracket expressions on the right side of SQL operators ([#1561](https://github.com/neuml/txtai/issues/1561)) [@MaiAditya](https://github.com/MaiAditya)
- fix(database): match order by columns case-insensitively in Aggregate.orderby ([#1565](https://github.com/neuml/txtai/issues/1565)) [@rtmalikian](https://github.com/rtmalikian)
- Keep quotes inside quoted similar() text in SQL queries, closes [#1566](https://github.com/neuml/txtai/issues/1566) ([#1567](https://github.com/neuml/txtai/issues/1567)) [@kushaldave002](https://github.com/kushaldave002)
- Stop IS NULL from consuming the next token in SQL expressions ([#1569](https://github.com/neuml/txtai/issues/1569)) [@MaiAditya](https://github.com/MaiAditya)
- Support case expressions in SQL queries ([#1571](https://github.com/neuml/txtai/issues/1571)) [@MaiAditya](https://github.com/MaiAditya)
- Check that subindex ANN backends support upserts and deletes before changing any data ([#1577](https://github.com/neuml/txtai/issues/1577)) [@MaiAditya](https://github.com/MaiAditya)
- Keep the section text on reindex when columns.store leaves out a custom text column ([#1583](https://github.com/neuml/txtai/issues/1583)) [@Fahmid-Arman](https://github.com/Fahmid-Arman)
- Match the SQL alias keyword in any case, closes [#1588](https://github.com/neuml/txtai/issues/1588) ([#1589](https://github.com/neuml/txtai/issues/1589)) [@Krushil-Dhankecha](https://github.com/Krushil-Dhankecha)
- Pin llama-cpp-python to 0.3.36 on Windows builds ([#1592](https://github.com/neuml/txtai/issues/1592)) [@MaiAditya](https://github.com/MaiAditya)
- Fix docstring Args entries that name parameters the functions do not take ([#1593](https://github.com/neuml/txtai/issues/1593)) [@VenishPaneliya](https://github.com/VenishPaneliya)
- Fix remaining docstring Args names that do not match signatures ([#1596](https://github.com/neuml/txtai/issues/1596)) [@akram1089](https://github.com/akram1089)
- Keep empty similar() text from leaving a closing paren in WHERE ([#1599](https://github.com/neuml/txtai/issues/1599)) [@akram1089](https://github.com/akram1089)
- Recognize FILE:// and File:// URIs the same as file:// ([#1600](https://github.com/neuml/txtai/issues/1600)) [@akram1089](https://github.com/akram1089)
- Return no results for a search limit of 0 with dense and hybrid indexes ([#1602](https://github.com/neuml/txtai/issues/1602)) [@MaiAditya](https://github.com/MaiAditya)
- Return None for rows without an object in serialize encoders, closes [#1607](https://github.com/neuml/txtai/issues/1607) ([#1608](https://github.com/neuml/txtai/issues/1608)) [@nurlanmnn](https://github.com/nurlanmnn)
- Resolve builtin SQL function references ([#1581](https://github.com/neuml/txtai/issues/1581)) [@HuaTNA](https://github.com/HuaTNA)
- Document the workers default as 0, which is what the signature uses ([#1612](https://github.com/neuml/txtai/issues/1612)) [@VenishPaneliya](https://github.com/VenishPaneliya)
- Handle NULL scores in cluster default sorting ([#1618](https://github.com/neuml/txtai/issues/1618)) [@HuaTNA](https://github.com/HuaTNA)
- Keep SQLite operators and collation names out of SQL column resolution ([#1626](https://github.com/neuml/txtai/issues/1626)) [@arindam77](https://github.com/arindam77)
- Sort by order by expressions that contain spaces, closes [#1627](https://github.com/neuml/txtai/issues/1627) ([#1628](https://github.com/neuml/txtai/issues/1628)) [@chuenchen309](https://github.com/chuenchen309)
- Fix OpenAI chat completions with generation parameters for embeddings and workflows ([#1648](https://github.com/neuml/txtai/issues/1648)) [@MaiAditya](https://github.com/MaiAditya)

New Contributors
--------------------------

- [@Ashfaqbs](https://github.com/Ashfaqbs) made their first contribution in [#1293](https://github.com/neuml/txtai/issues/1293)
- [@L4XB](https://github.com/L4XB) made their first contribution in [#1345](https://github.com/neuml/txtai/issues/1345)
- [@CodeWithMoin](https://github.com/CodeWithMoin) made their first contribution in [#1350](https://github.com/neuml/txtai/issues/1350)
- [@raashish1601](https://github.com/raashish1601) made their first contribution in [#1352](https://github.com/neuml/txtai/issues/1352)
- [@rtmalikian](https://github.com/rtmalikian) made their first contribution in [#1348](https://github.com/neuml/txtai/issues/1348)
- [@Yuilona](https://github.com/Yuilona) made their first contribution in [#1359](https://github.com/neuml/txtai/issues/1359)
- [@Winoren](https://github.com/Winoren) made their first contribution in [#1362](https://github.com/neuml/txtai/issues/1362)
- [@jipeng6036-del](https://github.com/jipeng6036-del) made their first contribution in [#1367](https://github.com/neuml/txtai/issues/1367)
- [@moneebullah25](https://github.com/moneebullah25) made their first contribution in [#1373](https://github.com/neuml/txtai/issues/1373)
- [@amengnew](https://github.com/amengnew) made their first contribution in [#1366](https://github.com/neuml/txtai/issues/1366)
- [@RizgarOzan](https://github.com/RizgarOzan) made their first contribution in [#1386](https://github.com/neuml/txtai/issues/1386)
- [@leeshengis](https://github.com/leeshengis) made their first contribution in [#1377](https://github.com/neuml/txtai/issues/1377)
- [@PerryLink](https://github.com/PerryLink) made their first contribution in [#1388](https://github.com/neuml/txtai/issues/1388)
- [@gouyt13](https://github.com/gouyt13) made their first contribution in [#1402](https://github.com/neuml/txtai/issues/1402)
- [@michaelkillgta](https://github.com/michaelkillgta) made their first contribution in [#1397](https://github.com/neuml/txtai/issues/1397)
- [@george07-t](https://github.com/george07-t) made their first contribution in [#1409](https://github.com/neuml/txtai/issues/1409)
- [@r4venrudy](https://github.com/r4venrudy) made their first contribution in [#1410](https://github.com/neuml/txtai/issues/1410)
- [@RavSinghChandan](https://github.com/RavSinghChandan) made their first contribution in [#1408](https://github.com/neuml/txtai/issues/1408)
- [@W1nnnd](https://github.com/W1nnnd) made their first contribution in [#1420](https://github.com/neuml/txtai/issues/1420)
- [@digit50](https://github.com/digit50) made their first contribution in [#1434](https://github.com/neuml/txtai/issues/1434)
- [@original4422](https://github.com/original4422) made their first contribution in [#1450](https://github.com/neuml/txtai/issues/1450)
- [@DEVJHAWAR11](https://github.com/DEVJHAWAR11) made their first contribution in [#1454](https://github.com/neuml/txtai/issues/1454)
- [@ace-ify](https://github.com/ace-ify) made their first contribution in [#1449](https://github.com/neuml/txtai/issues/1449)
- [@r0h1tb](https://github.com/r0h1tb) made their first contribution in [#1473](https://github.com/neuml/txtai/issues/1473)
- [@sarankumar1325](https://github.com/sarankumar1325) made their first contribution in [#1485](https://github.com/neuml/txtai/issues/1485)
- [@spicysharkco](https://github.com/spicysharkco) made their first contribution in [#1441](https://github.com/neuml/txtai/issues/1441)
- [@tanishqbaweja](https://github.com/tanishqbaweja) made their first contribution in [#1496](https://github.com/neuml/txtai/issues/1496)
- [@Fahmid-Arman](https://github.com/Fahmid-Arman) made their first contribution in [#1510](https://github.com/neuml/txtai/issues/1510)
- [@arzharch](https://github.com/arzharch) made their first contribution in [#1521](https://github.com/neuml/txtai/issues/1521)
- [@MaiAditya](https://github.com/MaiAditya) made their first contribution in [#1523](https://github.com/neuml/txtai/issues/1523)
- [@flysheep-ai](https://github.com/flysheep-ai) made their first contribution in [#1519](https://github.com/neuml/txtai/issues/1519)
- [@Aftabbs](https://github.com/Aftabbs) made their first contribution in [#1542](https://github.com/neuml/txtai/issues/1542)
- [@kevin9327](https://github.com/kevin9327) made their first contribution in [#1543](https://github.com/neuml/txtai/issues/1543)
- [@rishi02102017](https://github.com/rishi02102017) made their first contribution in [#1545](https://github.com/neuml/txtai/issues/1545)
- [@DheerajPiduru52](https://github.com/DheerajPiduru52) made their first contribution in [#1547](https://github.com/neuml/txtai/issues/1547)
- [@FOWEPJF255](https://github.com/FOWEPJF255) made their first contribution in [#1537](https://github.com/neuml/txtai/issues/1537)
- [@arindam77](https://github.com/arindam77) made their first contribution in [#1555](https://github.com/neuml/txtai/issues/1555)
- [@Harbor404](https://github.com/Harbor404) made their first contribution in [#1559](https://github.com/neuml/txtai/issues/1559)
- [@kushaldave002](https://github.com/kushaldave002) made their first contribution in [#1567](https://github.com/neuml/txtai/issues/1567)
- [@VenishPaneliya](https://github.com/VenishPaneliya) made their first contribution in [#1593](https://github.com/neuml/txtai/issues/1593)
- [@Krushil-Dhankecha](https://github.com/Krushil-Dhankecha) made their first contribution in [#1589](https://github.com/neuml/txtai/issues/1589)
- [@0z5a](https://github.com/0z5a) made their first contribution in [#1591](https://github.com/neuml/txtai/issues/1591)
- [@akram1089](https://github.com/akram1089) made their first contribution in [#1596](https://github.com/neuml/txtai/issues/1596)
- [@nurlanmnn](https://github.com/nurlanmnn) made their first contribution in [#1608](https://github.com/neuml/txtai/issues/1608)
- [@67-luck](https://github.com/67-luck) made their first contribution in [#1614](https://github.com/neuml/txtai/issues/1614)
- [@abhiishek-sharma](https://github.com/abhiishek-sharma) made their first contribution in [#1635](https://github.com/neuml/txtai/issues/1635)
- [@anubhavlal07](https://github.com/anubhavlal07) made their first contribution in [#1636](https://github.com/neuml/txtai/issues/1636)
- [@1AbdullahButt](https://github.com/1AbdullahButt) made their first contribution in [#1644](https://github.com/neuml/txtai/issues/1644)
- [@maxnze1](https://github.com/maxnze1) made their first contribution in [#1646](https://github.com/neuml/txtai/issues/1646)

Contributors (58)
--------------------------

[@0z5a](https://github.com/0z5a) [@1AbdullahButt](https://github.com/1AbdullahButt) [@67-luck](https://github.com/67-luck) [@abhiishek-sharma](https://github.com/abhiishek-sharma) [@ace-ify](https://github.com/ace-ify) [@Aftabbs](https://github.com/Aftabbs) [@akram1089](https://github.com/akram1089) [@amengnew](https://github.com/amengnew) [@anubhavlal07](https://github.com/anubhavlal07) [@arindam77](https://github.com/arindam77) [@arzharch](https://github.com/arzharch) [@Ashfaqbs](https://github.com/Ashfaqbs) [@chuenchen309](https://github.com/chuenchen309) [@CodeWithMoin](https://github.com/CodeWithMoin) [@DEVJHAWAR11](https://github.com/DEVJHAWAR11) [@devYRPauli](https://github.com/devYRPauli) [@DheerajPiduru52](https://github.com/DheerajPiduru52) [@digit50](https://github.com/digit50) [@Fahmid-Arman](https://github.com/Fahmid-Arman) [@flysheep-ai](https://github.com/flysheep-ai) [@FOWEPJF255](https://github.com/FOWEPJF255) [@gauravch-code](https://github.com/gauravch-code) [@george07-t](https://github.com/george07-t) [@gouyt13](https://github.com/gouyt13) [@Harbor404](https://github.com/Harbor404) [@HuaTNA](https://github.com/HuaTNA) [@jipeng6036-del](https://github.com/jipeng6036-del) [@kartsan03](https://github.com/kartsan03) [@kevin9327](https://github.com/kevin9327) [@Krushil-Dhankecha](https://github.com/Krushil-Dhankecha) [@kushaldave002](https://github.com/kushaldave002) [@L4XB](https://github.com/L4XB) [@leeshengis](https://github.com/leeshengis) [@MaiAditya](https://github.com/MaiAditya) [@maxnze1](https://github.com/maxnze1) [@michaelkillgta](https://github.com/michaelkillgta) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) [@moneebullah25](https://github.com/moneebullah25) [@morgan-coded](https://github.com/morgan-coded) [@nurlanmnn](https://github.com/nurlanmnn) [@original4422](https://github.com/original4422) [@pacocartones](https://github.com/pacocartones) [@PerryLink](https://github.com/PerryLink) [@r0h1tb](https://github.com/r0h1tb) [@r4venrudy](https://github.com/r4venrudy) [@raashish1601](https://github.com/raashish1601) [@RavSinghChandan](https://github.com/RavSinghChandan) [@rishi02102017](https://github.com/rishi02102017) [@RizgarOzan](https://github.com/RizgarOzan) [@rtmalikian](https://github.com/rtmalikian) [@sarankumar1325](https://github.com/sarankumar1325) [@serhiizghama](https://github.com/serhiizghama) [@spicysharkco](https://github.com/spicysharkco) [@tanishqbaweja](https://github.com/tanishqbaweja) [@VenishPaneliya](https://github.com/VenishPaneliya) [@W1nnnd](https://github.com/W1nnnd) [@Winoren](https://github.com/Winoren) [@Yuilona](https://github.com/Yuilona)

**Full Changelog**: https://github.com/neuml/txtai/compare/v9.14.0...v9.15.0

---

## [v9.14.0](https://github.com/neuml/txtai/releases/tag/v9.14.0) - 2026-10-06

**This release adds new ANN backends for RaBitQ and Zvec Sparse, native support for ONNX vectors along with a bonanza of improvements and bug fixes**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------

- Add ONNX vectors backend ([#1211](https://github.com/neuml/txtai/issues/1211), [#1212](https://github.com/neuml/txtai/issues/1212)) [@joseph-bergin](https://github.com/joseph-bergin)
- Add RaBitQ as an ANN backend ([#1244](https://github.com/neuml/txtai/issues/1244), [#1251](https://github.com/neuml/txtai/issues/1251)) [@pma1999](https://github.com/pma1999)
- Add Zvec Sparse ANN ([#1280](https://github.com/neuml/txtai/issues/1280), [#1307](https://github.com/neuml/txtai/issues/1307)) [@Ni0ri](https://github.com/Ni0ri)
- Require Python 3.11 ([#1273](https://github.com/neuml/txtai/issues/1273))

Improvements
--------------------------

- Update vectors package to standardize fallback logic ([#1221](https://github.com/neuml/txtai/issues/1221))
- Support pooling_mode with models trained with recent Sentence Transformers ([#1292](https://github.com/neuml/txtai/issues/1292))
- Refactor ANN unit tests ([#1305](https://github.com/neuml/txtai/issues/1305))
- Support trust_remote_code in associated AutoModels ([#1342](https://github.com/neuml/txtai/issues/1342))

Bug Fixes
--------------------------

- Latest version of LiteLLM is broken with Python 3.10+ ([#1193](https://github.com/neuml/txtai/issues/1193))
- Fix bash tool hanging on commands that read stdin ([#1209](https://github.com/neuml/txtai/issues/1209), [#1210](https://github.com/neuml/txtai/issues/1210)) [@pacocartones](https://github.com/pacocartones)
- fix(api): parse the graph query parameter as a bool ([#1213](https://github.com/neuml/txtai/issues/1213)) [@serhiizghama](https://github.com/serhiizghama)
- Load the Milvus collection when opening a saved index ([#1214](https://github.com/neuml/txtai/issues/1214)) [@morgan-coded](https://github.com/morgan-coded)
- Ignore padding rows in LateEncoder scores ([#1215](https://github.com/neuml/txtai/issues/1215)) [@morgan-coded](https://github.com/morgan-coded)
- Resolve label filters by label id ([#1216](https://github.com/neuml/txtai/issues/1216)) [@morgan-coded](https://github.com/morgan-coded)
- Improve late pooling configuration errors ([#1217](https://github.com/neuml/txtai/issues/1217)) [@morgan-coded](https://github.com/morgan-coded)
- Keep count() accurate after repeated deletes in GGML and IVFSparse ([#1218](https://github.com/neuml/txtai/issues/1218)) [@morgan-coded](https://github.com/morgan-coded)
- Delete every index entry for an id in Terms ([#1219](https://github.com/neuml/txtai/issues/1219)) [@morgan-coded](https://github.com/morgan-coded)
- fix(vectors): remove the sparse spool file when checkpointing is disabled ([#1220](https://github.com/neuml/txtai/issues/1220)) [@serhiizghama](https://github.com/serhiizghama)
- Keep the archive working directory alive when saving a loaded index ([#1222](https://github.com/neuml/txtai/issues/1222)) [@morgan-coded](https://github.com/morgan-coded)
- Key the vectors model cache by configuration ([#1223](https://github.com/neuml/txtai/issues/1223)) [@morgan-coded](https://github.com/morgan-coded)
- Save empty keyword and content indexes without errors ([#1224](https://github.com/neuml/txtai/issues/1224)) [@morgan-coded](https://github.com/morgan-coded)
- fix(workflow): add request timeout to ServiceTask ([#1225](https://github.com/neuml/txtai/issues/1225), [#1226](https://github.com/neuml/txtai/issues/1226)) [@pacocartones](https://github.com/pacocartones)
- Select the top documents in LateEncoder by the document axis ([#1227](https://github.com/neuml/txtai/issues/1227)) [@morgan-coded](https://github.com/morgan-coded)
- Fix ANN delete on quantized Torch stores and tiny GGML indexes ([#1228](https://github.com/neuml/txtai/issues/1228)) [@morgan-coded](https://github.com/morgan-coded)
- Fix Transform.stream() yielding a None text value into the encoder ([#1231](https://github.com/neuml/txtai/issues/1231)) [@AmirF194](https://github.com/AmirF194)
- fix(ann): honor quantize: false in the Faiss and SQLite backends ([#1234](https://github.com/neuml/txtai/issues/1234)) [@serhiizghama](https://github.com/serhiizghama)
- Fix quantize: false silently enabling Q8_0 quantization in the GGML backend ([#1235](https://github.com/neuml/txtai/issues/1235), [#1236](https://github.com/neuml/txtai/issues/1236)) [@AmirF194](https://github.com/AmirF194)
- Fix Cluster combining avg() as an unweighted mean of shard averages ([#1237](https://github.com/neuml/txtai/issues/1237)) [@AmirF194](https://github.com/AmirF194)
- fix(database): don't drop rows when sorting or grouping by a JSON field ([#1238](https://github.com/neuml/txtai/issues/1238)) [@serhiizghama](https://github.com/serhiizghama)
- Latest version of Transformers has breaking change for Text to Audio pipeline ([#1239](https://github.com/neuml/txtai/issues/1239))
- Save IVFSparse indexes after deleting with NumPy ids ([#1241](https://github.com/neuml/txtai/issues/1241)) [@morgan-coded](https://github.com/morgan-coded)
- Set the HNSW delete counter when loading an index ([#1242](https://github.com/neuml/txtai/issues/1242)) [@morgan-coded](https://github.com/morgan-coded)
- Keep community nodes that match none of the topic terms ([#1243](https://github.com/neuml/txtai/issues/1243)) [@linhongyu510](https://github.com/linhongyu510)
- fix(api): forward zero weights and url-encode parameters in Cluster search ([#1245](https://github.com/neuml/txtai/issues/1245)) [@serhiizghama](https://github.com/serhiizghama)
- Honor the nfeatures setting in IVFSparse ([#1246](https://github.com/neuml/txtai/issues/1246), [#1250](https://github.com/neuml/txtai/issues/1250)) [@liugj0710](https://github.com/liugj0710)
- Keep deleted keyword results excluded after common-term scoring ([#1247](https://github.com/neuml/txtai/issues/1247), [#1248](https://github.com/neuml/txtai/issues/1248)) [@LimbC-C](https://github.com/LimbC-C)
- Keep SQLite ANN data when saving a modified index to a new path ([#1249](https://github.com/neuml/txtai/issues/1249)) [@Irahan2](https://github.com/Irahan2)
- Fix DuckDB.formatargs dropping repeated named bind parameters ([#1252](https://github.com/neuml/txtai/issues/1252), [#1253](https://github.com/neuml/txtai/issues/1253)) [@AmirF194](https://github.com/AmirF194)
- Preserve local filenames in RetrieveTask ([#1255](https://github.com/neuml/txtai/issues/1255), [#1256](https://github.com/neuml/txtai/issues/1256)) [@dingpuyu](https://github.com/dingpuyu)
- Support explicit LIKE escapes in wildcard term queries ([#1258](https://github.com/neuml/txtai/issues/1258), [#1259](https://github.com/neuml/txtai/issues/1259)) [@LimbC-C](https://github.com/LimbC-C)
- Preserve falsy TemplateTask rule matches ([#1261](https://github.com/neuml/txtai/issues/1261), [#1262](https://github.com/neuml/txtai/issues/1262)) [@HuaTNA](https://github.com/HuaTNA)
- Label QA spans without the answer with the CLS token ([#1263](https://github.com/neuml/txtai/issues/1263), [#1264](https://github.com/neuml/txtai/issues/1264)) [@huiq777](https://github.com/huiq777)
- Fix training with pandas DataFrames ([#1265](https://github.com/neuml/txtai/issues/1265), [#1266](https://github.com/neuml/txtai/issues/1266)) [@huiq777](https://github.com/huiq777)
- Preserve reusable RagTask inputs ([#1267](https://github.com/neuml/txtai/issues/1267), [#1268](https://github.com/neuml/txtai/issues/1268)) [@HuaTNA](https://github.com/HuaTNA)
- Pack rows into chunks up to and including maxlength ([#1269](https://github.com/neuml/txtai/issues/1269), [#1270](https://github.com/neuml/txtai/issues/1270)) [@huiq777](https://github.com/huiq777)
- Reject iterator inputs for multi-action tasks without buffering ([#1271](https://github.com/neuml/txtai/issues/1271), [#1272](https://github.com/neuml/txtai/issues/1272)) [@LimbC-C](https://github.com/LimbC-C)
- Preserve keyword document ID types across save/load ([#1274](https://github.com/neuml/txtai/issues/1274), [#1275](https://github.com/neuml/txtai/issues/1275)) [@HuaTNA](https://github.com/HuaTNA)
- Fall back to root tokenizers for ONNX and LiteRT Hub subdirectory models ([#1277](https://github.com/neuml/txtai/issues/1277)) [@morgan-coded](https://github.com/morgan-coded)
- Ignore negative deletion IDs in NumPy and Torch ANN indexes ([#1278](https://github.com/neuml/txtai/issues/1278), [#1279](https://github.com/neuml/txtai/issues/1279)) [@LimbC-C](https://github.com/LimbC-C)
- Normalize SQLite binary ANN similarity scores ([#1281](https://github.com/neuml/txtai/issues/1281), [#1282](https://github.com/neuml/txtai/issues/1282)) [@LimbC-C](https://github.com/LimbC-C)
- Format nested HTML lists without duplicating items ([#1284](https://github.com/neuml/txtai/issues/1284), [#1286](https://github.com/neuml/txtai/issues/1286)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Keep uppercase tokens in alphanumeric tokenization with lowercase=False ([#1285](https://github.com/neuml/txtai/issues/1285), [#1287](https://github.com/neuml/txtai/issues/1287)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- Open lazy SQLite connections before saving indexes ([#1288](https://github.com/neuml/txtai/issues/1288), [#1290](https://github.com/neuml/txtai/issues/1290)) [@LimbC-C](https://github.com/LimbC-C)
- Include offset rows in similar() candidates ([#1289](https://github.com/neuml/txtai/issues/1289), [#1291](https://github.com/neuml/txtai/issues/1291)) [@devYRPauli](https://github.com/devYRPauli)
- Pad batched inputs in the Summary pipeline ([#1294](https://github.com/neuml/txtai/issues/1294), [#1295](https://github.com/neuml/txtai/issues/1295)) [@Bdysj](https://github.com/Bdysj)
- Store only the quantized index in the RaBitQ backend ([#1297](https://github.com/neuml/txtai/issues/1297)) [@pma1999](https://github.com/pma1999)
- Preserve integer document IDs and numeric column types in Tabular ([#1298](https://github.com/neuml/txtai/issues/1298), [#1299](https://github.com/neuml/txtai/issues/1299)) [@LimbC-C](https://github.com/LimbC-C)
- Return OpenAI-compliant index, created and finish_reason from chat completions ([#1300](https://github.com/neuml/txtai/issues/1300), [#1301](https://github.com/neuml/txtai/issues/1301)) [@Bdysj](https://github.com/Bdysj)
- Delete the requested rows when ANN ids are a NumPy array ([#1302](https://github.com/neuml/txtai/issues/1302), [#1303](https://github.com/neuml/txtai/issues/1303)) [@kartsan03](https://github.com/kartsan03)
- Support append and delete in the RaBitQ ivf mode ([#1304](https://github.com/neuml/txtai/issues/1304)) [@pma1999](https://github.com/pma1999)
- Fix ordinary streaming output buffering with stripthink enabled ([#1310](https://github.com/neuml/txtai/issues/1310), [#1311](https://github.com/neuml/txtai/issues/1311)) [@tuanzirwar](https://github.com/tuanzirwar)
- Keep graph categories aligned with topics after a delete ([#1313](https://github.com/neuml/txtai/issues/1313), [#1315](https://github.com/neuml/txtai/issues/1315)) [@devYRPauli](https://github.com/devYRPauli)
- Parse true and false as boolean literals in SQL queries ([#1314](https://github.com/neuml/txtai/issues/1314), [#1316](https://github.com/neuml/txtai/issues/1316)) [@devYRPauli](https://github.com/devYRPauli)
- Keep all rows for native vstack merges with list inputs ([#1319](https://github.com/neuml/txtai/issues/1319), [#1320](https://github.com/neuml/txtai/issues/1320)) [@Zhuoxi2000](https://github.com/Zhuoxi2000)
- Cache document token vectors in Reranker ([#1321](https://github.com/neuml/txtai/issues/1321)) [@morgan-coded](https://github.com/morgan-coded)
- Keep 0 and False in concat merge outputs ([#1322](https://github.com/neuml/txtai/issues/1322), [#1323](https://github.com/neuml/txtai/issues/1323)) [@Lesereingrape](https://github.com/Lesereingrape)
- Fix DuckDB bind parameters followed by a non-word character not being converted ([#1324](https://github.com/neuml/txtai/issues/1324), [#1325](https://github.com/neuml/txtai/issues/1325)) [@Lesereingrape](https://github.com/Lesereingrape)
- Decode bash tool output as UTF-8 instead of locale encoding ([#1326](https://github.com/neuml/txtai/issues/1326), [#1327](https://github.com/neuml/txtai/issues/1327)) [@manobhisriram](https://github.com/manobhisriram)
- Skip NULL aggregate values from shards with no matching rows ([#1330](https://github.com/neuml/txtai/issues/1330), [#1331](https://github.com/neuml/txtai/issues/1331)) [@gauravch-code](https://github.com/gauravch-code)
- Respect explicitly selected falsy ID column names in Tabular ([#1332](https://github.com/neuml/txtai/issues/1332), [#1333](https://github.com/neuml/txtai/issues/1333)) [@HuaTNA](https://github.com/HuaTNA)
- Keep node id 0 in graph path search results ([#1334](https://github.com/neuml/txtai/issues/1334), [#1335](https://github.com/neuml/txtai/issues/1335)) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97)
- docs: correct the workflow input tuple from (2, 2) to (2, 8) ([#1336](https://github.com/neuml/txtai/issues/1336), [#1337](https://github.com/neuml/txtai/issues/1337)) [@shabeeth2](https://github.com/shabeeth2)
- Keep DuckDB bind values in query order when a parameter repeats ([#1338](https://github.com/neuml/txtai/issues/1338)) [@serhiizghama](https://github.com/serhiizghama)

New Contributors
--------------------------

- [@pacocartones](https://github.com/pacocartones) made their first contribution in https://github.com/neuml/txtai/pull/1210
- [@joseph-bergin](https://github.com/joseph-bergin) made their first contribution in https://github.com/neuml/txtai/pull/1212
- [@Irahan2](https://github.com/Irahan2) made their first contribution in https://github.com/neuml/txtai/pull/1249
- [@dingpuyu](https://github.com/dingpuyu) made their first contribution in https://github.com/neuml/txtai/pull/1256
- [@linhongyu510](https://github.com/linhongyu510) made their first contribution in https://github.com/neuml/txtai/pull/1243
- [@LimbC-C](https://github.com/LimbC-C) made their first contribution in https://github.com/neuml/txtai/pull/1248
- [@liugj0710](https://github.com/liugj0710) made their first contribution in https://github.com/neuml/txtai/pull/1250
- [@HuaTNA](https://github.com/HuaTNA) made their first contribution in https://github.com/neuml/txtai/pull/1262
- [@huiq777](https://github.com/huiq777) made their first contribution in https://github.com/neuml/txtai/pull/1270
- [@pma1999](https://github.com/pma1999) made their first contribution in https://github.com/neuml/txtai/pull/1251
- [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) made their first contribution in https://github.com/neuml/txtai/pull/1287
- [@Bdysj](https://github.com/Bdysj) made their first contribution in https://github.com/neuml/txtai/pull/1295
- [@kartsan03](https://github.com/kartsan03) made their first contribution in https://github.com/neuml/txtai/pull/1303
- [@Ni0ri](https://github.com/Ni0ri) made their first contribution in https://github.com/neuml/txtai/pull/1307
- [@Zhuoxi2000](https://github.com/Zhuoxi2000) made their first contribution in https://github.com/neuml/txtai/pull/1320
- [@Lesereingrape](https://github.com/Lesereingrape) made their first contribution in https://github.com/neuml/txtai/pull/1325
- [@manobhisriram](https://github.com/manobhisriram) made their first contribution in https://github.com/neuml/txtai/pull/1327
- [@tuanzirwar](https://github.com/tuanzirwar) made their first contribution in https://github.com/neuml/txtai/pull/1311
- [@gauravch-code](https://github.com/gauravch-code) made their first contribution in https://github.com/neuml/txtai/pull/1331
- [@shabeeth2](https://github.com/shabeeth2) made their first contribution in https://github.com/neuml/txtai/pull/1337

Contributors (24)
--------------------------

[@AmirF194](https://github.com/AmirF194) [@Bdysj](https://github.com/Bdysj) [@devYRPauli](https://github.com/devYRPauli) [@dingpuyu](https://github.com/dingpuyu) [@gauravch-code](https://github.com/gauravch-code) [@HuaTNA](https://github.com/HuaTNA) [@huiq777](https://github.com/huiq777) [@Irahan2](https://github.com/Irahan2) [@joseph-bergin](https://github.com/joseph-bergin) [@kartsan03](https://github.com/kartsan03) [@Lesereingrape](https://github.com/Lesereingrape) [@LimbC-C](https://github.com/LimbC-C) [@linhongyu510](https://github.com/linhongyu510) [@liugj0710](https://github.com/liugj0710) [@manobhisriram](https://github.com/manobhisriram) [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) [@morgan-coded](https://github.com/morgan-coded) [@Ni0ri](https://github.com/Ni0ri) [@pacocartones](https://github.com/pacocartones) [@pma1999](https://github.com/pma1999) [@serhiizghama](https://github.com/serhiizghama) [@shabeeth2](https://github.com/shabeeth2) [@tuanzirwar](https://github.com/tuanzirwar) [@Zhuoxi2000](https://github.com/Zhuoxi2000)

**Full Changelog**: https://github.com/neuml/txtai/compare/v9.13.0...v9.14.0

---

## [v9.13.0](https://github.com/neuml/txtai/releases/tag/v9.13.0) - 2026-08-27

**This release adds LEMUR learned multi-vector retrieval, expands late-interaction retrieval capabilities, and includes improvements to MUVERA and pooling along with a number of bug fixes.**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------

- Add LEMUR: Learned Multi-Vector Retrieval ([#1024](https://github.com/neuml/txtai/issues/1024), [#1164](https://github.com/neuml/txtai/issues/1164), [#1169](https://github.com/neuml/txtai/issues/1169), [#1170](https://github.com/neuml/txtai/issues/1170), [#1171](https://github.com/neuml/txtai/issues/1171), [#1172](https://github.com/neuml/txtai/issues/1172), [#1190](https://github.com/neuml/txtai/issues/1190), [#1194](https://github.com/neuml/txtai/issues/1194), [#1196](https://github.com/neuml/txtai/issues/1196)) [@morgan-coded](https://github.com/morgan-coded)
- Add configurable mean centering to late pooling ([#1168](https://github.com/neuml/txtai/issues/1168)) [@morgan-coded](https://github.com/morgan-coded)
- Add max pooling ([#1185](https://github.com/neuml/txtai/issues/1185), [#1186](https://github.com/neuml/txtai/issues/1186)) [@Aryan-Pardeshi](https://github.com/Aryan-Pardeshi)

Improvements
--------------------------

- Convert MUVERA algorithm from NumPy to Torch ([#1167](https://github.com/neuml/txtai/issues/1167), [#1178](https://github.com/neuml/txtai/issues/1178)) [@Aryan-Pardeshi](https://github.com/Aryan-Pardeshi)
- Refactor late encoding logic to cleanup logic paths ([#1180](https://github.com/neuml/txtai/issues/1180))
- Add safeopen validation to retrieve task output ([#1181](https://github.com/neuml/txtai/issues/1181))
- Clamp default Faiss nprobe to nlist ([#1203](https://github.com/neuml/txtai/issues/1203), [#1206](https://github.com/neuml/txtai/issues/1206)) [@morgan-coded](https://github.com/morgan-coded)

Bug Fixes
--------------------------

- fix: create default agent tools on first use ([#1174](https://github.com/neuml/txtai/issues/1174), [#1175](https://github.com/neuml/txtai/issues/1175)) [@LHMQ878](https://github.com/LHMQ878)
- Latest version of docling causing Windows build errors ([#1176](https://github.com/neuml/txtai/issues/1176))
- fix(muvera): consume true token rows instead of batch-padded ones ([#1177](https://github.com/neuml/txtai/issues/1177)) [@Anai-Guo](https://github.com/Anai-Guo)
- Fix OpenAI chat message selection ([#1182](https://github.com/neuml/txtai/issues/1182), [#1183](https://github.com/neuml/txtai/issues/1183)) [@FU-max-boop](https://github.com/FU-max-boop)
- PoolingFactory.method raises KeyError on a pooling config without pooling_mode_mean_tokens ([#1187](https://github.com/neuml/txtai/issues/1187)) [@Aryan-Pardeshi](https://github.com/Aryan-Pardeshi)
- fix: rank CrossEncoder by a fixed label, not top-1 position ([#1189](https://github.com/neuml/txtai/issues/1189), [#1195](https://github.com/neuml/txtai/issues/1195)) [@St4r4x](https://github.com/St4r4x)
- Fix KeyError resolving a pooling method from a partial config ([#1192](https://github.com/neuml/txtai/issues/1192)) [@arose26](https://github.com/arose26)
- Fix WordVectors.index() silently dropping the checkpoint argument ([#1197](https://github.com/neuml/txtai/issues/1197), [#1198](https://github.com/neuml/txtai/issues/1198)) [@AmirF194](https://github.com/AmirF194)
- fix(ann): exclude deleted rows from quantized numpy search results ([#1201](https://github.com/neuml/txtai/issues/1201)) [@serhiizghama](https://github.com/serhiizghama)
- fix(scoring): keep count() accurate when an id is deleted more than once ([#1202](https://github.com/neuml/txtai/issues/1202)) [@sainikhiljuluri](https://github.com/sainikhiljuluri)
- Fix safetensors numpy/torch submodule imports ([#1204](https://github.com/neuml/txtai/issues/1204), [#1205](https://github.com/neuml/txtai/issues/1205)) [@Evhye38496](https://github.com/Evhye38496)
- Index zero and False values in the tabular pipeline ([#1207](https://github.com/neuml/txtai/issues/1207)) [@devYRPauli](https://github.com/devYRPauli)

Contributors (12)
--------------------------

[@AmirF194](https://github.com/AmirF194) [@Anai-Guo](https://github.com/Anai-Guo) [@arose26](https://github.com/arose26) [@Aryan-Pardeshi](https://github.com/Aryan-Pardeshi) [@devYRPauli](https://github.com/devYRPauli) [@Evhye38496](https://github.com/Evhye38496) [@FU-max-boop](https://github.com/FU-max-boop) [@LHMQ878](https://github.com/LHMQ878) [@morgan-coded](https://github.com/morgan-coded) [@sainikhiljuluri](https://github.com/sainikhiljuluri) [@serhiizghama](https://github.com/serhiizghama) [@St4r4x](https://github.com/St4r4x)

---

## [v9.12.0](https://github.com/neuml/txtai/releases/tag/v9.12.0) - 2026-07-30

**This release adds support for new ANN backends along with a bonanza of bug fixes from 7 new contributors!**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Feature request: Support zvec as vector backend ([#1040](https://github.com/neuml/txtai/issues/1040), [#1130](https://github.com/neuml/txtai/issues/1130)) [@morgan-coded](https://github.com/morgan-coded)
- Add milvus-lite embedded dense ANN backend ([#1149](https://github.com/neuml/txtai/issues/1149)) [@morgan-coded](https://github.com/morgan-coded)
- Allow disabling API routes ([#1165](https://github.com/neuml/txtai/issues/1165))

Improvements
--------------------------
- Add tokenbatch size to HFTrainer pipeline ([#1133](https://github.com/neuml/txtai/issues/1133))
- Only resolve transform functions when env variable set ([#1155](https://github.com/neuml/txtai/issues/1155))
- Ensure explain / batchexplain don't return numpy values ([#1157](https://github.com/neuml/txtai/issues/1157))
- Set minimum milvus-lite version ([#1162](https://github.com/neuml/txtai/issues/1162)) [@morgan-coded](https://github.com/morgan-coded)
- Add safeopen option for retrieve task ([#1166](https://github.com/neuml/txtai/issues/1166))

Bug Fixes
--------------------------
- Raise SQLError on unterminated bracket, function and similar clauses ([#1125](https://github.com/neuml/txtai/issues/1125)) [@Sanjays2402](https://github.com/Sanjays2402)
- Torch 2.13 introduced build errors ([#1134](https://github.com/neuml/txtai/issues/1134))
- Fix FileTask/UrlTask crash on non-string elements ([#1135](https://github.com/neuml/txtai/issues/1135)) [@chuenchen309](https://github.com/chuenchen309)
- Fix Graph.filter() crash on ids that don't exist in the graph ([#1137](https://github.com/neuml/txtai/issues/1137)) [@chuenchen309](https://github.com/chuenchen309)
- fix: Task.filteredrun crashes/corrupts output for single-action tasks with merge disabled ([#1138](https://github.com/neuml/txtai/issues/1138)) [@chuenchen309](https://github.com/chuenchen309)
- Fix Aggregate IndexError on a SQL query that matched nothing across shards ([#1139](https://github.com/neuml/txtai/issues/1139)) [@chuenchen309](https://github.com/chuenchen309)
- Fix HTMLToMarkdown crash on a meta description tag with no content attribute ([#1140](https://github.com/neuml/txtai/issues/1140)) [@chuenchen309](https://github.com/chuenchen309)
- Fix TemplateTask.match KeyError when a rule key is missing from element ([#1141](https://github.com/neuml/txtai/issues/1141)) [@chuenchen309](https://github.com/chuenchen309)
- Fix Terms KeyError on a query with no similar() clause ([#1142](https://github.com/neuml/txtai/issues/1142)) [@chuenchen309](https://github.com/chuenchen309)
- Fix Terms.search AttributeError on an empty terms index ([#1143](https://github.com/neuml/txtai/issues/1143)) [@chuenchen309](https://github.com/chuenchen309)
- Fix msgpack Accept header crashing streaming API endpoints ([#1144](https://github.com/neuml/txtai/issues/1144)) [@chuenchen309](https://github.com/chuenchen309)
- Fix console printing a traceback for a query with no results ([#1145](https://github.com/neuml/txtai/issues/1145)) [@chuenchen309](https://github.com/chuenchen309)
- Fix Cluster.shard TypeError on tuple documents and empty-string ids ([#1146](https://github.com/neuml/txtai/issues/1146)) [@chuenchen309](https://github.com/chuenchen309)
- Raise SQLError on empty select expressions and a dangling AS ([#1147](https://github.com/neuml/txtai/issues/1147)) [@chuenchen309](https://github.com/chuenchen309)
- Fix LIMIT bind-parameter crashing content SQL search ([#1148](https://github.com/neuml/txtai/issues/1148)) [@chuenchen309](https://github.com/chuenchen309)
- The authorization header doesn't work on Swagger UI ([#1150](https://github.com/neuml/txtai/issues/1150), [#1151](https://github.com/neuml/txtai/issues/1151)) [@link89](https://github.com/link89)
- Fix Segmentation dropping paragraph/section splits on CRLF line endings ([#1152](https://github.com/neuml/txtai/issues/1152)) [@lntutor](https://github.com/lntutor)
- Validate resolver target classes ([#1153](https://github.com/neuml/txtai/issues/1153))
- Fix IVFSparse returning unsorted sparse ANN search results ([#1154](https://github.com/neuml/txtai/issues/1154)) [@winklemad](https://github.com/winklemad)
- Fix build error with Milvus on Windows ([#1156](https://github.com/neuml/txtai/issues/1156))
- HNSW search crashes with RuntimeError when limit exceeds indexed element count ([#1158](https://github.com/neuml/txtai/issues/1158)) [@AmirF194](https://github.com/AmirF194)
- Fix HNSW search RuntimeError when limit exceeds indexed element count ([#1159](https://github.com/neuml/txtai/issues/1159)) [@AmirF194](https://github.com/AmirF194)
- Fix Scoring.delete() crashing on ids that were never indexed ([#1163](https://github.com/neuml/txtai/issues/1163)) [@AmirF194](https://github.com/AmirF194)

Contributors (7)
--------------------------

[@AmirF194](https://github.com/AmirF194) [@chuenchen309](https://github.com/chuenchen309) [@link89](https://github.com/link89) [@lntutor](https://github.com/lntutor) [@morgan-coded](https://github.com/morgan-coded) [@Sanjays2402](https://github.com/Sanjays2402) [@winklemad](https://github.com/winklemad)

---

## [v9.11.0](https://github.com/neuml/txtai/releases/tag/v9.11.0) - 2026-07-01

**This release adds support for the turbovec ANN backend and LiteParse text extraction**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add turbovec an ANN backend ([#1109](https://github.com/neuml/txtai/issues/1109))
- Add text extraction with LiteParse ([#1118](https://github.com/neuml/txtai/issues/1118))

Improvements
--------------------------
- Migrate from ggml-py to ggml-python ([#1105](https://github.com/neuml/txtai/issues/1105))
- Revert noisy logging workaround when fixed upstream ([#1106](https://github.com/neuml/txtai/issues/1106))
- Add reindex parameter for API ([#1111](https://github.com/neuml/txtai/issues/1111))
- Use gliner fork to relax transformers version caps ([#1112](https://github.com/neuml/txtai/issues/1112))
- Remove find from the default list of bash tools ([#1113](https://github.com/neuml/txtai/issues/1113))
- Support multiple Dense layers for Late Interaction Pooling ([#1117](https://github.com/neuml/txtai/issues/1117))
- Limit tabular pipeline to local CSV files ([#1119](https://github.com/neuml/txtai/issues/1119))
- Update commonprefix to commonpath ([#1120](https://github.com/neuml/txtai/issues/1120))

Bug Fixes
--------------------------
- fix(tokenizer): respect lowercase=False in ngramtokenize ([#1114](https://github.com/neuml/txtai/issues/1114), thank you [@JSap0914](https://github.com/JSap0914))
- FastAPI 0.137+ modified how routers work ([#1115](https://github.com/neuml/txtai/issues/1115))

Contributors (1)
--------------------------

[@JSap0914](https://github.com/JSap0914)

---

## [v9.10.0](https://github.com/neuml/txtai/releases/tag/v9.10.0) - 2026-06-04

**This release adds LiteRT vector support and Knowledge Distillation training**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add support for LiteRT vectors ([#1097](https://github.com/neuml/txtai/issues/1097))
- Add URLRetrieve pipeline ([#1100](https://github.com/neuml/txtai/issues/1100))
- Add a Knowledge Distillation Trainer ([#1103](https://github.com/neuml/txtai/issues/1103))
- Add a Progressive Distillation Example Notebook ([#1104](https://github.com/neuml/txtai/issues/1104))

Improvements
--------------------------
- Reduce noisy logging messages with Transformers v5 ([#1102](https://github.com/neuml/txtai/issues/1102))

---

## [v9.9.0](https://github.com/neuml/txtai/releases/tag/v9.9.0) - 2026-05-12

**This release adds a zero dependency minimal install, LiteRT and Transformers v5 support**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Zero dependency minimal install ([#1089](https://github.com/neuml/txtai/issues/1089), [#1090](https://github.com/neuml/txtai/issues/1090), [#1091](https://github.com/neuml/txtai/issues/1091), [#1092](https://github.com/neuml/txtai/issues/1092), [#1093](https://github.com/neuml/txtai/issues/1093), [#1094](https://github.com/neuml/txtai/issues/1094))
- Transformers v5 Support ([#1083](https://github.com/neuml/txtai/issues/1083), [#1084](https://github.com/neuml/txtai/issues/1084), [#1085](https://github.com/neuml/txtai/issues/1085), [#1086](https://github.com/neuml/txtai/issues/1086), [#1087](https://github.com/neuml/txtai/issues/1087), [#1088](https://github.com/neuml/txtai/issues/1088))
- Add LiteRT-LM LLM ([#1095](https://github.com/neuml/txtai/issues/1095))

---

## [v9.8.0](https://github.com/neuml/txtai/releases/tag/v9.8.0) - 2026-04-29

**This release is primarily a bug fix, security and compatibility release.**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add support for last token pooling ([#1072](https://github.com/neuml/txtai/issues/1072))
- Add support for streaming Labels pipeline ([#1075](https://github.com/neuml/txtai/issues/1075))
- Add safeopen parameter for Textractor ([#1077](https://github.com/neuml/txtai/issues/1077))

Improvements
--------------------------
- Support Authorization tokens with MCP endpoints ([#899](https://github.com/neuml/txtai/issues/899))
- Update embeddings documentation to mention loading ONNX vector models ([#1071](https://github.com/neuml/txtai/issues/1071))
- Performance Improvement: Use JOIN when JSON fields being used ([#1078](https://github.com/neuml/txtai/issues/1078))
- Limit template scope with Agents ([#1080](https://github.com/neuml/txtai/issues/1080))

Bug Fixes
--------------------------
- Security issue with LiteLLM ([#1065](https://github.com/neuml/txtai/issues/1065))
- Issue with latest version of llama-cpp-python ([#1066](https://github.com/neuml/txtai/issues/1066))
- Issue with latest version of Model2Vec ([#1067](https://github.com/neuml/txtai/issues/1067))
- UnsupportedProtocol: Request URL is missing an 'http://' or 'https://' protocol ([#1073](https://github.com/neuml/txtai/issues/1073))

---

## [v9.7.0](https://github.com/neuml/txtai/releases/tag/v9.7.0) - 2026-03-20

**This release adds the new TxtAI Coding Agent Toolkit**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add coding agent toolkit ([#1054](https://github.com/neuml/txtai/issues/1054), [#1055](https://github.com/neuml/txtai/issues/1055), [#1056](https://github.com/neuml/txtai/issues/1056), [#1057](https://github.com/neuml/txtai/issues/1057), [#1058](https://github.com/neuml/txtai/issues/1058), [#1059](https://github.com/neuml/txtai/issues/1059), [#1060](https://github.com/neuml/txtai/issues/1060), [#1061](https://github.com/neuml/txtai/issues/1061))
- Add agent tools example notebook ([#1062](https://github.com/neuml/txtai/issues/1062))

Improvements
--------------------------
- Apply sigmoid to fused BB25 scores ([#1053](https://github.com/neuml/txtai/issues/1053))

Bug Fixes
--------------------------
- Fix translation chunk concatenation when showmodels is enabled ([#1052](https://github.com/neuml/txtai/issues/1052) Thank you [@jnMetaCode](https://github.com/jnMetaCode)!)

Contributors (1)
--------------------------

[@jnMetaCode](https://github.com/jnMetaCode)

---

## [v9.6.0](https://github.com/neuml/txtai/releases/tag/v9.6.0) - 2026-02-25

**This release adds many great new Embeddings database features: BB25 normalization, ngram tokenization, database expression indexes and conditional JSON data storage**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add Bayesian normalization "bb25" method for keyword scoring ([#1023](https://github.com/neuml/txtai/issues/1023), [#1037](https://github.com/neuml/txtai/issues/1037), Thank you [@sigridjineth](https://github.com/sigridjineth))
- Add BB25 normalization for sparse encoders ([#1042](https://github.com/neuml/txtai/issues/1042), [#1046](https://github.com/neuml/txtai/issues/1046) Thank you [@jaepil](https://github.com/jaepil))
- Add log-odds conjunction fusion for BB25 hybrid search ([#1041](https://github.com/neuml/txtai/issues/1041) Thank you [@jaepil](https://github.com/jaepil))
- Add keyword ngram tokenizer ([#1017](https://github.com/neuml/txtai/issues/1017), [#1038](https://github.com/neuml/txtai/issues/1038))
- Add support for custom SQL functions with DuckDB ([#1047](https://github.com/neuml/txtai/issues/1047))
- Add deterministic setting to database functions ([#1048](https://github.com/neuml/txtai/issues/1048))
- Add ability to index database expressions ([#1049](https://github.com/neuml/txtai/issues/1049))
- Add store field to columns configuration ([#1050](https://github.com/neuml/txtai/issues/1050))

Improvements
--------------------------
- Cache Agent Template ([#1051](https://github.com/neuml/txtai/issues/1051) Thank you [@HemantSudarshan](https://github.com/HemantSudarshan))

Bug Fixes
--------------------------
- Fix: escape single quotes in dynamic column names ([#1026](https://github.com/neuml/txtai/issues/1026) Thank you [@RinZ27](https://github.com/RinZ27))
- Fix: cursor error with multithreaded keyword search ([#1039](https://github.com/neuml/txtai/issues/1039))

Contributors (4)
--------------------------

[@HemantSudarshan](https://github.com/HemantSudarshan) [@jaepil](https://github.com/jaepil) [@RinZ27](https://github.com/RinZ27) [@sigridjineth](https://github.com/sigridjineth)

---

## [v9.5.0](https://github.com/neuml/txtai/releases/tag/v9.5.0) - 2026-02-12

**TxtAI got skills! This release adds a lot of great new agent capabilities: agents.md, skill.md and memory**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add support for agents.md ([#1014](https://github.com/neuml/txtai/issues/1014))
- Add support for skill.md ([#1015](https://github.com/neuml/txtai/issues/1015))
- Add support for Agent memory ([#1016](https://github.com/neuml/txtai/issues/1016))
- Add ability to store agent memory by session ([#1025](https://github.com/neuml/txtai/issues/1025))
- Add example demonstrating how to use agents.md files ([#1018](https://github.com/neuml/txtai/issues/1018))
- Add example demonstrating how to use skill.md files ([#1019](https://github.com/neuml/txtai/issues/1019))

Improvements
--------------------------
- Pad to multiples of 8 for both fp16 and bf16 ([#1020](https://github.com/neuml/txtai/issues/1020))
- Add input merging modes for language modeling training ([#1021](https://github.com/neuml/txtai/issues/1021))

Bug Fixes
--------------------------
- Fix issue with latest version of FastAPI ([#1022](https://github.com/neuml/txtai/issues/1022))

---

## [v9.4.1](https://github.com/neuml/txtai/releases/tag/v9.4.1) - 2026-01-23

This release adds the following new features, improvements and bug fixes.

_Note that the Docker build will not be updated since it installs all packages by default;_

Bug Fixes
--------------------------
- httpx import at module level causes ModuleNotFoundError for Embeddings-only usage ([#1012](https://github.com/neuml/txtai/issues/1012))
- Add minimal build workflow ([#1013](https://github.com/neuml/txtai/issues/1013))

---

## [v9.4.0](https://github.com/neuml/txtai/releases/tag/v9.4.0) - 2026-01-21

**Adds OpenCode integration, improved instruction prompts support for vectors, additional keyword tokenization methods and more**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add OpenCode LLM ([#1010](https://github.com/neuml/txtai/issues/1010))
- Add additional tokenization methods for keyword search ([#1006](https://github.com/neuml/txtai/issues/1006))
- Add example notebook covering OpenCode LLM ([#1011](https://github.com/neuml/txtai/issues/1011))
- Add example notebook showing how to finetune LLMs ([#1008](https://github.com/neuml/txtai/issues/1008))

Improvements
--------------------------
- Add addobject to API endpoints ([#959](https://github.com/neuml/txtai/issues/959))
- Load instruction prompts for Sentence Transformers models ([#1004](https://github.com/neuml/txtai/issues/1004))

Bug Fixes
--------------------------
- Add KMP_DUPLICATE_OK workaround for Faiss OMP: Error 15 ([#1009](https://github.com/neuml/txtai/issues/1009))
- Fix Baseball Sample Application ([#1003](https://github.com/neuml/txtai/issues/1003))

---

## [v9.3.0](https://github.com/neuml/txtai/releases/tag/v9.3.0) - 2025-12-22

**Expands RAG to any function, new quickstart examples and many improvements**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add support for any callable search function in RAG pipeline ([#1000](https://github.com/neuml/txtai/issues/1000))
- Add notebook covering any search method with the RAG Pipeline ([#1002](https://github.com/neuml/txtai/issues/1002))
- Add RAG Quickstart Example ([#991](https://github.com/neuml/txtai/issues/991))
- Add Agent Quickstart Example ([#992](https://github.com/neuml/txtai/issues/992))
- Add Workflow Quickstart Example ([#996](https://github.com/neuml/txtai/issues/996))

Improvements
--------------------------
- Upgrade GLiNER ([#988](https://github.com/neuml/txtai/issues/988))
- Add Textractor as top level import ([#989](https://github.com/neuml/txtai/issues/989))
- Add support for wildcards in scoring term search ([#990](https://github.com/neuml/txtai/issues/990))
- Update documentation to use more current LLMs ([#995](https://github.com/neuml/txtai/issues/995))
- Update deprecated transformers torch_dtype parameter ([#997](https://github.com/neuml/txtai/issues/997))
- Add new LLM default parameters ([#998](https://github.com/neuml/txtai/issues/998))
- Update default LLM model ([#999](https://github.com/neuml/txtai/issues/999))
- Modernize example notebooks ([#1001](https://github.com/neuml/txtai/issues/1001))

Bug Fixes
--------------------------
- model_id is not properly passed with current version of smolagents ([#993](https://github.com/neuml/txtai/issues/993))
- args and kwargs should be ignored when inspecting function parameters in agents ([#994](https://github.com/neuml/txtai/issues/994))

---

## [v9.2.0](https://github.com/neuml/txtai/releases/tag/v9.2.0) - 2025-11-21

**This release is primarily a bug fix and compatibility release.**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add tuples option to Segmentation pipeline ([#979](https://github.com/neuml/txtai/issues/979))
- Add stripthink parameter to LLM API endpoint ([#980](https://github.com/neuml/txtai/issues/980))
- Support stripthink in streaming LLM responses ([#981](https://github.com/neuml/txtai/issues/981))

Improvements
--------------------------
- Update deprecated parameter for HFTrainer ([#978](https://github.com/neuml/txtai/issues/978))
- Update llama.cpp vectors to support default length and batch parameters ([#983](https://github.com/neuml/txtai/issues/983))

Bug Fixes
--------------------------
- Limit GLiNER to ignore latest release ([#984](https://github.com/neuml/txtai/issues/984))
- Fix compatibility with latest version of smolagents ([#985](https://github.com/neuml/txtai/issues/985))
- Fix compatibility with latest version of Faiss ([#986](https://github.com/neuml/txtai/issues/986), [#987](https://github.com/neuml/txtai/issues/987))

---

## [v9.1.0](https://github.com/neuml/txtai/releases/tag/v9.1.0) - 2025-11-04

**This release focuses on vector "un-databases" - store vectors with NumPy, Torch and even GGUF from llama.cpp!**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add GGML ANN ([#975](https://github.com/neuml/txtai/issues/975))
- Add quantization support to Torch ANN ([#971](https://github.com/neuml/txtai/issues/971))
- Add support for Safetensors storage to NumPy/Torch ANN backend ([#969](https://github.com/neuml/txtai/issues/969))
- Add example notebook demonstrating how to access low level vector APIs ([#973](https://github.com/neuml/txtai/issues/973))
- Add GraphRAG example notebook with wikipedia and gpt-oss ([#967](https://github.com/neuml/txtai/issues/967))

Improvements
--------------------------
- Update LLM stripthink parameter to support gpt-oss patterns ([#966](https://github.com/neuml/txtai/issues/966))
- Pin mcpadapt==0.1.16 until upstream issue resolved ([#970](https://github.com/neuml/txtai/issues/970))

Bug Fixes
--------------------------
- Not possible to load a False ANN setting ([#976](https://github.com/neuml/txtai/issues/976))

---

## [v9.0.1](https://github.com/neuml/txtai/releases/tag/v9.0.1) - 2025-09-15

This release adds the following new features, improvements and bug fixes.

Bug Fixes
--------------------------
- Update build script for macOS builds ([#964](https://github.com/neuml/txtai/issues/964))
- Additional checks for tar file extraction ([#965](https://github.com/neuml/txtai/issues/965))

---

## [v9.0.0](https://github.com/neuml/txtai/releases/tag/v9.0.0) - 2025-08-28

### 🎉 We're excited to announce the release of txtai 9.0 🎉

_If you like txtai, please remember to give it a ⭐!_ 

9.0 adds first class support for sparse vector models (i.e. SPLADE), late interaction models (i.e. ColBERT), fixed dimensional encoding (i.e. MUVERA) and reranking pipelines.

There are also plenty of improvements and bug fixes!

New Features
--------------------------
- Add sparse vector scoring ([#924](https://github.com/neuml/txtai/issues/924))
- Add IVFFlat indexing for sparse vectors ([#929](https://github.com/neuml/txtai/issues/929))
- Add pgsparse scoring ([#930](https://github.com/neuml/txtai/issues/930))
- Add support for Inference-Free Splade ([#934](https://github.com/neuml/txtai/issues/934))
- Add support for late interaction models ([#945](https://github.com/neuml/txtai/issues/945), [#954](https://github.com/neuml/txtai/issues/954))
- Add ability to merge late interaction vectors into fixed dimensional MUVERA vectors ([#952](https://github.com/neuml/txtai/issues/952))
- Add Reranker pipeline ([#960](https://github.com/neuml/txtai/issues/960))
- Add what's new in txtai 9.0 notebook ([#956](https://github.com/neuml/txtai/issues/956))
- Add example notebook for Medical RAG Research with txtai ([#921](https://github.com/neuml/txtai/issues/921))

Improvements
--------------------------
- Add parameter to strip thinking tags from LLM outputs ([#920](https://github.com/neuml/txtai/issues/920))
- Update default Embeddings parameters ([#925](https://github.com/neuml/txtai/issues/925))
- Update sentence transformers pool call to use v5.0 features ([#927](https://github.com/neuml/txtai/issues/927))
- Improve hybrid scoring algorithm ([#931](https://github.com/neuml/txtai/issues/931))
- Pass kwargs to msgpack serializer ([#932](https://github.com/neuml/txtai/issues/932))
- Refactor ANN and Vectors packages into sparse + dense ([#935](https://github.com/neuml/txtai/issues/935))
- Refactor dense-only calls to accept sparse data ([#936](https://github.com/neuml/txtai/issues/936))
- Add checkpoint recovery to scoring and subindexes ([#937](https://github.com/neuml/txtai/issues/937))
- Modify pgvector ann index to build after data load ([#938](https://github.com/neuml/txtai/issues/938))
- Limit pgsparse input vectors to 1000 non-zero elements ([#939](https://github.com/neuml/txtai/issues/939))
- Change default sparse vector model ([#940](https://github.com/neuml/txtai/issues/940))
- Require sparse keyword/vector scores to be greater than 0 ([#941](https://github.com/neuml/txtai/issues/941))
- IVFSparse Improvements ([#943](https://github.com/neuml/txtai/issues/943))
- Change sparse vector normalization logic ([#946](https://github.com/neuml/txtai/issues/946))
- Change default behavior for pickle serialization ([#949](https://github.com/neuml/txtai/issues/949))
- Update similarity pipeline to support late interaction models ([#953](https://github.com/neuml/txtai/issues/953))
- Update benchmark scripts to support Similarity pipeline ([#955](https://github.com/neuml/txtai/issues/955))
- Update benchmarks script to support similarity and reranking pipelines ([#961](https://github.com/neuml/txtai/issues/961))

Bug Fixes
--------------------------
- Remove onnxxmltools workaround ([#916](https://github.com/neuml/txtai/issues/916))
- Textractor extracting text twice in versions >8.5.0 ([#919](https://github.com/neuml/txtai/issues/919))
- Update test to workaround HF Hub HTTP 429 issues ([#926](https://github.com/neuml/txtai/issues/926))
- Workaround issue with latest version of llama-cpp-python ([#928](https://github.com/neuml/txtai/issues/928))
- Ensure scores returned from scoring module are floats and not NumPy values ([#933](https://github.com/neuml/txtai/issues/933))
- Modify LiteLLM path detection logic ([#947](https://github.com/neuml/txtai/issues/947))
- Add build script workaround for LiteLLM issue ([#957](https://github.com/neuml/txtai/issues/957))
- Workaround build issue with latest version of Chonkie ([#962](https://github.com/neuml/txtai/issues/962))
- Update tests with exponential http backoff to work around constant HF Hub 429 errors ([#963](https://github.com/neuml/txtai/issues/963))

---

## [v8.6.0](https://github.com/neuml/txtai/releases/tag/v8.6.0) - 2025-06-10

**This release fixes a number of integration issues with downstream libraries and other performance improvements.**

See below for full details on the new features, improvements and bug fixes.

Improvements
--------------------------
- Handling truncation for the Similarity pipeline ([#882](https://github.com/neuml/txtai/issues/882))
- Update tagline to the all-in-one AI framework ([#901](https://github.com/neuml/txtai/issues/901))

Bug Fixes
--------------------------
- Encoding issue with latest version of LiteLLM ([#902](https://github.com/neuml/txtai/issues/902))
- Fix bug with latest version of smolagents ([#906](https://github.com/neuml/txtai/issues/906))
- Import error with latest version of onnx ([#907](https://github.com/neuml/txtai/issues/907))
- Upcoming breaking GrandCypher API change ([#909](https://github.com/neuml/txtai/issues/909))
- Max Length parameter is ignored in LLM and Summary pipelines with latest version of Transformers ([#912](https://github.com/neuml/txtai/issues/912))
- Fix issue with latest version of smolagents ([#913](https://github.com/neuml/txtai/issues/913))

---

## [v8.5.0](https://github.com/neuml/txtai/releases/tag/v8.5.0) - 2025-04-14

**This release migrates from Transformers Agents to smolagents, adds Model Context Protocol (MCP) support and now requires Python 3.10+**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Migrate to smolagents ([#890](https://github.com/neuml/txtai/issues/890))
- Add Model Context Protocol (MCP) Support ([#892](https://github.com/neuml/txtai/issues/892))
- Add support for MCP servers to Agent Framework ([#898](https://github.com/neuml/txtai/issues/898))
- Require Python 3.10 ([#897](https://github.com/neuml/txtai/issues/897))

Improvements
--------------------------
- Lazy load list of translation models ([#896](https://github.com/neuml/txtai/issues/896))

Bug Fixes
--------------------------
- Fix issue with MessageRole Enums and LLM pipeline ([#888](https://github.com/neuml/txtai/issues/888))
- Transformers 4.50 modified cached_file behavior ([#889](https://github.com/neuml/txtai/issues/889))
- Add test vision model compatible with Transformers 4.50 ([#891](https://github.com/neuml/txtai/issues/891))
- Fix bug introduced with Pillow 11.2 ([#895](https://github.com/neuml/txtai/issues/895))

---

## [v8.4.0](https://github.com/neuml/txtai/releases/tag/v8.4.0) - 2025-03-11

**This release adds support for vision LLMs, graph vector search, embeddings checkpoints, observability and an OpenAI-compatible API**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add support for vision models to HF LLM pipeline ([#884](https://github.com/neuml/txtai/issues/884))
- Add similar query clause to graph queries ([#875](https://github.com/neuml/txtai/issues/875))
- Feature Request: Embeddings index checkpointing ([#695](https://github.com/neuml/txtai/issues/695))
- Feature Request: Enhance observability and tracing capabilities ([#869](https://github.com/neuml/txtai/issues/869))
- Add OpenAI API compatible endpoint to API ([#883](https://github.com/neuml/txtai/issues/883))
- Add example notebook showing how to use OpenAI compatible API ([#887](https://github.com/neuml/txtai/issues/887))
- Add texttospeech pipeline to API ([#552](https://github.com/neuml/txtai/issues/552))
- Add upload endpoint to API ([#659](https://github.com/neuml/txtai/issues/659))

Improvements
--------------------------
- Add encoding parameter to TextToSpeech pipeline ([#885](https://github.com/neuml/txtai/issues/885))
- Add support for input streams to Transcription pipeline ([#886](https://github.com/neuml/txtai/issues/886))

Bug Fixes
--------------------------
- Fix bug with latest version of Transformers and model registry ([#878](https://github.com/neuml/txtai/issues/878))

---

## [v8.3.1](https://github.com/neuml/txtai/releases/tag/v8.3.1) - 2025-02-12

This release adds the following new features, improvements and bug fixes.

Bug Fixes
--------------------------
- Ensure staticvectors is installed before calling method ([#876](https://github.com/neuml/txtai/issues/876))

---

## [v8.3.0](https://github.com/neuml/txtai/releases/tag/v8.3.0) - 2025-02-11

**This release adds support for GLiNER, Chonkie, Kokoro TTS and Static Vectors**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add support for GLiNER models ([#862](https://github.com/neuml/txtai/issues/862)) Thank you [@urchade](https://github.com/urchade)
- Add semantic chunking pipeline ([#812](https://github.com/neuml/txtai/issues/812)) Thank you [@bhavnicksm](https://github.com/bhavnicksm)
- Add Kokoro TTS support to TextToSpeech pipeline ([#854](https://github.com/neuml/txtai/issues/854)) Thank you [@hexgrad](https://github.com/hexgrad)
- Add staticvectors inference ([#859](https://github.com/neuml/txtai/issues/859))
- Add example notebook for Entity Extraction with GLiNER ([#873](https://github.com/neuml/txtai/issues/873))
- Add example notebook for RAG Chunking ([#874](https://github.com/neuml/txtai/issues/874))
- Add notebook that analyzes NeuML LinkedIn posts ([#851](https://github.com/neuml/txtai/issues/851))

Improvements
--------------------------
- Add new methods for audio signal processing ([#855](https://github.com/neuml/txtai/issues/855))
- Remove fasttext dependency ([#857](https://github.com/neuml/txtai/issues/857))
- Remove WordVectors.build method ([#858](https://github.com/neuml/txtai/issues/858))
- Detect graph queries and route to graph index ([#865](https://github.com/neuml/txtai/issues/865))
- Replace python-louvain library with networkx equivalent ([#867](https://github.com/neuml/txtai/issues/867))
- Word vector model improvements ([#868](https://github.com/neuml/txtai/issues/868))
- Improve parsing of table text in HTML to Markdown pipeline ([#872](https://github.com/neuml/txtai/issues/872))

Bug Fixes
--------------------------
- Update build script to workaround breaking change with latest version of Transformers and Python 3.9 ([#852](https://github.com/neuml/txtai/issues/852))
- Incorrect Endpoint Description in Swagger UI (FastAPI) ([#860](https://github.com/neuml/txtai/issues/860))
- Handle empty token list with word vectorization ([#861](https://github.com/neuml/txtai/issues/861))

Contributors (3)
--------------------------

[@bhavnicksm](https://github.com/bhavnicksm) [@hexgrad](https://github.com/hexgrad) [@urchade](https://github.com/urchade)

---

## [v8.2.0](https://github.com/neuml/txtai/releases/tag/v8.2.0) - 2025-01-09

**This release simplifies LLM chat messages, adds attribute filtering to Graph RAG and enables multi-cpu/gpu vector encoding**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add defaultrole to LLM pipeline ([#841](https://github.com/neuml/txtai/issues/841))
- Feature Request: Graph RAG - Add extra attributes ([#684](https://github.com/neuml/txtai/issues/684))
- Support graph=True in embeddings config ([#848](https://github.com/neuml/txtai/issues/848))
- Support pulling attribute data in graph.scan ([#849](https://github.com/neuml/txtai/issues/849))
- Encoding using multiple-GPUs ([#541](https://github.com/neuml/txtai/issues/541))
- Add vectors argument to Model2Vec vectors ([#846](https://github.com/neuml/txtai/issues/846))
- Enhanced Docs: LLM Embedding Examples ([#843](https://github.com/neuml/txtai/issues/843), [#844](https://github.com/neuml/txtai/issues/844)) Thank you [@igorlima](https://github.com/igorlima)!

Improvements
--------------------------
- Pin build script to pillow==10.4.0 ([#800](https://github.com/neuml/txtai/issues/800))
- Ensure generated datetimes are in UTC ([#840](https://github.com/neuml/txtai/issues/840))
- Update RAG notebooks to add clarifying notes on LLM inference ([#847](https://github.com/neuml/txtai/issues/847))

Contributors (1)
--------------------------

[@igorlima](https://github.com/igorlima)

---

## [v8.1.0](https://github.com/neuml/txtai/releases/tag/v8.1.0) - 2024-12-10

**This release adds Docling integration, Embeddings context managers and significant database component enhancements**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add text extraction with Docling ([#814](https://github.com/neuml/txtai/issues/814))
- Add Embeddings context manager ([#832](https://github.com/neuml/txtai/issues/832))
- Add support for halfvec and bit vector types with PGVector ANN ([#839](https://github.com/neuml/txtai/issues/839))
- Persist embeddings components to specified schema ([#829](https://github.com/neuml/txtai/issues/829))
- Add example notebook that analyzes the Hugging Face Posts dataset ([#817](https://github.com/neuml/txtai/issues/817))
- Add an example notebook for autonomous agents ([#820](https://github.com/neuml/txtai/issues/820))

Improvements
--------------------------
- Cloud storage improvements ([#821](https://github.com/neuml/txtai/issues/821))
- Autodetect Model2Vec model paths ([#822](https://github.com/neuml/txtai/issues/822))
- Add parameter to disable text cleaning in Segmentation pipeline ([#823](https://github.com/neuml/txtai/issues/823))
- Refactor vectors package ([#826](https://github.com/neuml/txtai/issues/826))
- Refactor Textractor pipeline into multiple pipelines ([#828](https://github.com/neuml/txtai/issues/828))
- RDBMS graph.delete tests and upgrade graph dependency ([#837](https://github.com/neuml/txtai/issues/837))
- Bound ANN hamming scores between 0.0 and 1.0 ([#838](https://github.com/neuml/txtai/issues/838))

Bug Fixes
--------------------------
- Fix error with inferring function parameters in agents ([#816](https://github.com/neuml/txtai/issues/816))
- Add programmatic workaround for Faiss + macOS ([#818](https://github.com/neuml/txtai/issues/818)) Thank you [@yukiman76](https://github.com/yukiman76)!
- docs: update 49_External_database_integration.ipynb ([#819](https://github.com/neuml/txtai/issues/819)) Thank you [@eltociear](https://github.com/eltociear)!
- Fix memory issue with llama.cpp LLM pipeline ([#824](https://github.com/neuml/txtai/issues/824))
- Fix issue with calling cached_file for local directories ([#825](https://github.com/neuml/txtai/issues/825))
- Fix resource issues with embeddings indexing components backed by databases ([#831](https://github.com/neuml/txtai/issues/831))
- Fix bug with NetworkX.hasedge method ([#834](https://github.com/neuml/txtai/issues/834))

Contributors (2)
--------------------------

[@eltociear](https://github.com/eltociear) [@yukiman76](https://github.com/yukiman76)

---

## [v8.0.0](https://github.com/neuml/txtai/releases/tag/v8.0.0) - 2024-11-18

### 🎉 We're excited to announce the release of txtai 8.0 🎉

_If you like txtai, please remember to give it a ⭐!_ 

8.0 introduces agents. Agents automatically create workflows to answer multi-faceted user requests. Agents iteratively prompt and/or interface with tools to step through a process and ultimately come to an answer for a request. 

This release also adds support for Model2Vec vectorization. See below for more.

New Features
--------------------------
- Add txtai agents 🚀 ([#804](https://github.com/neuml/txtai/issues/804))
- Add agents package to txtai ([#808](https://github.com/neuml/txtai/issues/808))
- Add documentation for txtai agents ([#809](https://github.com/neuml/txtai/issues/809))
- Add agents to Application and API interfaces ([#810](https://github.com/neuml/txtai/issues/810))
- Add what's new in txtai 8.0 notebook ([#811](https://github.com/neuml/txtai/issues/811))
- Add model2vec vectorization ([#801](https://github.com/neuml/txtai/issues/801))

Improvements
--------------------------
- Update BASE_IMAGE in Dockerfile ([#799](https://github.com/neuml/txtai/issues/799))
- Cleanup vectors package ([#802](https://github.com/neuml/txtai/issues/802))
- Build script improvements ([#805](https://github.com/neuml/txtai/issues/805))

Bug Fixes
--------------------------
- ImportError: cannot import name 'DuckDuckGoSearchTool' from 'transformers.agents' ([#807](https://github.com/neuml/txtai/issues/807))

---

## [v7.5.1](https://github.com/neuml/txtai/releases/tag/v7.5.1) - 2024-10-25

This release adds the following new features, improvements and bug fixes.

Bug Fixes
--------------------------
- Update translation pipeline to use hf_hub_download for language detection ([#803](https://github.com/neuml/txtai/issues/803))

---

## [v7.5.0](https://github.com/neuml/txtai/releases/tag/v7.5.0) - 2024-10-14

**This release adds Speech to Speech RAG, new TTS models and Generative Audio features**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add Speech to Speech example notebook ([#789](https://github.com/neuml/txtai/issues/789))
- Add streaming speech generation ([#784](https://github.com/neuml/txtai/issues/784))
- Add a microphone pipeline ([#785](https://github.com/neuml/txtai/issues/785))
- Add an audio playback pipeline ([#786](https://github.com/neuml/txtai/issues/786))
- Add Text to Audio pipeline ([#792](https://github.com/neuml/txtai/issues/792))
- Add support for SpeechT5 ONNX exports with Text to Speech pipeline ([#793](https://github.com/neuml/txtai/issues/793))
- Add audio signal processing and mixing methods ([#795](https://github.com/neuml/txtai/issues/795))
- Add Generative Audio example notebook ([#798](https://github.com/neuml/txtai/issues/798))
- Add example notebook covering open data access ([#782](https://github.com/neuml/txtai/issues/782))

Improvements
--------------------------
- Issue with Language Specific Transcription Using txtai and Whisper ([#593](https://github.com/neuml/txtai/issues/593))
- Update TextToSpeech pipeline to support speaker parameter ([#787](https://github.com/neuml/txtai/issues/787))
- Update Text to Speech Generation Notebook ([#790](https://github.com/neuml/txtai/issues/790))
- Update hf_hub_download methods to use cached_file ([#794](https://github.com/neuml/txtai/issues/794))
- Require Python >= 3.9 ([#796](https://github.com/neuml/txtai/issues/796))
- Upgrade pylint and black ([#797](https://github.com/neuml/txtai/issues/797))

---

## [v7.4.0](https://github.com/neuml/txtai/releases/tag/v7.4.0) - 2024-09-05

**This release adds the SQLite ANN, new text extraction features and a programming language neutral embeddings index format**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add SQLite ANN ([#780](https://github.com/neuml/txtai/issues/780))
- Enhance markdown support for Textractor ([#758](https://github.com/neuml/txtai/issues/758))
- Update txtai index format to remove Python-specific serialization ([#769](https://github.com/neuml/txtai/issues/769))
- Add new functionality to RAG application ([#753](https://github.com/neuml/txtai/issues/753))
- Add bm25s library to benchmarks ([#757](https://github.com/neuml/txtai/issues/757)) Thank you [@a0346f102085fe9f](https://github.com/a0346f102085fe9f)!
- Add serialization package for handling supported data serialization methods ([#770](https://github.com/neuml/txtai/issues/770))
- Add MessagePack serialization as a top level dependency ([#771](https://github.com/neuml/txtai/issues/771))

Improvements
--------------------------
- Support `<pre>` blocks with Textractor ([#749](https://github.com/neuml/txtai/issues/749)) 
- Update HF LLM to reduce noisy warnings ([#752](https://github.com/neuml/txtai/issues/752))
- Update NLTK model downloads ([#760](https://github.com/neuml/txtai/issues/760))
- Refactor benchmarks script ([#761](https://github.com/neuml/txtai/issues/761))
- Update documentation to use base imports ([#765](https://github.com/neuml/txtai/issues/765))
- Update examples to use RAG pipeline instead of Extractor when paired with LLMs ([#766](https://github.com/neuml/txtai/issues/766))
- Modify NumPy and Torch ANN components to use np.load/np.save ([#772](https://github.com/neuml/txtai/issues/772))
- Persist Embeddings index ids (only used when content storage is disabled) with MessagePack ([#773](https://github.com/neuml/txtai/issues/773))
- Persist Reducer component with skops library ([#774](https://github.com/neuml/txtai/issues/774))
- Persist NetworkX graph component with MessagePack ([#775](https://github.com/neuml/txtai/issues/775))
- Persist Scoring component metadata with MessagePack ([#776](https://github.com/neuml/txtai/issues/776))
- Modify vector transforms to load/save data using np.load/np.save ([#777](https://github.com/neuml/txtai/issues/777))
- Refactor embeddings configuration into separate component ([#778](https://github.com/neuml/txtai/issues/778))
- Document txtai index format ([#779](https://github.com/neuml/txtai/issues/779))

Bug Fixes
--------------------------
- Translation: AttributeError: 'ModelInfo' object has no attribute 'modelId' ([#750](https://github.com/neuml/txtai/issues/750))
- Change RAGTask to RagTask ([#763](https://github.com/neuml/txtai/issues/763))
- Notebook 42 error ([#768](https://github.com/neuml/txtai/issues/768))

Contributors (1)
--------------------------

[@a0346f102085fe9f](https://github.com/a0346f102085fe9f)

---

## [v7.3.0](https://github.com/neuml/txtai/releases/tag/v7.3.0) - 2024-07-15

**This release adds a new RAG front-end application template, streaming LLM and streaming RAG support along with significant text extraction improvements**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add support for streaming LLM generation ([#680](https://github.com/neuml/txtai/issues/680))
- Add RAG API endpoint ([#735](https://github.com/neuml/txtai/issues/735))
- Add RAG deepdive notebook ([#737](https://github.com/neuml/txtai/issues/737))
- Add RAG example application ([#743](https://github.com/neuml/txtai/issues/743))

Improvements
--------------------------
- Improve textractor pipeline ([#748](https://github.com/neuml/txtai/issues/748))
- Can't specify embedding model via API? ([#632](https://github.com/neuml/txtai/issues/632))
- Configuration documentation update request ([#705](https://github.com/neuml/txtai/issues/705))
- RAG alias for Extractor ([#732](https://github.com/neuml/txtai/issues/732))
- Rename Extractor pipeline to RAG ([#736](https://github.com/neuml/txtai/issues/736))
- Support max_seq_length parameter with model pooling ([#746](https://github.com/neuml/txtai/issues/746))

Bug Fixes
--------------------------
- Fix issue with max tokens for llama.cpp components ([#733](https://github.com/neuml/txtai/issues/733))
- Fix issue with loading non-transformer LLM models in Extractor/RAG pipeline ([#734](https://github.com/neuml/txtai/issues/734))
- Fix issue with setting quantize=False in HFTrainer pipeline ([#747](https://github.com/neuml/txtai/issues/747))

---

## [v7.2.0](https://github.com/neuml/txtai/releases/tag/v7.2.0) - 2024-05-31

**This release adds Postgres integration for all components, LLM Chat Messages and vectorization with llama.cpp/LiteLLM**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add pgvector ANN backend ([#698](https://github.com/neuml/txtai/issues/698))
- Add RDBMS Graph ([#699](https://github.com/neuml/txtai/issues/699))
- Add notebook covering txtai integration with Postgres ([#701](https://github.com/neuml/txtai/issues/701))
- Add Postgres Full Text Scoring ([#713](https://github.com/neuml/txtai/issues/713))
- Add support for chat messages in LLM pipeline ([#718](https://github.com/neuml/txtai/issues/718))
- Add support for LiteLLM vector backend ([#725](https://github.com/neuml/txtai/issues/725))
- Add support for llama.cpp vector backend ([#726](https://github.com/neuml/txtai/issues/726))
- Add notebook showing to run RAG with llama.cpp and LiteLLM ([#728](https://github.com/neuml/txtai/issues/728))

Improvements
--------------------------
- Split similarity extras install ([#696](https://github.com/neuml/txtai/issues/696))
- Ensure config.path = None and config.path missing mean the same thing ([#704](https://github.com/neuml/txtai/issues/704))
- Add close methods to ANN and Graph ([#711](https://github.com/neuml/txtai/issues/711))
- Update finalizers to check object attributes haven't already been cleared ([#722](https://github.com/neuml/txtai/issues/722))
- Update LLM pipeline to support GPU parameter with llama.cpp backend ([#724](https://github.com/neuml/txtai/issues/724))
- Refactor vector module to support additional backends ([#727](https://github.com/neuml/txtai/issues/727))

Bug Fixes
--------------------------
- Fix issue with database.search and empty scores ([#712](https://github.com/neuml/txtai/issues/712))
- Update HFOnnx pipeline to default to opset 14 ([#719](https://github.com/neuml/txtai/issues/719))
- Fix incompatibility with ONNX models and transformers>=4.41.0 ([#720](https://github.com/neuml/txtai/issues/720))
- Fix incompatibility between latest skl2onnx and txtai ([#729](https://github.com/neuml/txtai/issues/729))

---

## [v7.1.0](https://github.com/neuml/txtai/releases/tag/v7.1.0) - 2024-04-19

**This release adds dynamic embeddings vector support along with semantic graph and RAG improvements**

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add support for dynamic vector dimensions ([#674](https://github.com/neuml/txtai/issues/674))
- Add batch node and edge creation for graphs ([#693](https://github.com/neuml/txtai/issues/693))
- Add notebook on Retrieval Augmented and Guided Generation ([#694](https://github.com/neuml/txtai/issues/694))

Improvements
--------------------------
- Pass options to underlying vector models ([#675](https://github.com/neuml/txtai/issues/675))
- Move vector model caching from Embeddings to Vectors ([#678](https://github.com/neuml/txtai/issues/678))
- Add indexids only search ([#691](https://github.com/neuml/txtai/issues/691))
- Create temporary tables once per database session ([#692](https://github.com/neuml/txtai/issues/692))

Bug Fixes
--------------------------
- Fix token storage auth error ([#676](https://github.com/neuml/txtai/issues/676))
- TypeError: 'NoneType' object is not iterable ([#683](https://github.com/neuml/txtai/issues/683))
- Fix issue with hardcoded autoawq version in example notebooks ([#686](https://github.com/neuml/txtai/issues/686))
- API deps missing Pillow ([#690](https://github.com/neuml/txtai/issues/690))

---

## [v7.0.0](https://github.com/neuml/txtai/releases/tag/v7.0.0) - 2024-02-21

### 🎉 We're excited to announce the release of txtai 7.0 🎉

_If you like txtai, please remember to give it a ⭐!_ 

7.0 introduces the next generation of the semantic graph. This release adds support for graph search, advanced graph traversal and graph RAG. It also adds binary support to the API, index format improvements and training LoRA/QLoRA models. See below for more.

New Features
--------------------------
- Add indexing of embeddings graph relationships ([#525](https://github.com/neuml/txtai/issues/525))
- Expand the graph capabilities to enable advanced graph traversal ([#534](https://github.com/neuml/txtai/issues/534), [#540](https://github.com/neuml/txtai/issues/540))
- Add feature to return embeddings search results as graph ([#644](https://github.com/neuml/txtai/issues/644))
- Add RAG with Semantic Graphs notebook ([#645](https://github.com/neuml/txtai/issues/645))
- Graph search results via API ([#670](https://github.com/neuml/txtai/issues/670))
- Add knowledge graphs via LLM-driven entity extraction notebook ([#671](https://github.com/neuml/txtai/issues/671))
- Add advanced RAG with graph path traversal notebook ([#672](https://github.com/neuml/txtai/issues/672)) 
- Add support for binary content via API ([#630](https://github.com/neuml/txtai/issues/630))
- Add MessagePack encoding to API ([#658](https://github.com/neuml/txtai/issues/658))
- Add documentation for API security ([#627](https://github.com/neuml/txtai/issues/627))
- Add notebook that covers API authorization and authentication ([#628](https://github.com/neuml/txtai/issues/628))
- Add top level import for LLM ([#648](https://github.com/neuml/txtai/issues/648))
- Add external vectorization notebook ([#651](https://github.com/neuml/txtai/issues/651))
- Add configuration override to embeddings.load ([#657](https://github.com/neuml/txtai/issues/657))
- Add what's new in txtai 7.0 notebook ([#673](https://github.com/neuml/txtai/issues/673))

Improvements
--------------------------
- Benchmark script improvements ([#641](https://github.com/neuml/txtai/issues/641))
- ImportError: Textractor pipeline is not available - install "pipeline" extra to enable ([#646](https://github.com/neuml/txtai/issues/646))
- Resolve external vector transform functions ([#650](https://github.com/neuml/txtai/issues/650))
- Change default embeddings config format to json ([#652](https://github.com/neuml/txtai/issues/652))
- Store index ids outside of configuration when content is disabled ([#653](https://github.com/neuml/txtai/issues/653))
- Update HFTrainer to add PEFT support ([#654](https://github.com/neuml/txtai/issues/654))
- Update 40_Text_to_Speech_Generation.ipynb ([#666](https://github.com/neuml/txtai/issues/666))- thank you [@babinux](https://github.com/babinux)
- Adding training dependencies to notebooks ([#669](https://github.com/neuml/txtai/issues/669))

Bug Fixes
--------------------------
- Fix various issues with subindex reloading ([#618](https://github.com/neuml/txtai/issues/618))
- Fix benchmarks script ([#636](https://github.com/neuml/txtai/issues/636))
- Set tokenizer.pad_token when empty for all training paths ([#649](https://github.com/neuml/txtai/issues/649))
- Fix documentation code filters ([#656](https://github.com/neuml/txtai/issues/656))
- Issues with NetworkX when using graph subindex ([#664](https://github.com/neuml/txtai/issues/664))

A big thank you goes to Jordan Matelsky ([@j6k4m8](https://github.com/j6k4m8)) for his help in integrating the [GrandCypher](https://github.com/aplbrain/grand-cypher) library into txtai!

Contributors (2)
--------------------------

[@babinux](https://github.com/babinux) [@j6k4m8](https://github.com/j6k4m8)

---

## [v6.3.0](https://github.com/neuml/txtai/releases/tag/v6.3.0) - 2024-01-02

**This release adds new LLM inference methods, API Authorization and RAG improvements**

📄 New LLM methods. llama.cpp and LiteLLM support added. LLM pipeline now supports Hugging Face models, GGUF files and LLM API inference all with one line of code. 

🔒 API Authorization. Adds support for API keys and pluggable authentication methods when running through txtai API.

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add llama.cpp support to LLM ([#611](https://github.com/neuml/txtai/issues/611))
- Integrate with Litellm ([#554](https://github.com/neuml/txtai/issues/554))
- Add API route dependencies ([#623](https://github.com/neuml/txtai/issues/623))
- Add API Authorization ([#263](https://github.com/neuml/txtai/issues/263), [#624](https://github.com/neuml/txtai/issues/624))
- Add notebook on how to build RAG pipelines ([#605](https://github.com/neuml/txtai/issues/605))
- Add notebook showing how to use llama.cpp, LiteLLM and custom generation models ([#615](https://github.com/neuml/txtai/issues/615))

Improvements
--------------------------
- Enhance textractor to better support RAG use cases ([#603](https://github.com/neuml/txtai/issues/603))
- Update text extraction notebook ([#604](https://github.com/neuml/txtai/issues/604))
- Extractor (RAG) pipeline improvements ([#613](https://github.com/neuml/txtai/issues/613))
- Refactor LLM pipeline to support multiple framework methods ([#614](https://github.com/neuml/txtai/issues/614))
- Change API startup event to lifespan event ([#625](https://github.com/neuml/txtai/issues/625))

Bug Fixes
--------------------------
- Handle None input properly in Tokenizer ([#607](https://github.com/neuml/txtai/issues/607))
- Issue with subdirectories and ZIP compression ([#609](https://github.com/neuml/txtai/issues/609))
- Error in 52_Build_RAG_pipelines_with_txtai.ipynb ([#620](https://github.com/neuml/txtai/issues/620))
- Add missing skl2onnx dependency ([#622](https://github.com/neuml/txtai/issues/622))

---

## [v6.2.0](https://github.com/neuml/txtai/releases/tag/v6.2.0) - 2023-11-08

**This release adds binary quantization, bind parameters for multimedia SQL queries and performance improvements**

⚡ Scalar quantization. Supports 1 bit (binary) through 8 bit quantization. Can dramatically reduce vector storage requirements.

🚀 SQL bind parameters. Enables searching binary content with SQL statements, along with being a standard best practice.

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add scalar quantization support to vectors ([#583](https://github.com/neuml/txtai/issues/583))
- Feature request: Bind variable support when searching with SQL using Content=True mode ([#564](https://github.com/neuml/txtai/issues/564))
- Add cls pooling option ([#565](https://github.com/neuml/txtai/issues/565))
- Add prefix parameter for object storage ([#568](https://github.com/neuml/txtai/issues/568))
- Add parameter to RetrieveTask to disable directory flattening ([#569](https://github.com/neuml/txtai/issues/569))
- Add support for binary indexes to Faiss ANN ([#585](https://github.com/neuml/txtai/issues/585))
- Add support for scalar data to torch and numpy ANN backends ([#587](https://github.com/neuml/txtai/issues/587))
- Add quantization notebook ([#588](https://github.com/neuml/txtai/issues/588))
- Add API extensions notebook ([#591](https://github.com/neuml/txtai/issues/591))
- Add env variable to disable macOS MPS devices ([#592](https://github.com/neuml/txtai/issues/592))

Improvements
--------------------------
- Allow searching for images ([#404](https://github.com/neuml/txtai/issues/404))
- Update LLM pipeline to support template parameter ([#566](https://github.com/neuml/txtai/issues/566))
- Update recommended models ([#573](https://github.com/neuml/txtai/issues/573))
- Is it possible to add chat history to extractor workflow? ([#575](https://github.com/neuml/txtai/issues/575))
- Extractor pipeline improvements ([#577](https://github.com/neuml/txtai/issues/577))
- Update documentation ([#582](https://github.com/neuml/txtai/issues/582))
- Move vector normalization to vectors module ([#584](https://github.com/neuml/txtai/issues/584))
- Update benchmarks to read configuration ([#586](https://github.com/neuml/txtai/issues/586))
- Update torch version in Dockerfile ([#589](https://github.com/neuml/txtai/issues/589))
- Update Faiss ANN to support IVF strings without number of cells ([#594](https://github.com/neuml/txtai/issues/594))
- Update documentation to note SQL bind parameters ([#596](https://github.com/neuml/txtai/issues/596))

Bug Fixes
--------------------------
- Inconsistency in Embeddings behavior in Applications ([#571](https://github.com/neuml/txtai/issues/571))

---

## [v6.1.0](https://github.com/neuml/txtai/releases/tag/v6.1.0) - 2023-09-26

**This release adds metadata support for client-server databases and custom scoring implementations**

🗃️ Client-server database integration. Store index metadata in Postgres, MariaDB/MySQL, MSSQL and more.

🖹 Custom scoring implementations. Store keyword index data in systems such as Elasticsearch. Similar to functionality already available in vector index component.

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add metadata support for client-server databases ([#532](https://github.com/neuml/txtai/issues/532))
- Add support for custom scoring instances ([#544](https://github.com/neuml/txtai/issues/544))
- Add benchmark script ([#522](https://github.com/neuml/txtai/issues/522))
- Add sparse keyword benchmark notebook ([#523](https://github.com/neuml/txtai/issues/523))
- Add hybrid search notebook ([#526](https://github.com/neuml/txtai/issues/526))
- Add way to load database connection URL via environment variable ([#548](https://github.com/neuml/txtai/issues/548))
- Add external database integration notebook ([#549](https://github.com/neuml/txtai/issues/549))
- Add weights and index to Application methods ([#561](https://github.com/neuml/txtai/issues/561))

Improvements
--------------------------
- Refresh introducing txtai notebook ([#520](https://github.com/neuml/txtai/issues/520))
- Calling .reindex() on Application instance ([#547](https://github.com/neuml/txtai/issues/547))
- Document how to run API via HTTPS ([#553](https://github.com/neuml/txtai/issues/553))
- Update reindex action to support new 6.x configuration ([#557](https://github.com/neuml/txtai/issues/557))

Bug Fixes
--------------------------
- ValueError: dictionary update sequence element [#0](https://github.com/neuml/txtai/issues/0) has length X; 2 is required ([#529](https://github.com/neuml/txtai/issues/529))
- Add build script workaround for DuckDB and Pandas 2.1.0 incompatibility ([#542](https://github.com/neuml/txtai/issues/542))
- Align API parameter data type to translation pipeline ([#550](https://github.com/neuml/txtai/issues/550))
- Summary pipeline error when gpu enabled on mps device ([#551](https://github.com/neuml/txtai/issues/551))
- Remove deprecated option from quantize_dynamic ([#562](https://github.com/neuml/txtai/issues/562))
- Dates fail in example ([#563](https://github.com/neuml/txtai/issues/563))

---

## [v6.0.0](https://github.com/neuml/txtai/releases/tag/v6.0.0) - 2023-08-10

### 🥳 We're excited to announce the release of txtai 6.0 🥳

_This significant milestone release marks txtai's 3 year birthday🎉 If you like txtai, please remember to give it a ⭐!_ 

6.0 adds sparse, hybrid and subindexes to the embeddings interface. It also makes significant improvements to the LLM pipeline workflow. See below for more.

**Breaking changes**

The vast majority of changes are fully backwards compatible. New features are only enabled when specified. The only breaking change is with the `Scoring` terms interface, where the index format changed. The main `Scoring` interface used for word vectors weighting is unchanged.

New Features
--------------------------
- Better BM25 ([#508](https://github.com/neuml/txtai/issues/508))
- Hybrid Search ([#509](https://github.com/neuml/txtai/issues/509))
- Add additional indexes for embeddings ([#515](https://github.com/neuml/txtai/issues/515))
- Refactor Sequences and Generator pipeline into single LLM pipeline ([#494](https://github.com/neuml/txtai/issues/494))
- Support passing model parameters in pipelines ([#500](https://github.com/neuml/txtai/issues/500))
- Add "auto-id" capability to Embeddings ([#502](https://github.com/neuml/txtai/issues/502))
- Add UUID auto-id ([#505](https://github.com/neuml/txtai/issues/505))
- Add keyword arguments to Embeddings constructor ([#503](https://github.com/neuml/txtai/issues/503))
- Add top level imports ([#514](https://github.com/neuml/txtai/issues/514))

Improvements
--------------------------
- Add NumPy ANN Backend ([#468](https://github.com/neuml/txtai/issues/468))
- Add PyTorch ANN Backend ([#469](https://github.com/neuml/txtai/issues/469))
- Add notebook covering embeddings configuration options ([#470](https://github.com/neuml/txtai/issues/470))
- make data - No such file or directory ([#473](https://github.com/neuml/txtai/issues/473))
- Improve derivation of default embeddings model path ([#476](https://github.com/neuml/txtai/issues/476))
- Add accelerate dependency ([#477](https://github.com/neuml/txtai/issues/477))
- Add baseball example application ([#484](https://github.com/neuml/txtai/issues/484))
- Update minimum Python version to 3.8 ([#485](https://github.com/neuml/txtai/issues/485))
- Add WAL option for SQLite ([#488](https://github.com/neuml/txtai/issues/488))
- Add support for alternative acceleration devices ([#489](https://github.com/neuml/txtai/issues/489))
- Add support for passing torch devices to embeddings and pipelines ([#492](https://github.com/neuml/txtai/issues/492))
- Documentation updates ([#495](https://github.com/neuml/txtai/issues/495))
- Improve Pooling tokenizer load method ([#499](https://github.com/neuml/txtai/issues/499))
- Add ability for extractor to reference another pipeline in applications ([#501](https://github.com/neuml/txtai/issues/501))
- Reorganize embeddings configuration documentation ([#504](https://github.com/neuml/txtai/issues/504))
- Support Unicode Text Segmentation in Tokenizer ([#507](https://github.com/neuml/txtai/issues/507))
- ANN improvements ([#510](https://github.com/neuml/txtai/issues/510))
- Add multilingual graph topic modeling ([#511](https://github.com/neuml/txtai/issues/511))
- Add support for configurable text/object fields ([#512](https://github.com/neuml/txtai/issues/512))
- Update documentation for 6.0 ([#513](https://github.com/neuml/txtai/issues/513))
- Add count method to database ([#517](https://github.com/neuml/txtai/issues/517))
- Improvements when indexing through Applications ([#518](https://github.com/neuml/txtai/issues/518))
- Add what's new in txtai 6.0 notebook ([#519](https://github.com/neuml/txtai/issues/519))

Bug Fixes
--------------------------
- OpenMP issues with torch 1.13+ on macOS ([#377](https://github.com/neuml/txtai/issues/377))
- Unique constrant violation issue with DuckDB ([#475](https://github.com/neuml/txtai/issues/475))
- Incorrect results can be returned by embedding search when Content storage enabled ([#496](https://github.com/neuml/txtai/issues/496))
- Fix issues with graph.infertopics ([#516](https://github.com/neuml/txtai/issues/516))

---

## [v5.5.1](https://github.com/neuml/txtai/releases/tag/v5.5.1) - 2023-04-27

This release adds the following new features, improvements and bug fixes.

Bug Fixes
--------------------------
- Wrap DuckDB as conditional import ([#464](https://github.com/neuml/txtai/issues/464))

---

## [v5.5.0](https://github.com/neuml/txtai/releases/tag/v5.5.0) - 2023-04-20

**This release adds workflow streams and DuckDB as a database backend**

↪️️ Workflow streams enable server-side processing of large datasets. Streams iteratively pass content to workflows, no need to pass bulk data through the API.

🦆 DuckDB is a new database backend. Certain larger non-vector driven queries and aggregations will now run significantly faster than with SQLite.

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add workflow streams ([#461](https://github.com/neuml/txtai/issues/461))
- Add DuckDB support ([#462](https://github.com/neuml/txtai/issues/462))

Improvements
--------------------------
- Modify translation pipeline langdetect parameter to accept language detection function good first issue - Thank you [@saucam](https://github.com/saucam)! ([#423](https://github.com/neuml/txtai/issues/423), [#444](https://github.com/neuml/txtai/issues/444)) 
- Pass generation keyword arguments to underlying text generation pipeline ([#457](https://github.com/neuml/txtai/issues/457))
- Replace original prompt in text generation pipeline ([#459](https://github.com/neuml/txtai/issues/459))

Bug Fixes
--------------------------
- Issue with upsert and graph ([#421](https://github.com/neuml/txtai/issues/421))
- Upsert API fails with graph config while performing after /delete ([#435](https://github.com/neuml/txtai/issues/435))
- Build errors with latest onnxmltools package ([#449](https://github.com/neuml/txtai/issues/449))
- Fix issue with embeddings reindex and stale function references ([#453](https://github.com/neuml/txtai/issues/453))
- Problem with the workflow builder ([#454](https://github.com/neuml/txtai/issues/454))
- Check for empty queue before attempting to convert inputs to dictionaries ([#456](https://github.com/neuml/txtai/issues/456))
- Fix issue with latest version of Transformers and TokenDetection.save_pretrained ([#458](https://github.com/neuml/txtai/issues/458))

Contributors (1)
--------------------------

[@saucam](https://github.com/saucam)

---

## [v5.4.0](https://github.com/neuml/txtai/releases/tag/v5.4.0) - 2023-03-06

**This release adds prompt templates, conversational task chaining and Hugging Face Hub integration**

📃 Prompt templates dynamically generate text using workflow task inputs. This enables chaining multiple prompts and models together.

🤗 Embeddings now integrate with the Hugging Face Hub! Easily share and load embeddings indexes. There is a full embeddings index available for English Wikipedia.

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add translation pipeline parameter to return selected models and detected language - Thank you [@saucam](https://github.com/saucam)! ([#383](https://github.com/neuml/txtai/issues/383), [#424](https://github.com/neuml/txtai/issues/424))
- Add sample parameter to Faiss ANN ([#427](https://github.com/neuml/txtai/issues/427))
- Add support for instruction-based embeddings ([#428](https://github.com/neuml/txtai/issues/428))
- Add Hugging Face Hub integration ([#430](https://github.com/neuml/txtai/issues/430))
- Add cloud object storage support for uncompressed embeddings indexes ([#431](https://github.com/neuml/txtai/issues/431))
- Add support for custom cloud providers ([#432](https://github.com/neuml/txtai/issues/432))
- Add support for storing embeddings config as JSON ([#433](https://github.com/neuml/txtai/issues/433))
- Add notebook for syncing embeddings with the cloud ([#434](https://github.com/neuml/txtai/issues/434))
- Add terms method to embeddings ([#445](https://github.com/neuml/txtai/issues/445))
- Add extractor reference output format ([#446](https://github.com/neuml/txtai/issues/446))
- Add template task ([#448](https://github.com/neuml/txtai/issues/448))
- Add prompt template and task chaining example notebook ([#451](https://github.com/neuml/txtai/issues/451))

Improvements
--------------------------
- Mention the default storage engine - Thank you [@hsm207](https://github.com/hsm207)! ([#422](https://github.com/neuml/txtai/issues/422)) 
- Refactor archive module into separate package ([#429](https://github.com/neuml/txtai/issues/429))
- Resolve application references in pipelines ([#441](https://github.com/neuml/txtai/issues/441))
- Extractor pipeline improvements ([#443](https://github.com/neuml/txtai/issues/443))
- Allow task action arguments to be dictionaries in addition to tuples ([#447](https://github.com/neuml/txtai/issues/447))
- Automatically mark embeddings index files for lfs tracking with Hugging Face Hub ([#450](https://github.com/neuml/txtai/issues/450))

Bug Fixes
--------------------------
- Pin onnxruntime for macOS in build script ([#425](https://github.com/neuml/txtai/issues/425))

Contributors (2)
--------------------------

[@hsm207](https://github.com/hsm207) [@saucam](https://github.com/saucam)

---

## [v5.3.0](https://github.com/neuml/txtai/releases/tag/v5.3.0) - 2023-02-06

**This release adds embeddings-guided and prompt-driven search along with a number of methods to train language models**

🔎 Prompt-driven search is a big step forward towards conversational search in txtai. With this release, complex prompts can now be passed to txtai to customize how search results are returned. Lots of exciting possibilities on this front, stay tuned.

💡 The trainer pipeline now has support for training language models from scratch. It supports masked language modeling (MLM), causal language modeling (CLM) and replaced token detection (ELECTRA-style). This is part of the micromodels effort.

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add language modeling task to HFTrainer ([#403](https://github.com/neuml/txtai/issues/403))
- Add language modeling example notebook ([#408](https://github.com/neuml/txtai/issues/408))
- Add FAQ section to documentation ([#413](https://github.com/neuml/txtai/issues/413))
- Add language generation task to HFTrainer ([#414](https://github.com/neuml/txtai/issues/414))
- Add replaced token detection task to HFTrainer ([#415](https://github.com/neuml/txtai/issues/415))
- Add generator pipeline for text generation ([#416](https://github.com/neuml/txtai/issues/416))
- Add notebook for embeddings-guided and prompt-driven search with LLMs ([#418](https://github.com/neuml/txtai/issues/418))

Improvements
--------------------------
- Normalize BM25 and TF-IDF scores ([#401](https://github.com/neuml/txtai/issues/401))
- Add note to restart kernel if running in Google Colab - Thank you [@hsm207](https://github.com/hsm207)! ([#410](https://github.com/neuml/txtai/issues/410))
- Add clear error when starting API and config file not found ([#412](https://github.com/neuml/txtai/issues/412))
- Extractor pipeline 2.0 ([#417](https://github.com/neuml/txtai/issues/417))
- Make texts parameter optional for extractor pipeline in applications ([#420](https://github.com/neuml/txtai/issues/420))

Bug Fixes
--------------------------
- Fix issue with ORDER BY case sensitivity ([#405](https://github.com/neuml/txtai/issues/405))

Contributors (1)
--------------------------

[@hsm207](https://github.com/hsm207)

---

## [v5.2.0](https://github.com/neuml/txtai/releases/tag/v5.2.0) - 2022-12-20

This release adds TextToSpeech and Cross-Encoder pipelines. The performance of the `embeddings.batchtransform` method was significantly improved, enabling a speed up in building semantic graphs. Default configuration is now available for Embeddings, allowing an Embeddings instance to be created with no arguments like Pipelines. 

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Add Cross-Encoder support to Similarity pipeline ([#372](https://github.com/neuml/txtai/issues/372))
- Create compression package ([#376](https://github.com/neuml/txtai/issues/376))
- Add TextToSpeech pipeline ([#389](https://github.com/neuml/txtai/issues/389))
- Add TextToSpeech Notebook ([#391](https://github.com/neuml/txtai/issues/391))
- Add default configuration for Embeddings ([#393](https://github.com/neuml/txtai/issues/393))

Improvements
--------------------------
- Filter HF API list models request ([#381](https://github.com/neuml/txtai/issues/381))
- Split pipeline extras by function area ([#387](https://github.com/neuml/txtai/issues/387))
- Update data package to handle label arrays ([#388](https://github.com/neuml/txtai/issues/388))
- Modify transcription pipeline to accept raw waveform data ([#390](https://github.com/neuml/txtai/issues/390))
- Transcription pipeline improvements ([#392](https://github.com/neuml/txtai/issues/392))
- Allow searching by embedding ([#396](https://github.com/neuml/txtai/issues/396))
- Modified logger configuration in __init__.py (libraries shouldn't modify root logger) - Thank you [@adin786](https://github.com/adin786)! ([#397](https://github.com/neuml/txtai/issues/397))
- Pass evaluation metrics to underlying Trainer ([#398](https://github.com/neuml/txtai/issues/398))
- Improve batchtransform performance ([#399](https://github.com/neuml/txtai/issues/399))

Bug Fixes
--------------------------
- Example 31 - Duplicate image detection not working ([#357](https://github.com/neuml/txtai/issues/357))
- All sorts of issues with Example 18 - Export and run models with ONNX ([#369](https://github.com/neuml/txtai/issues/369))
- Fix issue with select distinct bug ([#379](https://github.com/neuml/txtai/issues/379))
- Update build script and tests to address issues with latest version of FastAPI ([#380](https://github.com/neuml/txtai/issues/380))
- Fix issue with similar and bracket SQL expressions embedded in functions ([#382](https://github.com/neuml/txtai/issues/382))
- Fix bug with embeddings functions and application config bug ([#400](https://github.com/neuml/txtai/issues/400))

Contributors (1)
--------------------------

[@adin786](https://github.com/adin786)

---

## [v5.1.0](https://github.com/neuml/txtai/releases/tag/v5.1.0) - 2022-10-18

This release adds new model support for the translation pipeline, OpenAI Whisper support in the transcription pipeline and ARM Docker images. Topic modeling was also updated with improvements, including how to use BM25/TF-IDF indexes to drive topic models.

See below for full details on the new features, improvements and bug fixes.

New Features
--------------------------
- Multiarch docker image ([#324](https://github.com/neuml/txtai/issues/324))
- Add notebook covering classic topic modeling with BM25 ([#360](https://github.com/neuml/txtai/issues/360))
 
Improvements
--------------------------
- Read authentication parameters from storage task ([#332](https://github.com/neuml/txtai/issues/332))
- Update scoring algorithms ([#351](https://github.com/neuml/txtai/issues/351))
- Add config option for list of stopwords to ignore with topic generation ([#352](https://github.com/neuml/txtai/issues/352))
- Allow for setting custom translation model path ([#355](https://github.com/neuml/txtai/issues/355))
- Update caption pipeline to call image-to-text pipeline ([#361](https://github.com/neuml/txtai/issues/361))
- Update transcription pipeline to call automatic-speech-recognition pipeline ([#362](https://github.com/neuml/txtai/issues/362))
- Only pass tokenizer to pipeline when necessary ([#363](https://github.com/neuml/txtai/issues/363))
- Improve default max length logic for text generation ([#364](https://github.com/neuml/txtai/issues/364))
- Update transcription notebook ([#365](https://github.com/neuml/txtai/issues/365))
- Update translation notebook ([#366](https://github.com/neuml/txtai/issues/366))
- Move mkdocs dependencies from docs.yml to setup.py ([#368](https://github.com/neuml/txtai/issues/368))

Bug Fixes
--------------------------
- GitHub Actions build error with torch 1.12 on macOS ([#300](https://github.com/neuml/txtai/issues/300))
- SQLite JSON support not built into Python Windows builds < 3.9 ([#356](https://github.com/neuml/txtai/issues/356))
- Use tags field in application.add ([#359](https://github.com/neuml/txtai/issues/359))
- Fix issue with Application autosequencing ([#367](https://github.com/neuml/txtai/issues/367))

---

## [v5.0.0](https://github.com/neuml/txtai/releases/tag/v5.0.0) - 2022-09-27

### 🎈🎉🥳 We're excited to announce the release of txtai 5.0! 🥳🎉🎈

_Thank you to the txtai community! Please remember to ⭐ txtai!_ 

txtai 5.0 is a major new release. This release adds the semantic graph along with enabling external integrations. It also adds a number of improvements and bug fixes. 

New Features
--------------------------
- Add scoring-based search ([#327](https://github.com/neuml/txtai/issues/327))
- Add notebook demonstrating functionality of individual embeddings components ([#328](https://github.com/neuml/txtai/issues/328))
- Add SQL expression columns ([#338](https://github.com/neuml/txtai/issues/338))
- Add semantic graph component ([#339](https://github.com/neuml/txtai/issues/339))
- Add notebook covering Semantic Graphs ([#341](https://github.com/neuml/txtai/issues/341))
- Add graph documentation ([#343](https://github.com/neuml/txtai/issues/343))
- Allow custom ann, database and graph instances ([#344](https://github.com/neuml/txtai/issues/344))

Improvements
--------------------------
- Clarify embeddings.save documentation ([#325](https://github.com/neuml/txtai/issues/325))
- Modify embeddings search candidate default logic ([#326](https://github.com/neuml/txtai/issues/326))
- Update console to conditionally import library ([#333](https://github.com/neuml/txtai/issues/333))
- Update ANN package to make terminology more consistent ([#334](https://github.com/neuml/txtai/issues/334))
- Support non-text document elements in Applications ([#335](https://github.com/neuml/txtai/issues/335))
- Update workflow documentation to note generator execution ([#336](https://github.com/neuml/txtai/issues/336))
- Update audio transcription notebook to include example with OpenAI Whisper ([#345](https://github.com/neuml/txtai/issues/345))

Bug Fixes
--------------------------
- Calling scoring.index with no tokens parsed results in error ([#337](https://github.com/neuml/txtai/issues/337))
- Fix cached_path error with transformers v4.22 ([#340](https://github.com/neuml/txtai/issues/340))
- Fix docker command "--it". Thank you to [@lipusz](https://github.com/lipusz)! ([#346](https://github.com/neuml/txtai/issues/346))
- Error loading compressed indexes in console bug ([#347](https://github.com/neuml/txtai/issues/347))

Contributors (1)
--------------------------

[@lipusz](https://github.com/lipusz)

---


## [v4.6.0](https://github.com/neuml/txtai/releases/tag/v4.6.0) - 2022-08-15

### 🎈🎉🥳 txtai turns 2 🎈🎉🥳  ###

_We're excited to release the 25th version of txtai marking it's 2 year anniversary. Thank you to the txtai community. Please remember to ⭐ txtai!_ 

txtai 4.6 is a large but backwards compatible release! This release adds better integration between embeddings and workflows. It also adds a number of significant performance improvements and bug fixes.

New Features
--------------------------
- Add transform workflow action to application ([#281](https://github.com/neuml/txtai/issues/281))
- Add ability to resolve workflows within applications ([#290](https://github.com/neuml/txtai/issues/290))
- OFFSET in sql query statement ([#293](https://github.com/neuml/txtai/issues/293))
- Add webpage summary image generation notebook ([#299](https://github.com/neuml/txtai/issues/299))
- Add notebook on running txtai with native code ([#304](https://github.com/neuml/txtai/issues/304))
- Add mmap parameter to Faiss ([#308](https://github.com/neuml/txtai/issues/308))
- Add indexing guide to docs ([#312](https://github.com/neuml/txtai/issues/312))

Improvements
--------------------------
- Consume generator outputs in workflow tasks ([#291](https://github.com/neuml/txtai/issues/291))
- Update pipeline workflow notebook ([#292](https://github.com/neuml/txtai/issues/292))
- Update tabular notebook ([#297](https://github.com/neuml/txtai/issues/297))
- Lower required version of Pillow library to prevent unnecessary upgrades ([#303](https://github.com/neuml/txtai/issues/303))
- Embeddings vector batch improvements ([#309](https://github.com/neuml/txtai/issues/309))
- Use single constant for current pickle protocol ([#310](https://github.com/neuml/txtai/issues/310))
- Move quantize config param to Faiss ([#311](https://github.com/neuml/txtai/issues/311))
- Update documentation with new demo and diagrams ([#313](https://github.com/neuml/txtai/issues/313))
- Improve embeddings performance with large query limits ([#318](https://github.com/neuml/txtai/issues/318))

Bug Fixes
--------------------------
- ModuleNotFoundError: No module named 'transformers.hf_api' ([#274](https://github.com/neuml/txtai/issues/274))
- Dependency issue with ONNX and Protobuf ([#285](https://github.com/neuml/txtai/issues/285))
- The key should be writable instead of path. Thank you to [@csnelsonchu](https://github.com/csnelsonchu)! ([#287](https://github.com/neuml/txtai/issues/287))
- Fix breaking change in build script from mkdocstrings bug ([#289](https://github.com/neuml/txtai/issues/289))
- Index id sync issue when inserting multiple data types (text, documents, objects) into Embeddings ([#294](https://github.com/neuml/txtai/issues/294))
- Labels pipeline outputs changed with transformers 4.20.0 ([#295](https://github.com/neuml/txtai/issues/295))
- Tabular pipeline throws error when processing list fields ([#296](https://github.com/neuml/txtai/issues/296))
- txtai load testing ([#305](https://github.com/neuml/txtai/issues/305))
- Add cloud config to application.upsert method ([#306](https://github.com/neuml/txtai/issues/306))

Contributors (1)
--------------------------

[@csnelsonchu](https://github.com/csnelsonchu)

---

## [v4.5.0](https://github.com/neuml/txtai/releases/tag/v4.5.0) - 2022-05-17

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Add scripts to train bashsql query translation model ([#271](https://github.com/neuml/txtai/issues/271))
- Add QA database example notebook ([#272](https://github.com/neuml/txtai/issues/272))
- Add CITATION file ([#273](https://github.com/neuml/txtai/issues/273))

Improvements
--------------------------
- Improve efficiency of external vectors ([#275](https://github.com/neuml/txtai/issues/275))
- Refactor vectors package to improve code reuse ([#276](https://github.com/neuml/txtai/issues/276))
- Add logic to detect external vectors method ([#277](https://github.com/neuml/txtai/issues/277))

Bug Fixes
--------------------------
- Fix summary pipeline issue with transformers>=4.19.0 ([#278](https://github.com/neuml/txtai/issues/278))

---

## [v4.4.0](https://github.com/neuml/txtai/releases/tag/v4.4.0) - 2022-04-20

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Add semantic search explainability ([#248](https://github.com/neuml/txtai/issues/248))
- Add notebook covering model explainability ([#249](https://github.com/neuml/txtai/issues/249))
- Add txtai console ([#252](https://github.com/neuml/txtai/issues/252))
- Add sequences pipeline ([#261](https://github.com/neuml/txtai/issues/261))
- Add scripts to train query translation models ([#265](https://github.com/neuml/txtai/issues/265))
- Add query translation logic in embeddings searches ([#266](https://github.com/neuml/txtai/issues/266))
- Add notebook for query translation ([#269](https://github.com/neuml/txtai/issues/269))

Improvements
--------------------------
- Update HFTrainer to support sequence-sequence models ([#262](https://github.com/neuml/txtai/issues/262))

Bug Fixes
--------------------------
- Unit tests failing with tokenizers>= 0.12 ([#253](https://github.com/neuml/txtai/issues/253))
- Running default.config.yml returns TypeError: register() got an unexpected keyword argument 'ids' ([#256](https://github.com/neuml/txtai/issues/256))
- Unit tests failing with transformers==4.18.0 ([#258](https://github.com/neuml/txtai/issues/258))
- Update precommit to use latest version of psf black ([#259](https://github.com/neuml/txtai/issues/259))

---

## [v4.3.1](https://github.com/neuml/txtai/releases/tag/v4.3.1) - 2022-03-11

This release adds the following new features, improvements and bug fixes.

Bug Fixes
--------------------------
-  Fix word embeddings regression with batch transformation ([#245](https://github.com/neuml/txtai/issues/245))

---

## [v4.3.0](https://github.com/neuml/txtai/releases/tag/v4.3.0) - 2022-03-10

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Add notebook covering txtai embeddings index file structure ([#237](https://github.com/neuml/txtai/issues/237))
- Add Image Hash pipeline ([#240](https://github.com/neuml/txtai/issues/240))
- Add support for custom SQL functions in embeddings queries ([#241](https://github.com/neuml/txtai/issues/241))
- Add notebook for Embeddings SQL functions ([#243](https://github.com/neuml/txtai/issues/243))
- Add notebook for near-duplicate image detection ([#244](https://github.com/neuml/txtai/issues/244))

Improvements
--------------------------
- Rename SQLException to SQLError ([#232](https://github.com/neuml/txtai/issues/232))
- Refactor API instance into a separate package ([#233](https://github.com/neuml/txtai/issues/233))
- API should raise an error if attempting to modify a read-only index ([#235](https://github.com/neuml/txtai/issues/235))
- Add last update field to index metadata ([#236](https://github.com/neuml/txtai/issues/236))
- Update transcription pipeline to use AutoModelForCTC ([#238](https://github.com/neuml/txtai/issues/238))

Bug Fixes
--------------------------
- Ensure limit always set in embeddings search/batchsearch ([#234](https://github.com/neuml/txtai/issues/234))
- Fix issue with parsing multiline SQL statements bug ([#242](https://github.com/neuml/txtai/issues/242))

---

## [v4.2.1](https://github.com/neuml/txtai/releases/tag/v4.2.1) - 2022-02-28

This release adds the following new features, improvements and bug fixes.

Bug Fixes
--------------------------
-  Fixed mislabeled API config definition ([#231](https://github.com/neuml/txtai/issues/231)) 

---

## [v4.2.0](https://github.com/neuml/txtai/releases/tag/v4.2.0) - 2022-02-24

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Add notebook for workflow notifications ([#225](https://github.com/neuml/txtai/issues/225))
- Add default and custom docker configurations ([#226](https://github.com/neuml/txtai/issues/226))
- Create docker configuration for AWS Lambda ([#228](https://github.com/neuml/txtai/issues/228))
- Add support for loading/storing embedding indexes on cloud storage ([#229](https://github.com/neuml/txtai/issues/229))

Improvements
--------------------------
- Add support for SQL || operator ([#223](https://github.com/neuml/txtai/issues/223))
- Add flag to disable loading index data in API ([#230](https://github.com/neuml/txtai/issues/230))

Bug Fixes
--------------------------
- Modify database decoder methods to check for None ([#220](https://github.com/neuml/txtai/issues/220))
- Modify embeddings search to make return type consistent when index initialized and not initialized ([#221](https://github.com/neuml/txtai/issues/221))
- Embeddings index returning malformed JSON errors in certain situations ([#222](https://github.com/neuml/txtai/issues/222))
- Check for empty documents input before indexing ([#224](https://github.com/neuml/txtai/issues/224))

---

## [v4.1.0](https://github.com/neuml/txtai/releases/tag/v4.1.0) - 2022-02-03

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Add entity extraction pipeline ([#203](https://github.com/neuml/txtai/issues/203))
- Add workflow scheduling ([#206](https://github.com/neuml/txtai/issues/206))
- Add workflow search task to API ([#210](https://github.com/neuml/txtai/issues/210))
- Add Console Task ([#215](https://github.com/neuml/txtai/issues/215))
- Add Export Task ([#216](https://github.com/neuml/txtai/issues/216))
- Add notebook for workflow scheduling ([#218](https://github.com/neuml/txtai/issues/218))

Improvements
--------------------------
- Default documentation theme using system preference ([#197](https://github.com/neuml/txtai/issues/197))
- Improve multi-user experience for workflow application ([#198](https://github.com/neuml/txtai/issues/198))
- Documentation improvements ([#200](https://github.com/neuml/txtai/issues/200))
- Add social preview image for documentation ([#201](https://github.com/neuml/txtai/issues/201))
- Add links to txtai in all example notebooks ([#202](https://github.com/neuml/txtai/issues/202))
- Add limit parameter to API search method ([#208](https://github.com/neuml/txtai/issues/208))
- Add documentation on local API instances ([#209](https://github.com/neuml/txtai/issues/209))
- Add shorthand syntax for creating workflow tasks in API ([#211](https://github.com/neuml/txtai/issues/211))
- Accept functions as workflow task actions in API ([#213](https://github.com/neuml/txtai/issues/213))

Bug Fixes
--------------------------
- Object detection model fails to load additional models ([#204](https://github.com/neuml/txtai/issues/204))
- Update unit tests to limit cpu usage for word vector tests ([#207](https://github.com/neuml/txtai/issues/207))
- Add better error handling around unindexed embedding instances ([#212](https://github.com/neuml/txtai/issues/212))
- Fix issue when workflow task generates no output ([#214](https://github.com/neuml/txtai/issues/214))
- Add lock to API search methods ([#217](https://github.com/neuml/txtai/issues/217))

---

## [v4.0.0](https://github.com/neuml/txtai/releases/tag/v4.0.0) - 2022-01-11

### 🎈🎉🥳 We're excited to announce the release of txtai 4.0! 🥳🎉🎈

_Thank you to the growing txtai community. This couldn't be done without you. Please remember to ⭐ txtai if it has been helpful._ 

txtai 4.0 is a major release with a significant number of new features. This release adds content storage, querying with sql, object storage, reindexing, index compression, external vectors and more!

To quantify the changes, the code base increased by 50% with 36 resolved issues, by far the biggest release of txtai. These changes were designed to be fully backward compatible but keep in mind it is a new major release. 

[What's new in txtai 4.0](https://colab.research.google.com/github/neuml/txtai/blob/master/examples/24_Whats_new_in_txtai_4_0.ipynb) covers all the changes with detailed examples. The [documentation site](https://neuml.github.io/txtai) has also been refreshed. 

New Features
--------------------------
- Store text content ([#168](https://github.com/neuml/txtai/issues/168))
- Add option to index dictionaries of content ([#169](https://github.com/neuml/txtai/issues/169))
- Add SQL support for generating combined embeddings + database queries ([#170](https://github.com/neuml/txtai/issues/170))
- Add reindex method to embeddings ([#171](https://github.com/neuml/txtai/issues/171))
- Add index archive support ([#172](https://github.com/neuml/txtai/issues/172))
- Add close method to embeddings ([#173](https://github.com/neuml/txtai/issues/173))
- Update API to work with embeddings + database search ([#176](https://github.com/neuml/txtai/issues/176))
- Add content option to tabular pipeline ([#177](https://github.com/neuml/txtai/issues/177))
- Update workflow example to support embeddings content ([#179](https://github.com/neuml/txtai/issues/179))
- Add index metadata to embeddings config ([#180](https://github.com/neuml/txtai/issues/180))
- Add object storage ([#183](https://github.com/neuml/txtai/issues/183))
- Aggregate partial query results when clustering ([#184](https://github.com/neuml/txtai/issues/184))
- Add function parameter to embeddings reindex ([#185](https://github.com/neuml/txtai/issues/185))
- Add support for user defined column aliases ([#186](https://github.com/neuml/txtai/issues/186))
- Use SQL bracket notation to support multi word and more complex JSON path expressions ([#187](https://github.com/neuml/txtai/issues/187))
- Support SQLite 3.22+ ([#190](https://github.com/neuml/txtai/issues/190))
- Add pre-computed vector support ([#192](https://github.com/neuml/txtai/issues/192))
- Change document/object inserts to only keep latest record ([#193](https://github.com/neuml/txtai/issues/193))
- Update documentation with 4.0 changes ([#196](https://github.com/neuml/txtai/issues/196))

Improvements
--------------------------
- Modify workflow to select batches with slices ([#158](https://github.com/neuml/txtai/issues/158))
- Add tensor support to workflows ([#159](https://github.com/neuml/txtai/issues/159))
- Read YAML config if provided as a file path ([#162](https://github.com/neuml/txtai/issues/162))
- Make adding pipelines to API easier ([#163](https://github.com/neuml/txtai/issues/163))
- Process task actions concurrently ([#164](https://github.com/neuml/txtai/issues/164))
- Add tensor workflow notebook ([#167](https://github.com/neuml/txtai/issues/167))
- Update default ANN parameters ([#174](https://github.com/neuml/txtai/issues/174))
- Require Python 3.7+ ([#175](https://github.com/neuml/txtai/issues/175))
- Consistently name embeddings id fields ([#178](https://github.com/neuml/txtai/issues/178))
- Add txtai __version__ attribute ([#181](https://github.com/neuml/txtai/issues/181))
- Refresh notebooks for 4.0 ([#188](https://github.com/neuml/txtai/issues/188))
- Modify embeddings to only iterate over input documents once ([#189](https://github.com/neuml/txtai/issues/189))
- Improve efficiency of vector transformations ([#191](https://github.com/neuml/txtai/issues/191))

Bug Fixes
--------------------------
- Add thread lock around API write calls ([#160](https://github.com/neuml/txtai/issues/160))
- Expose caption and objects pipeline via API ([#161](https://github.com/neuml/txtai/issues/161))
- Change pickle calls to use protocol supporting lowest Python version ([#182](https://github.com/neuml/txtai/issues/182))
- HFOnnx expects ORT provider bug ([#195](https://github.com/neuml/txtai/issues/195))

---

## [v3.7.0](https://github.com/neuml/txtai/releases/tag/v3.7.0) - 2021-11-23

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Add object detection pipeline ([#148](https://github.com/neuml/txtai/issues/148))
- Add image caption pipeline ([#149](https://github.com/neuml/txtai/issues/149))
- Add retrieval task ([#150](https://github.com/neuml/txtai/issues/150))
- Add no-op pipeline ([#152](https://github.com/neuml/txtai/issues/152))
- Add new workflow functionality ([#155](https://github.com/neuml/txtai/issues/155))

Improvements
--------------------------
- Add korean translation to README.md. Thank you [@0206pdh](https://github.com/0206pdh)! ([#138](https://github.com/neuml/txtai/issues/138))
- Add links to external articles ([#139](https://github.com/neuml/txtai/issues/139))
- Update example applications to be consistent ([#140](https://github.com/neuml/txtai/issues/140))
- Add an article summarization example ([#144](https://github.com/neuml/txtai/issues/144))
- Add fallback mode for textractor ([#145](https://github.com/neuml/txtai/issues/145))
- Reorganize pipeline package ([#147](https://github.com/neuml/txtai/issues/147))
- Update optional package tests to simulate missing packages ([#154](https://github.com/neuml/txtai/issues/154))
- Add parameter to flatten labels output ([#153](https://github.com/neuml/txtai/issues/153))
- Update documentation with latest changes ([#156](https://github.com/neuml/txtai/issues/156))

Bug Fixes
--------------------------
- Fix bug with importing service task when workflow extra not installed ([#146](https://github.com/neuml/txtai/issues/146))
- Fix inconsistencies with url based tasks ([#151](https://github.com/neuml/txtai/issues/151))

Contributors (1)
--------------------------

[@0206pdh](https://github.com/0206pdh)

---

## [v3.6.0](https://github.com/neuml/txtai/releases/tag/v3.6.0) - 2021-11-08

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Add post workflow action to API ([#129](https://github.com/neuml/txtai/issues/129))
- Add tabular pipeline ([#134](https://github.com/neuml/txtai/issues/134))
- Enhance ServiceTask to support additional use cases ([#135](https://github.com/neuml/txtai/issues/135))
- Add notebook for tabular pipeline ([#136](https://github.com/neuml/txtai/issues/136))
- Add topn option to extractor pipeline ([#137](https://github.com/neuml/txtai/issues/137))

Improvements
--------------------------
- Refactor registering new auto models to use methods in Transformers library ([#128](https://github.com/neuml/txtai/issues/128))
- Update workflow example application ([#130](https://github.com/neuml/txtai/issues/130))

Bug Fixes
--------------------------
- No issues this release

---

## [v3.5.0](https://github.com/neuml/txtai/releases/tag/v3.5.0) - 2021-10-18

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Add scikit-learn to ONNX export pipeline ([#124](https://github.com/neuml/txtai/issues/124))
- Add registry methods for auto models ([#126](https://github.com/neuml/txtai/issues/126))
- Add notebook to demonstrate loading scikit-learn and PyTorch models ([#127](https://github.com/neuml/txtai/issues/127))

Improvements
--------------------------
- Add parameter to return raw model outputs for labels pipeline ([#123](https://github.com/neuml/txtai/issues/123))
- Add parameter to use standard pooling for TransformersVectors ([#125](https://github.com/neuml/txtai/issues/125))

Bug Fixes
--------------------------
- Pass model configuration to ONNX Models ([#121](https://github.com/neuml/txtai/issues/121))
- Fix incorrect import in Notebooks ([#122](https://github.com/neuml/txtai/issues/122))

---

## [v3.4.0](https://github.com/neuml/txtai/releases/tag/v3.4.0) - 2021-10-07

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Create notebook using extractive qa to build structured data ([#117](https://github.com/neuml/txtai/issues/117))
- Modify extractor pipeline to support similarity pipeline backed context ([#119](https://github.com/neuml/txtai/issues/119))

Improvements
--------------------------
- Improve performance of extractor context queries ([#120](https://github.com/neuml/txtai/issues/120))

Bug Fixes
--------------------------
- Update labels pipeline to filter text classification output ([#116](https://github.com/neuml/txtai/issues/116))
- Fix issues with Transformers 4.11.2 ([#118](https://github.com/neuml/txtai/issues/118))

---

## [v3.3.0](https://github.com/neuml/txtai/releases/tag/v3.3.0) - 2021-09-10

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Add ONNX export pipeline ([#107](https://github.com/neuml/txtai/issues/107)) 
- Add notebook for ONNX pipeline ([#108](https://github.com/neuml/txtai/issues/108))
- Add ONNX support for Embeddings and Pipelines ([#109](https://github.com/neuml/txtai/issues/109))
- Support QA models in Trainer pipeline ([#111](https://github.com/neuml/txtai/issues/111))
- Add notebook for training QA models ([#115](https://github.com/neuml/txtai/issues/115) ) 

Improvements
--------------------------
- Remove deprecated packages ([#114](https://github.com/neuml/txtai/issues/114))

Bug Fixes
--------------------------
- Fix issues with latest Transformers version ([#110](https://github.com/neuml/txtai/issues/110))

---

## [v3.2.0](https://github.com/neuml/txtai/releases/tag/v3.2.0) - 2021-08-17

This release adds the following new features, improvements and bug fixes.

New Features
--------------------------
- Enhance Labels pipeline to support standard text classification models ([#95](https://github.com/neuml/txtai/issues/95))
- Add Trainer pipeline ([#96](https://github.com/neuml/txtai/issues/96))
- Modularize txtai install ([#97](https://github.com/neuml/txtai/issues/97))
- Evaluate if faiss-cpu can be used as default across all platforms ([#98](https://github.com/neuml/txtai/issues/98))
- Add vector method for sentence-transformers ([#101](https://github.com/neuml/txtai/issues/101))

Improvements
--------------------------
- Add book search example application ([#91](https://github.com/neuml/txtai/issues/91))
- Add wiki search example application ([#92](https://github.com/neuml/txtai/issues/92))
- Change tokenization to default to false for TransformerVectors ([#99](https://github.com/neuml/txtai/issues/99))
- Infer vector method using path ([#100](https://github.com/neuml/txtai/issues/100))
- Improve performance when running models through transformers ([#102](https://github.com/neuml/txtai/issues/102))
- Update notebooks and example applications ([#103](https://github.com/neuml/txtai/issues/103))

Bug Fixes
--------------------------
- Clear workflow batch during processing bug ([#90](https://github.com/neuml/txtai/issues/90))

---

## [v3.1.0](https://github.com/neuml/txtai/releases/tag/v3.1.0) - 2021-05-22

This release adds the following new features:

- Add support for update/delete embeddings index operations ([#86](https://github.com/neuml/txtai/issues/86))
- Add Embeddings Cluster component ([#87](https://github.com/neuml/txtai/issues/87))
- Switch default backend on Windows to Hnswlib ([#88](https://github.com/neuml/txtai/issues/88))
- Add notebook covering distributed embedding clusters ([#89](https://github.com/neuml/txtai/issues/89))

---

## [v3.0.0](https://github.com/neuml/txtai/releases/tag/v3.0.0) - 2021-05-04

txtai 3.0.0 is a major release with a significant number of new features. This release overhauls the project structure, consolidates logic into pipelines and introduces workflows. 

Summary of txtai features:

- 🔎 Large-scale similarity search with multiple index backends ([Faiss](https://github.com/facebookresearch/faiss), [Annoy](https://github.com/spotify/annoy), [Hnswlib](https://github.com/nmslib/hnswlib))
- 📄 Create embeddings for text snippets, documents, audio and images. Supports transformers and word vectors.
- 💡 Machine-learning pipelines to run extractive question-answering, zero-shot labeling, transcription, translation, summarization and text extraction
- ↪️️ Workflows that join pipelines together to aggregate business logic. txtai processes can be microservices or full-fledged indexing workflows.
- 🔗 API bindings for [JavaScript](https://github.com/neuml/txtai.js), [Java](https://github.com/neuml/txtai.java), [Rust](https://github.com/neuml/txtai.rs) and [Go](https://github.com/neuml/txtai.go)
- ☁️ Cloud-native architecture that scales out with container orchestration systems (e.g. Kubernetes)

New Features
--------------------------
- Add Docker file for API ([#59](https://github.com/neuml/txtai/issues/59))
- Require Faiss 1.7.0 ([#60](https://github.com/neuml/txtai/issues/60))
- Add summary pipeline ([#65](https://github.com/neuml/txtai/issues/65))
- Add text extraction pipeline ([#66](https://github.com/neuml/txtai/issues/66))
- Add transcription pipeline ([#67](https://github.com/neuml/txtai/issues/67))
- Add translation pipeline ([#68](https://github.com/neuml/txtai/issues/68))
- Add workflow framework ([#69](https://github.com/neuml/txtai/issues/69))
- Add additional pipeline abstraction layer for tensor frameworks ([#70](https://github.com/neuml/txtai/issues/70))
- Add tests for new v3 functionality ([#71](https://github.com/neuml/txtai/issues/71))
- Add notebooks covering new v3 functionality ([#73](https://github.com/neuml/txtai/issues/73))
- Add Pipeline Factory ([#76](https://github.com/neuml/txtai/issues/76))
- Add API extensions ([#77](https://github.com/neuml/txtai/issues/77))
- Add workflow builder application ([#80](https://github.com/neuml/txtai/issues/80))
- Add text segmentation pipeline ([#81](https://github.com/neuml/txtai/issues/81))
- Add workflow to API ([#82](https://github.com/neuml/txtai/issues/82))
- Add service workflow task ([#83](https://github.com/neuml/txtai/issues/83))
- Add object storage workflow task ([#84](https://github.com/neuml/txtai/issues/84))
- Add URL workflow task ([#85](https://github.com/neuml/txtai/issues/85))

Improvements
--------------------------
- Refactor code into smaller components and modules ([#63](https://github.com/neuml/txtai/issues/63))
- Modify pipeline to accept GPU device id ([#64](https://github.com/neuml/txtai/issues/64))
- Allow direct download of sentence-transformer models ([#72](https://github.com/neuml/txtai/issues/72))
- Update documentation, add site through GitHub pages ([#75](https://github.com/neuml/txtai/issues/75))
- Modularize the API ([#78](https://github.com/neuml/txtai/issues/78))
- Add default truncation to pipelines ([#79](https://github.com/neuml/txtai/issues/79))

Bug Fixes
--------------------------
- Non intuitive behaviour of Tokenizer ([#61](https://github.com/neuml/txtai/issues/61))
- [Python 3.9, Mac OS] Code hangs while building embedding index ([#62](https://github.com/neuml/txtai/issues/62))
- embeddings.index Truncation RuntimeError: The size of tensor a (889) must match the size of tensor b (512) at non-singleton dimension 1 ([#74](https://github.com/neuml/txtai/issues/74))

---

## [v2.0.0](https://github.com/neuml/txtai/releases/tag/v2.0.0) - 2021-01-13

txtai 2.0.0 is a major release with a significant number of new features. This release brings a new zero-shot similarity pipeline, a more streamlined and consistent API, batch support for all modules and integration with Hugging Face Datasets. 

In addition to Python, txtai has API support for [JavaScript](https://github.com/neuml/txtai.js), [Java](https://github.com/neuml/txtai.java), [Rust](https://github.com/neuml/txtai.rs) and [Go](https://github.com/neuml/txtai.go).

New Features
--------------------------
- [BREAKING CHANGES] Make API definitions consistent ([#54](https://github.com/neuml/txtai/issues/54))
- Zero-shot similarity pipeline ([#21](https://github.com/neuml/txtai/issues/21), [#49](https://github.com/neuml/txtai/issues/49))
- Add batch support for all modules ([#18](https://github.com/neuml/txtai/issues/18), [#53](https://github.com/neuml/txtai/issues/53))
- Add example notebook integrating Hugging Face Datasets ([#26](https://github.com/neuml/txtai/issues/26))
- Add example notebook that adds semantic search to existing system ([#57](https://github.com/neuml/txtai/issues/57))

Improvements
--------------------------
- Add API tests, increase test coverage ([#42](https://github.com/neuml/txtai/issues/42))
- Refactor pipeline component ([#44](https://github.com/neuml/txtai/issues/44))
- Upgrade to Transformers 4.x ([#45](https://github.com/neuml/txtai/issues/45))
- Review, organize and update example notebooks ([#52](https://github.com/neuml/txtai/issues/52))
- Allow setting ANN index parameters ([#55](https://github.com/neuml/txtai/issues/55))
- Modify API add method to stream data ([#56](https://github.com/neuml/txtai/issues/56))

Bug Fixes
--------------------------
- Fix language support issues ([#39](https://github.com/neuml/txtai/issues/39), [#43](https://github.com/neuml/txtai/issues/43))

---

## [v1.5.0](https://github.com/neuml/txtai/releases/tag/v1.5.0) - 2020-11-21

This release adds the following enhancements and bug fixes:

-  Refresh example notebooks and add notebook on labeling ([#40](https://github.com/neuml/txtai/issues/40))
-  Enhance API to fully support all txtai functionality ([#41](https://github.com/neuml/txtai/issues/41))

---

## [v1.4.0](https://github.com/neuml/txtai/releases/tag/v1.4.0) - 2020-11-03

This release adds the following enhancements and bug fixes:

- Split extractor embedding query and QA calls ([#35](https://github.com/neuml/txtai/issues/35))
- Upgrade to Faiss 1.6.4 ([#36](https://github.com/neuml/txtai/issues/36))
- Migrate build to GitHub Actions ([#38](https://github.com/neuml/txtai/issues/38))

---

## [v1.3.0](https://github.com/neuml/txtai/releases/tag/v1.3.0) - 2020-10-11

This release adds the following enhancements and bug fixes:

- Added FastAPI interface ([#12](https://github.com/neuml/txtai/issues/12))
- Fix tokenization error in notebook ([#28](https://github.com/neuml/txtai/issues/28))
- Added text labeling interface using zero shot classifier ([#30](https://github.com/neuml/txtai/issues/30)) 
- Update macOS version in Travis CI script

---

## [v1.2.1](https://github.com/neuml/txtai/releases/tag/v1.2.1) - 2020-09-11

This release adds the following enhancements and bug fixes:

- Upgrade to transformers 3.1.0/sentence-transformers v0.3.6 ([#25](https://github.com/neuml/txtai/issues/25))

---

## [v1.2.0](https://github.com/neuml/txtai/releases/tag/v1.2.0) - 2020-09-10

This release adds the following enhancements and bug fixes:

- Add unit tests and integrate Travis CI ([#7](https://github.com/neuml/txtai/issues/7))
- Add documentation for Embeddings settings to README ([#11](https://github.com/neuml/txtai/issues/11))
- Compatibility issues with transformers 3.1 and sentence-transformers ([#20](https://github.com/neuml/txtai/issues/20))
- Add batch indexing for transformer indices ([#23](https://github.com/neuml/txtai/issues/23))
- Add option to store word vectors with embeddings model ([#24](https://github.com/neuml/txtai/issues/24))

---

## [v1.1.0](https://github.com/neuml/txtai/releases/tag/v1.1.0) - 2020-08-18

This release adds the following enhancements and bug fixes:

- Fully support Windows and macOS installs ([#1](https://github.com/neuml/txtai/issues/1), [#2](https://github.com/neuml/txtai/issues/2), [#8](https://github.com/neuml/txtai/issues/8), [#9](https://github.com/neuml/txtai/issues/9))
- Add support for additional index backends, Annoy ([#4](https://github.com/neuml/txtai/issues/4)) and hnswlib ([#5](https://github.com/neuml/txtai/issues/5))
- Support string ids ([#6](https://github.com/neuml/txtai/issues/6))
- Enable flag to enable/disable Faiss SQ8 quantization ([#10](https://github.com/neuml/txtai/issues/10))

---

## [v1.0.0](https://github.com/neuml/txtai/releases/tag/v1.0.0) - 2020-08-11

Initial release of txtai

---
