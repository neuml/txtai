# Model Context Protocol

The [Model Context Protocol (MCP)](https://modelcontextprotocol.io/introduction) is an open standard that enables developers to build secure, two-way connections between their data sources and AI-powered tools.

The API can be configured to handle MCP requests. All enabled endpoints set in the API configuration are automatically added as MCP tools. Each tool is named after its endpoint path, for example `search` for `/search` and `v1_chat_completions` for `/v1/chat/completions`.

```yaml
mcp: boolean|dict
```

When `mcp` is a boolean, default arguments are used. When `mcp` is a dictionary it supports the following options.

```yaml
mcp:
  tools: list of tools to expose, defaults to all enabled endpoints (list)
  clientargs: http client options (dict)
  mcpargs: FastMCP.from_fastapi options (dict)
```

`tools` limits which endpoints are exposed over MCP. The other endpoints are still served over the REST API. For example, the following configuration accepts writes over REST but only gives MCP clients search tools.

```yaml
writable: true

mcp:
  tools: [search, batchsearch, count]
```

Tools are annotated so that MCP clients can tell what they do. Endpoints that only read are marked `readOnlyHint`. Endpoints that change the index are marked as writes, and `delete`, `index` and `reindex` are also marked `destructiveHint`, since they remove or replace indexed data. `agent` and `workflow` run configured tasks, so they aren't annotated.

Tool names can be overridden with `mcpargs.mcp_names`, which maps an endpoint's operation id (for example `search_search_get`) to a tool name.

See the following links for details on the options.

- [HTTP Client Arguments](https://www.python-httpx.org/api/#asyncclient)
- [FastMCP.from_fastapi Arguments](https://gofastmcp.com/integrations/fastapi)

Once this configuration option is added, a new route is added to the application `/mcp`. It serves MCP over the [Streamable HTTP](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports#streamable-http) transport.

When the API requires an authorization token, MCP clients send the same `Authorization: Bearer <token>` header. Tool calls are authorized with it.

The [Model Context Protocol Inspector tool](https://www.npmjs.com/package/@modelcontextprotocol/inspector) is a quick way to explore how the MCP tools are exported through this interface.

Run the following and go to the local URL specified.

```
npx @modelcontextprotocol/inspector node build/index.js
```

Enter `http://localhost:8000/mcp` to see the full list of tools available.

## Application description

The MCP service has a read-only resource, `txtai://application`, that describes what the application serves. It has a summary of the embeddings index (the number of documents, the vector model path and dimensions, and whether dense vectors, sparse or keyword scoring, content storage and a graph are enabled) and the names of the configured pipelines, workflows and agents. Clients can show what they're connected to, and agents can find the names that the workflow and agent tools accept. The embeddings summary only has these fields, since the index configuration can hold credentials such as database urls.

```json
{
  "embeddings": {"count": 2, "path": "sentence-transformers/all-MiniLM-L6-v2", "dimensions": 384, "backend": "faiss", "dense": true, "sparse": false, "content": true, "graph": false},
  "pipelines": ["summary"],
  "workflows": ["summarize"],
  "agents": []
}
```

The same description is available from Python with `Application.describe()`.

## stdio

MCP clients that run on the same machine, such as desktop and IDE assistants, usually start local servers as a subprocess and talk over stdio. The same tools can be served this way, with the same configuration.

```
CONFIG=index.yml python -m txtai.api.mcp
```

The `mcp` options of the configuration, such as `tools`, are applied. When the configuration doesn't set `mcp`, all enabled endpoints are exposed. Tools call the API in-process, so no HTTP server, port or token is needed. The client that starts the process controls access to it, so the `TOKEN` setting doesn't apply.

A client is typically configured with JSON like the following.

```json
{
  "mcpServers": {
    "txtai": {
      "command": "python",
      "args": ["-m", "txtai.api.mcp"],
      "env": {"CONFIG": "/path/to/index.yml"}
    }
  }
}
```
