# Configuration

An agent takes two main arguments, an LLM and a list of tools.

The txtai agent framework supports [smolagents](https://github.com/huggingface/smolagents) (default) and [Pydantic AI](https://github.com/pydantic/pydantic-ai) as backends. Additional options can be passed in the `Agent` constructor.

```python
from datetime import datetime

from txtai import Agent

wikipedia = {
    "name": "wikipedia",
    "description": "Searches a Wikipedia database",
    "provider": "huggingface-hub",
    "container": "neuml/txtai-wikipedia"
}

arxiv = {
    "name": "arxiv",
    "description": "Searches a database of scientific papers",
    "provider": "huggingface-hub",
    "container": "neuml/txtai-arxiv"
}

def today() -> str:
    """
    Gets the current date and time

    Returns:
        current date and time
    """

    return datetime.today().isoformat()

agent = Agent(
    model="Qwen/Qwen3-4B-Instruct-2507",
    tools=[today, wikipedia, arxiv, "websearch"],
)
```

## backend

```yaml
backend: smolagents|pydantic|custom class path
```

Sets the agent backend. Defaults to `smolagents`. Both backends use the txtai [LLM pipeline](../../pipeline/llm/llm) and support the same tools.

```python
agent = Agent(
    backend="pydantic",
    model="Qwen/Qwen3-4B-Instruct-2507",
    tools=["websearch"],
)
```

The `pydantic` backend has the following differences.

- Only the `tool` [method](#method) is supported
- `max_steps` sets the maximum number of LLM calls. An error is raised when it's exceeded.
- Streaming returns the final answer as a single chunk
- Additional options are passed to the [Pydantic AI Agent](https://pydantic.dev/docs/ai/core-concepts/agent/)

A custom backend can be set with a full class path, for example `backend="mymodule.MyProcess"`. The class is created with the model, the list of txtai tools and the remaining options, `MyProcess(model, tools, **kwargs)`. It needs a `tools` dictionary, a `model` with a `parameters(maxlength)` method and a `run(text, stream=False, **kwargs)` method. `PydanticProcess` follows the same interface.

The `smolagents` package is only required by the `smolagents` backend. The `pydantic` backend runs the built-in txtai tools and MCP tool collections without it. The `python` tool comes from smolagents, so it is only available with the `smolagents` backend.

## model

```yaml
model: string|llm instance
```

LLM model path or LLM pipeline instance. The `llm` parameter is also supported for backwards compatibility.

See the [LLM pipeline](../../pipeline/llm/llm) for more information.

## tools

```yaml
tools: list
```

List of tools to supply to the agent. Supports the following configurations.

### function

A function tool takes the following dictionary fields.

| Field       | Description                                            |
|:------------|:-------------------------------------------------------|
| name        | name of the tool                                       |
| description | tool description                                       |
| inputs      | dict of named inputs, each with a type and description |
| output      | output type of the tool, defaults to `any`             |
| target      | target method / callable                               |

A function or callable method can also be directly supplied in the `tools` list. In this case, the fields are inferred from the method documentation.

### embeddings

Embeddings indexes have built-in support. Provide the following dictionary configuration to add an embeddings index as a tool.

| Field       | Description                                |
|:------------|:-------------------------------------------|
| name        | embeddings index name                      |
| description | embeddings index description               | 
| **kwargs    | Parameters to pass to [embeddings.load](../../embeddings/methods/#txtai.embeddings.Embeddings.load) |

### tool

The following shortcut strings load tools directly. Passing a Tool instance is also supported, either a subclass of `txtai.agent.Tool` or a smolagents Tool with the `smolagents` backend.

| Tool        | Description                                               |
|:------------|:----------------------------------------------------------|
| bash        | Runs a shell command through subprocess                   |
| defaults    | Loads all of these tools as the default toolkit           |
| edit        | Edits a file in place and returns a diff                  |
| glob        | Finds matching file patterns in a directory               |
| grep        | Finds matching file content in a directory                |
| http.*      | HTTP Path to a [Model Context Protocol (MCP)](https://modelcontextprotocol.io/docs/getting-started/intro) server, adds each tool from the server. Streamable HTTP and HTTP+SSE servers are supported. |
| python      | Runs a Python action, `smolagents` backend only           |
| question    | Asks the user a question and returns the answer           |
| read        | Reads file or url content, supports text extraction       |
| todowrite   | Generates a task list to organize complex tasks           |
| websearch   | Runs a web search and returns the top results             |
| webview     | Extracts content from a web page. Alias for `read` tool   |
| write       | Writes content to file                                    |
| *.md        | Loads a [`skill.md`](https://agentskills.io/specification) file |

A MCP server that requires authorization can be set as a dictionary with a `url` and the `headers` to send with each request.

```python
agent = Agent(
    model="Qwen/Qwen3-4B-Instruct-2507",
    tools=[{"url": "http://localhost:8000/mcp", "headers": {"Authorization": f"Bearer {token}"}}]
)
```

A bearer token can also be set with `token`. When neither `token` nor an Authorization header is set, the `MCP_TOKEN` environment variable is used, which keeps the token out of the configuration. This is the client side of the API's `TOKEN` setting.

```python
# export MCP_TOKEN=<token>
agent = Agent(
    model="Qwen/Qwen3-4B-Instruct-2507",
    tools=[{"url": "http://localhost:8000/mcp"}]
)
```

MCP tools return the structured content of a result when the server sends it, so a tool that returns a list, such as a txtai `search`, gives the agent the list and not one text block per item. Servers built with FastMCP or the MCP Python SDK send it for tools with a return type. The tool's output type, such as `array` or `object`, comes from the tool's output schema. Tools without structured content return their content as text. This includes the text of embedded resources, such as a file, and links to resources. Images, audio and other binary data are replaced with a short description.

## instructions

```yaml
instructions: string|path
```

Supports loading an `agents.md` file. Can be provided directly as a string or as a path to a file.

[Read more about agents.md here](https://github.com/agentsmd/agents.md)

## template

```yaml
template: string
```

Customize the prompt template used by this agent. Supports Jinja templates. Uses a default template when this parameter is not provided.
Must include `{{ text }}` and `{{ memory }}` placeholders.

## memory

```yaml
memory: int
```

Keeps a rolling window of `memory` inputs and outputs. These are added to future prompts and serve as "agent memory".

Supports storing memory by `session` to enable multiple conversation threads. Defaults to shared memory when not set. See the [method documentation](../methods#txtai.agent.base.Agent.__call__) for more information.

## method

```yaml
method: code|tool
```

Sets the agent method. Supports either a `code` or `tool` (default) calling agent. A code agent generates Python code and executes that. A tool calling agent generates JSON blocks and calls the agents within those blocks.

Code agents are only supported with the `smolagents` backend.

Additional options can be directly passed. See [CodeAgent](https://huggingface.co/docs/smolagents/main/en/reference/agents#smolagents.CodeAgent) or [ToolCallingAgent](https://huggingface.co/docs/smolagents/main/en/reference/agents#smolagents.ToolCallingAgent) for a list of parameters.

[Read more here](https://huggingface.co/docs/smolagents/main/en/guided_tour).
