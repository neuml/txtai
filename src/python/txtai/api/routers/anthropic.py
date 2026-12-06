"""
Defines an Anthropic-compatible API endpoint for txtai.

See the following specification for more information:
https://docs.anthropic.com/en/api/messages
"""

import json
import secrets
import string

from typing import List, Optional, Union

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse, StreamingResponse

from .. import application
from ..route import EncodingAPIRoute

router = APIRouter(route_class=EncodingAPIRoute)


@router.post("/v1/messages")
def messages(
    messages: List[dict] = Body(...),
    model: str = Body(...),
    max_tokens: int = Body(...),
    system: Optional[Union[str, List[dict]]] = Body(default=None),
    temperature: Optional[float] = Body(default=None),
    top_p: Optional[float] = Body(default=None),
    top_k: Optional[int] = Body(default=None),
    stop_sequences: Optional[List[str]] = Body(default=None),
    stream: Optional[bool] = Body(default=False),
):
    """
    Runs a Messages API request.

    Args:
        messages: list of messages [{"role": role, "content": content}]
        model: agent name, workflow name, pipeline name or embeddings
        max_tokens: sets the max length to generate
        system: system prompt, as a string or list of text blocks
        temperature: sampling temperature
        top_p: nucleus sampling threshold
        top_k: top-k sampling threshold
        stop_sequences: list of stop sequences
        stream: streams response if True

    Returns:
        message response
    """

    # Messages must not be empty
    if not messages:
        return error("invalid_request_error", "messages must not be empty", 400)

    # Normalize all message content to text
    try:
        texts = [textcontent(message["content"]) for message in messages]
    except (KeyError, TypeError, ValueError) as e:
        return error("invalid_request_error", str(e), 400)

    # Get latest message content as text
    message = texts[-1]

    # Build keyword arguments
    kwargs = {key: value for key, value in [("stream", stream), ("maxlength", max_tokens)] if value}

    # Generation parameters only apply to the default LLM
    params = [("stop", stop_sequences), ("temperature", temperature), ("top_p", top_p), ("top_k", top_k)]
    llmkwargs = {**kwargs, **{key: value for key, value in params if value is not None}}

    # System prompt, only applies to default LLM
    allmessages = [{"role": item["role"], "content": text} for item, text in zip(messages, texts)]
    systemtext = None
    if system:
        if isinstance(system, str):
            systemtext = system
        elif isinstance(system, list):
            try:
                systemtext = textcontent(system)
            except (TypeError, ValueError) as e:
                return error("invalid_request_error", str(e), 400)
        else:
            return error("invalid_request_error", "system must be a string or list of content blocks", 400)

        allmessages = [{"role": "system", "content": systemtext}] + allmessages

    # Agent
    if model in application.get().agents:
        result = application.get().agent(model, message, **kwargs)

    # Embeddings search, generation parameters don't apply
    elif model == "embeddings":
        result = application.get().search(message, 1)[0]["text"]

    # Pipeline, generation parameters don't apply
    elif model in application.get().pipelines and model != "llm":
        result = application.get().pipeline(model, message)

    # Workflow, generation parameters don't apply
    elif model in application.get().workflows:
        result = list(application.get().workflow(model, [message]))[0]

    # Default to running all messages through default LLM
    else:
        result = application.get().pipeline("llm", allmessages, **llmkwargs)

    # Token usage for input
    inputtokens = counttokens("\n".join(texts + ([systemtext] if system else [])))

    # Write response
    if stream:
        return StreamingResponse(StreamingMessagesResponse()(model, result, inputtokens))

    return MessagesResponse()(model, result, inputtokens)


def textcontent(content):
    """
    Extracts text from message content, either a string or a list of content blocks.

    Args:
        content: content string or list of content blocks

    Returns:
        content text
    """

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text.append(block.get("text", ""))
            else:
                raise ValueError("only text content blocks are supported")

        return "".join(text)

    raise ValueError("content must be a string or list of content blocks")


def counttokens(text):
    """
    Counts tokens in text using the LLM tokenizer, if available.
    Falls back to an approximation when no tokenizer is present.

    Args:
        text: input text

    Returns:
        token count
    """

    try:
        tokenizer = application.get().pipelines["llm"].generator.pipeline.tokenizer
        return len(tokenizer(text)["input_ids"])
    except (AttributeError, KeyError, TypeError):
        return max(1, len(text) // 4)


def error(etype, message, status):
    """
    Builds an Anthropic-format error response.

    Args:
        etype: error type
        message: error message
        status: HTTP status code

    Returns:
        error response
    """

    return JSONResponse(status_code=status, content={"type": "error", "error": {"type": etype, "message": message}})


def messageid():
    """
    Builds a message id.

    Returns:
        message id
    """

    return "msg_" + "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(24))


class MessagesResponse:
    """
    Returns a message response object.
    """

    def __call__(self, model, result, inputtokens):
        return {
            "id": messageid(),
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": result}],
            "model": model,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": inputtokens, "output_tokens": counttokens(result)},
        }


class StreamingMessagesResponse:
    """
    Returns a streaming message response object.
    """

    def __call__(self, model, result, inputtokens):
        # All events of a response share the same id
        uid = messageid()

        # Message start event
        yield self.event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": uid,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": inputtokens, "output_tokens": 0},
                },
            },
        )

        # Content block start event
        yield self.event(
            "content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
        )

        # Send a string result as a single chunk
        outputtokens = 0
        for chunk in [result] if isinstance(result, str) else result:
            outputtokens += counttokens(chunk)
            yield self.event(
                "content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": chunk}}
            )

        # Content block stop event
        yield self.event("content_block_stop", {"type": "content_block_stop", "index": 0})

        # Message delta event
        yield self.event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": outputtokens},
            },
        )

        # Message stop event
        yield self.event("message_stop", {"type": "message_stop"})

    def event(self, name, data):
        """
        Builds a server-sent event for a message event.

        Args:
            name: event name
            data: event data

        Returns:
            server-sent event
        """

        return "event: " + name + "\ndata: " + json.dumps(data) + "\n\n"
