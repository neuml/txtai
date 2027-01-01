"""
Defines an Anthropic Messages API-compatible endpoint for txtai.

See the following specification for more information:
https://docs.anthropic.com/en/api/messages
"""

import uuid
import json

from typing import List, Optional, Union

from fastapi import APIRouter, Body
from fastapi.responses import StreamingResponse

from .. import application
from ..route import EncodingAPIRoute

router = APIRouter(route_class=EncodingAPIRoute)


@router.post("/v1/messages")
def create(
    messages: List[dict] = Body(...),
    model: str = Body(...),
    max_tokens: Optional[int] = Body(default=None),
    system: Optional[Union[str, List[dict]]] = Body(default=None),
    stream: Optional[bool] = Body(default=False),
):
    """
    Runs a messages request.

    Args:
        messages: list of messages [{"role": role, "content": content}], content is a string or a list of content blocks
        model: agent name, workflow name, pipeline name or embeddings
        max_tokens: sets the max length to generate
        system: optional system prompt, string or list of text content blocks
        stream: streams response if True

    Returns:
        message
    """

    # Build keyword arguments
    kwargs = {key: value for key, value in [("stream", stream), ("maxlength", max_tokens)] if value}

    # Get latest message
    message = text(messages[-1]["content"])

    # Agent
    if model in application.get().agents:
        result = application.get().agent(model, message, **kwargs)
        if stream:
            result = application.get().agents[model].stream(result)

    # Embeddings search, generation parameters don't apply
    elif model == "embeddings":
        results = application.get().search(message, 1)
        result = results[0]["text"] if results else ""

    # Pipeline
    elif model in application.get().pipelines and model != "llm":
        result = application.get().pipeline(model, message, **kwargs)

    # Workflow, generation parameters don't apply
    elif model in application.get().workflows:
        results = list(application.get().workflow(model, [message]))
        result = results[0] if results else ""

    # Default to running all messages through default LLM
    else:
        # The system prompt is a top-level parameter, add it as the first message
        chat = [{"role": "system", "content": text(system)}] if system else []
        chat += [{"role": x["role"], "content": text(x["content"])} for x in messages]

        result = application.get().pipeline("llm", chat, **kwargs)

    # Write response
    if stream:
        return StreamingResponse(StreamingMessageResponse()(model, result), media_type="text/event-stream")

    return MessageResponse()(model, result)


def text(content):
    """
    Extracts text from message content. Content is either a string or a list of content blocks.

    Args:
        content: message content

    Returns:
        text
    """

    if isinstance(content, str):
        return content

    return "\n".join(block["text"] for block in content if block.get("type") == "text")


class MessageResponse:
    """
    Returns a message response object.
    """

    def __call__(self, model, result):
        return {
            "id": f"msg_{uuid.uuid4().hex}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": result}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }


class StreamingMessageResponse:
    """
    Returns a streaming message response object.
    """

    def __call__(self, model, result):
        # Start message with an empty content list
        message = MessageResponse()(model, "")
        message.update({"content": [], "stop_reason": None})
        yield self.event("message_start", {"message": message})

        # Single text content block
        yield self.event("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}})

        # Send a string result as a single chunk
        for chunk in [result] if isinstance(result, str) else result:
            yield self.event("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": chunk}})

        yield self.event("content_block_stop", {"index": 0})

        # Final events signal the end of the response
        yield self.event("message_delta", {"delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 0}})
        yield self.event("message_stop", {})

    def event(self, name, data):
        """
        Builds a server-sent event.

        Args:
            name: event type
            data: event data

        Returns:
            server-sent event
        """

        return f"event: {name}\ndata: " + json.dumps({"type": name, **data}) + "\n\n"
