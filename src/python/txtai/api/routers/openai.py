"""
Defines an OpenAI-compatible API endpoint for txtai.

See the following specification for more information:
https://github.com/openai/openai-openapi
"""

import uuid
import json
import time

from typing import List, Optional, Union

from fastapi import APIRouter, Body, Form, UploadFile
from fastapi.responses import PlainTextResponse, Response, StreamingResponse

from .. import application
from ..route import EncodingAPIRoute

router = APIRouter(route_class=EncodingAPIRoute)


# pylint: disable=W0622
@router.post("/v1/chat/completions")
def chat(
    messages: List[dict] = Body(...),
    model: str = Body(...),
    max_completion_tokens: Optional[int] = Body(default=None),
    max_tokens: Optional[int] = Body(default=None),
    stream: Optional[bool] = Body(default=False),
):
    """
    Runs a chat completion request.

    Args:
        messages: list of messages [{"role": role, "content": content}], content is a string or a list of content parts
        model: agent name, workflow name, pipeline name or embeddings
        max_completion_tokens: sets the max length to generate
        max_tokens: deprecated alias for max_completion_tokens, only used when max_completion_tokens isn't set
        stream: streams response if True

    Returns:
        chat completion
    """

    # Build keyword arguments. Many OpenAI clients still send the deprecated max_tokens parameter.
    maxlength = max_completion_tokens if max_completion_tokens else max_tokens
    kwargs = {key: value for key, value in [("stream", stream), ("maxlength", maxlength)] if value}

    # Get latest message
    message = extract(messages[-1].get("content"))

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
        result = application.get().pipeline("llm", messages, **kwargs)

    # Write response
    if stream:
        return StreamingResponse(StreamingChatResponse()(model, result), media_type="text/event-stream")

    return ChatResponse()(model, result)


def extract(content):
    """
    Extracts text from OpenAI content parts while preserving strings and structured JSON values.

    Args:
        content: message content

    Returns:
        extracted text or original content
    """

    if (
        isinstance(content, list)
        and content
        and all(isinstance(part, dict) and "type" in part for part in content)
        and any(part.get("type") == "text" and isinstance(part.get("text"), str) for part in content)
    ):
        return "\n".join(part["text"] for part in content if part.get("type") == "text" and isinstance(part.get("text"), str))

    return content


@router.post("/v1/embeddings")
def embeddings(input: Union[str, List[str]] = Body(...), model: str = Body(...)):
    """
    Creates an embeddings vector for the input text.

    Args:
        input: text|list
        model: model name

    Returns:
        list of embeddings vectors
    """

    # Convert to embeddings
    result = application.get().batchtransform([input] if isinstance(input, str) else input)

    # Build and return response
    data = []
    for index, embedding in enumerate(result):
        data.append({"object": "embedding", "embedding": embedding, "index": index})

    return {"object": "list", "data": data, "model": model}


@router.post("/v1/audio/speech")
def speech(input: str = Body(...), voice: str = Body(...), response_format: Optional[str] = Body(default="mp3")):
    """
    Generates speech for the input text.

    Args:
        input: input text
        voice: speaker name
        response_format: audio encoding format, defaults to mp3

    Returns:
        audio data
    """

    # Convert to audio
    audio = application.get().pipeline("texttospeech", input, speaker=voice, encoding=response_format)

    # Write audio
    return Response(audio)


@router.post("/v1/audio/transcriptions")
def transcribe(file: UploadFile, language: Optional[str] = Form(default=None), response_format: Optional[str] = Form(default="json")):
    """
    Transcribes audio to text.

    Args:
        file: audio input file
        language: language of input audio
        response_format: output format (json or text)

    Returns:
        transcribed text
    """

    # Transcribe
    text = application.get().pipeline("transcription", file.file, language=language, task="transcribe")
    return PlainTextResponse(text) if response_format == "text" else {"text": text}


@router.post("/v1/audio/translations")
def translate(
    file: UploadFile,
    response_format: Optional[str] = Form(default="json"),
):
    """
    Translates audio to English.

    Args:
        file: audio input file
        response_format: output format (json or text)

    Returns:
        translated text
    """

    # Transcribe and translate to English
    text = application.get().pipeline("transcription", file.file, language="English", task="translate")
    return PlainTextResponse(text) if response_format == "text" else {"text": text}


class ChatResponse:
    """
    Returns a chat response object.
    """

    def __call__(self, model, result):
        return {
            "id": str(uuid.uuid4()),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result}, "finish_reason": "stop"}],
        }


class StreamingChatResponse:
    """
    Returns a streaming chat response object.
    """

    def __call__(self, model, result):
        # All chunks of a response share the same id and creation time
        uid, created = str(uuid.uuid4()), int(time.time())

        # Send a string result as a single chunk
        for chunk in [result] if isinstance(result, str) else result:
            yield self.chunk(uid, created, model, {"content": chunk}, None)

        # Final chunk signals the end of the response
        yield self.chunk(uid, created, model, {}, "stop")

        yield "data: [DONE]\n\n"

    def chunk(self, uid, created, model, delta, reason):
        """
        Builds a server-sent event for a single chat completion chunk.

        Args:
            uid: response id
            created: response creation time in seconds
            model: model name
            delta: chunk content
            reason: finish reason, None until the final chunk

        Returns:
            server-sent event
        """

        data = {
            "id": uid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        }

        return "data: " + json.dumps(data) + "\n\n"
