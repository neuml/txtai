"""
Route module
"""

import json

from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute

from .responses import ResponseFactory, MessagePackResponse


def streamtext(result):
    """
    Converts a streamed result to text. Text chunks are passed through. Results that stream step
    objects, such as smolagents, return the final answer from the last step.

    Args:
        result: streamed result

    Returns:
        streamed text
    """

    if isinstance(result, str):
        yield result
        return

    final, streamed = None, False
    for chunk in result:
        if isinstance(chunk, str):
            streamed = True
            yield chunk
        else:
            final = chunk

    if final is not None and not streamed:
        output = getattr(final, "output", None)
        if output is not None:
            yield output if isinstance(output, str) else str(output)


class EncodingAPIRoute(APIRoute):
    """
    Extended APIRoute that encodes responses based on HTTP Accept header.
    """

    def get_route_handler(self):
        """
        Resolves a response class based on the HTTP Accept header.

        Returns:
            route handler function
        """

        # Get handle to the original route handler
        original = super().get_route_handler()

        async def handler(request):
            # Target response class
            target = ResponseFactory.create(request)
            request.state.response_class = target

            # Get response
            response = await original(request)

            # Force MessagePackResponse when it's requested and response type doesn't match
            return (
                target(
                    content=json.loads(response.body),
                    status_code=response.status_code,
                    headers={k: v for k, v in response.headers.items() if k.lower() not in ["content-length", "content-type"]},
                )
                if not isinstance(response, (target, StreamingResponse)) and target == MessagePackResponse
                else response
            )

        return handler
