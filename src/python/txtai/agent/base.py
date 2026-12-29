"""
Agent module
"""

import os

from collections import deque

from jinja2.sandbox import SandboxedEnvironment

from .factory import ProcessFactory


class Agent:
    """
    An agent automatically creates workflows to answer multi-faceted user requests. Agents iteratively prompt and/or interface with tools to
    step through a process and ultimately come to an answer for a request.

    Agents excel at complex tasks where multiple tools and/or methods are required. They incorporate a level of randomness similar to different
    people working on the same task. When the request is simple and/or there is a rule-based process, other methods such as RAG and Workflows
    should be explored.
    """

    def __init__(self, template=None, memory=None, **kwargs):
        """
        Creates a new Agent.

        Args:
            template: optional prompt jinja template, must include {{ text }} and {{ memory }} placeholders
            memory: number of prior outputs to keep as "memory", defaults to None for no memory
            kwargs: arguments to pass to the underlying Agent backend and LLM pipeline instance
        """

        # Ensure backwards compatibility
        if "max_iterations" in kwargs:
            kwargs["max_steps"] = kwargs.pop("max_iterations")

        # Custom instructions
        if "instructions" in kwargs:
            kwargs["instructions"] = self.instructions(kwargs)

        # Create agent process runner
        self.process = ProcessFactory.create(kwargs)

        # Tools dictionary
        self.tools = self.process.tools

        # Agent memory
        self.memory = {}
        self.window = memory

        # Create template
        self.template = SandboxedEnvironment().from_string(
            template
            if template
            else """{{ text }}
{% if memory %}
Use the following conversation history to help answer the question above.

{{ memory }}

If the history is irrelevant, forget it and use other tools to answer the question.
{% endif %}
"""
        )

    def __call__(self, text, maxlength=8192, stream=False, session=None, reset=False, **kwargs):
        """
        Runs an agent loop.

        Args:
            text: instructions to run
            maxlength: maximum sequence length
            stream: stream response if True, defaults to False
            session: session id for stored memory, defaults to None which shares all memory
            reset: clears previously stored memory if True, defaults to False
            kwargs: additional keyword arguments

        Returns:
            result
        """

        # Process parameters
        self.process.model.parameters(maxlength)

        # Create memory, if necessary
        if self.window and (session not in self.memory or reset):
            self.memory[session] = deque(maxlen=self.window)

        # Run agent loop
        output = self.process.run(self.prompt(text, session), stream=stream, **kwargs)

        # Add output to memory, if necessary
        if session in self.memory:
            if stream:
                output = self.memorystream(session, text, output)
            else:
                self.memory[session].append((text, output))

        return output

    def memorystream(self, session, text, output):
        """
        Adds the final output of a streamed run to memory.

        Args:
            session: session id for stored memory
            text: input text
            output: output stream

        Returns:
            output stream
        """

        # Capture the deque before iteration. A reset replaces it even if the stream hasn't started yet.
        return self._memorystream(self.memory[session], text, output)

    @staticmethod
    def _memorystream(memory, text, output):
        # Backends can stream text chunks or steps with a final output.
        chunks = []
        result = None
        for item in output:
            if isinstance(item, str):
                chunks.append(item)
            result = item
            yield item

        # Prefer the final step's output, falling back to streamed text or the raw result.
        answer = getattr(result, "output", None if chunks else result)
        if answer is None and chunks:
            answer = "".join(chunks)

        memory.append((text, answer))

    def stream(self, result):
        """
        Streams text from a streamed result. Text chunks are passed through. Results that stream step
        objects, such as smolagents, use the final answer from the last step.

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

    def prompt(self, text, session):
        """
        Generates the full agent prompt using the input instructions. Adds in agent memory
        if available.

        Args:
            text: instructions to run
            session: session id for stored memory

        Returns:
            formatted instructions
        """

        # pylint: disable=E1133
        memory = []
        if self.memory.get(session):
            # Add memory context
            for request, output in self.memory[session]:
                memory.append(f"User: {request}\nAssistant: {output}")

            memory = "\n\n".join(memory)

        # Command template with memory
        return self.template.render(text=text, memory=memory)

    def instructions(self, config):
        """
        Reads and formats custom instructions. Supports agents.md files.

        Args:
            config: agent configuration

        Returns:
            agent instructions, if any
        """

        # Check if this is a file path (i.e. agents.md)
        path = config.pop("instructions", None)
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                # Read entire file
                return f"\nBelow is a set of general instructions to follow:\n\n{f.read()}"

        return path
