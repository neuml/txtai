"""
Hugging Face module
"""

from threading import Thread

from ...models import Models

from ..hfmodel import HFModel
from ..hfpipeline import HFPipeline

from .generation import Generation

# Core library imports
from ...util import Library

transformers = Library().transformers()


class HFGeneration(Generation):
    """
    Hugging Face Transformers generative model.
    """

    def __init__(self, path, template=None, **kwargs):
        # Call parent constructor
        super().__init__(path, template, **kwargs)

        # Create HuggingFace LLM pipeline
        self.llm = HFLLM(path, **kwargs)

    def ischat(self):
        return self.llm.ischat()

    def isvision(self):
        return self.llm.isvision()

    def stream(self, texts, maxlength, stream, stop, **kwargs):
        yield from self.llm(texts, maxlength=maxlength, stream=stream, stop=stop, **kwargs)

    def clean(self, prompt, result, stripthink):
        text = super().clean(prompt, result, stripthink)

        # Query translation models such as t5-small-txtsql need this rule, same as Query.clean
        return text.replace("$=", "<=") if self.llm.pipeline.task == "text2text-generation" else text


class HFLLM(HFPipeline):
    """
    Hugging Face Transformers large language model (LLM) pipeline. This pipeline autodetects if the model path
    is a text generation or sequence to sequence model.
    """

    def __init__(self, path=None, quantize=False, gpu=True, model=None, task=None, **kwargs):
        task = self.task(path, task, **kwargs)

        if task == "text2text-generation":
            # Backwards compatible sequences pipeline
            self.pipeline = SequencesPipeline(path, quantize, gpu)
        else:
            # Supported transformers pipeline
            super().__init__(task, path, quantize, gpu, model, **kwargs)

        # Load tokenizer, if necessary
        self.pipeline.tokenizer = self.pipeline.tokenizer if self.pipeline.tokenizer else Models.tokenizer(path, **kwargs)

    def __call__(self, text, prefix=None, maxlength=512, workers=0, stream=False, stop=None, **kwargs):
        """
        Generates content. Supports the following input formats:

          - String or list of strings (instruction-tuned models must follow chat templates)
          - List of dictionaries with `role` and `content` key-values or lists of lists

        Args:
            text: text|list
            prefix: optional prefix to prepend to text elements
            maxlength: maximum sequence length
            workers: number of concurrent workers to use for processing data, defaults to 0
            stream: stream response if True, defaults to False
            stop: list of stop strings
            kwargs: additional generation keyword arguments

        Returns:
            generated content
        """

        # List of texts
        texts = text if isinstance(text, list) else [text]

        # Add prefix, if necessary
        if prefix:
            texts = [f"{prefix}{x}" for x in texts]

        # Combine all keyword arguments
        args, kwargs = self.parameters(texts, maxlength, workers, stop, **kwargs)

        # Stream response
        if stream:
            return StreamingResponse(self.pipeline, texts, stop, **kwargs)()

        # Run pipeline and extract generated text
        results = [self.extract(result) for result in self.pipeline(*args, **kwargs)]

        return results[0] if isinstance(text, str) else results

    def ischat(self):
        """
        Returns True if this model supports chat.

        Returns:
            True if this a chat model
        """

        return self.pipeline.tokenizer.chat_template is not None

    def isvision(self):
        """
        Returns True if this model supports vision.

        Returns:
            True if this is a vision model
        """

        return isinstance(self.pipeline.model, transformers.AutoModelForImageTextToText)

    def parameters(self, texts, maxlength, workers, stop, **kwargs):
        """
        Builds a list of arguments and a combined parameter dictionary to use as keyword arguments.

        Args:
            texts: input texts
            maxlength: maximum sequence length
            workers: number of concurrent workers to use for processing data, defaults to 0
            stop: list of stop strings
            kwargs: additional generation keyword arguments

        Returns:
            args, kwargs
        """

        # Set defaults and get underlying model
        defaults, model = {"max_length": maxlength, "max_new_tokens": None, "num_workers": workers}, self.pipeline.model

        # Set parameters for vision models and return
        if self.pipeline.task == "image-text-to-text":
            # Maxlength has to be large enough to accommodate images
            defaults["max_length"] = max(maxlength, 2048)

            # Set default token id
            tokenid = model.generation_config.pad_token_id
            model.generation_config.pad_token_id = tokenid if tokenid else model.generation_config.eos_token_id

            # Vision models take all arguments as keyword arguments
            return [], {**{"text": texts, "truncation": True}, **defaults, **kwargs}

        # Add pad token if it's missing from model config
        if not model.config.pad_token_id:
            tokenid = model.config.eos_token_id
            tokenid = tokenid[0] if isinstance(tokenid, list) else tokenid

            # Set pad_token_id parameter
            defaults["pad_token_id"] = tokenid

            # Update tokenizer for batching
            if "batch_size" in kwargs and self.pipeline.tokenizer.pad_token_id is None:
                self.pipeline.tokenizer.pad_token_id = tokenid
                self.pipeline.tokenizer.padding_side = "left"

        # Set stop strings and the tokenizer they require
        if stop:
            defaults["stop_strings"] = stop
            defaults["tokenizer"] = self.pipeline.tokenizer

        return [texts], {**defaults, **kwargs}

    def extract(self, result):
        """
        Extracts generated content from a pipeline result.

        Args:
            result: pipeline result

        Returns:
            generated content
        """

        # Extract output from list, if necessary
        result = result[0] if isinstance(result, list) else result
        text = result["generated_text"]
        return text[-1]["content"] if isinstance(text, list) else text

    def task(self, path, task, **kwargs):
        """
        Get the pipeline task name.

        Args:
            path: model path input
            task: task name
            kwargs: optional additional keyword arguments

        Returns:
            pipeline task name
        """

        # Mapping from txtai to Hugging Face pipeline tasks
        mapping = {"language-generation": "text-generation", "sequence-sequence": "text2text-generation", "vision": "image-text-to-text"}

        # Attempt to resolve task
        if path and not task:
            task = Models.task(path, **kwargs)

        # Map to Hugging Face task. Default to text2text-generation pipeline when task not resolved.
        return mapping.get(task, "text2text-generation")


class Generator(HFLLM):
    """
    Generates content with a causal language model.
    """

    def __init__(self, path=None, quantize=False, gpu=True, model=None, **kwargs):
        super().__init__(path, quantize, gpu, model, "language-generation", **kwargs)


class Sequences(HFLLM):
    """
    Generates content with a sequence-sequence model.
    """

    def __init__(self, path=None, quantize=False, gpu=True, model=None, **kwargs):
        super().__init__(path, quantize, gpu, model, "sequence-sequence", **kwargs)


class StreamingResponse:
    """
    Generates content as a streaming response.
    """

    def __init__(self, pipeline, texts, stop, **kwargs):
        # Create streamer
        self.stream = transformers.TextIteratorStreamer(pipeline.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=5)
        kwargs["streamer"] = self.stream
        kwargs["stop_strings"] = stop

        def generate():
            try:
                pipeline(texts, **kwargs)
            except Exception as error:  # pylint: disable=broad-exception-caught
                if self.closed:
                    raise

                # Wake a caller waiting for the failed prompt's end marker.
                self.error = error
                self.stream.text_queue.put(self.stream.stop_signal)

        # Create thread
        self.closed, self.error = False, None
        self.thread = Thread(target=generate)

        # Store number of inputs
        self.length = len(texts)

    def __call__(self):
        # Start the process
        self.thread.start()

        return self

    def __iter__(self):
        for _ in range(self.length):
            yield from self.stream
            # A later prompt may already have buffered text.
            if self.error is not None and self.stream.text_queue.empty():
                break

        self.closed = True
        if self.error is not None:
            error, self.error = self.error, None
            raise error


class SequencesPipeline(HFModel):
    """
    Backwards compatible pipeline to continue supporting Sequences LLM generation
    """

    def __init__(self, path=None, quantize=False, gpu=True, batch=64, **kwargs):
        # Default model
        path = path if path else "google-t5/t5-base"

        # Call parent constructor
        super().__init__(path, quantize, gpu, batch)

        # Text2Text Generation model
        self.model, self.tokenizer = self.load(path, "text2text-generation", **kwargs)

        # Set pipeline task
        self.task = "text2text-generation"

    def __call__(self, texts, **kwargs):
        # Remove unused args
        for x in ["num_workers"]:
            kwargs.pop(x, None)

        results = []
        for text in self.generate(texts, **kwargs):
            results.append({"generated_text": text})

        return results

    def generate(self, inputs, **kwargs):
        """
        Generates outputs.

        Args:
            inputs: tokenized input
            kwargs: additional keyword arguments

        Returns:
            generated output
        """

        # Run one input at a time by default, same as Transformers pipelines
        size, truncation = kwargs.pop("batch_size", 1), kwargs.pop("truncation", False)

        results = []
        for batch in self.batch(inputs, size):
            # Tokenize inputs, only pad when there are multiple inputs since not all tokenizers have a pad token
            tokens = self.tokenizer(batch, padding=len(batch) > 1, truncation=truncation, return_tensors="pt").to(self.device)

            # Generate outputs
            outputs = self.model.generate(**tokens, **kwargs)

            # Decode outputs
            results.extend(self.tokenizer.decode(x, skip_special_tokens=True) for x in outputs)

        return results
