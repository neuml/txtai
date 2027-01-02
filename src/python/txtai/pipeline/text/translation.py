"""
Translation module
"""

# Conditional import
try:
    from staticvectors import StaticVectors

    STATICVECTORS = True
except ImportError:
    STATICVECTORS = False

from ...models import Models
from ..hfmodel import HFModel

# Core library imports
from ...util import Library

huggingface_hub = Library().huggingface_hub()


class Translation(HFModel):
    """
    Translates text from source language into target language.
    """

    # Default language detection model
    DEFAULT_LANG_DETECT = "neuml/language-id-quantized"

    def __init__(self, path=None, quantize=False, gpu=True, batch=64, langdetect=None, findmodels=True):
        """
        Constructs a new language translation pipeline.

        Args:
            path: optional path to model, accepts Hugging Face model hub id or local path,
                  uses default model for task if not provided
            quantize: if model should be quantized, defaults to False
            gpu: True/False if GPU should be enabled, also supports a GPU device id
            batch: batch size used to incrementally process content
            langdetect: set a custom language detection function, method must take a list of strings and return
                        language codes for each, uses default language detector if not provided
            findmodels: True/False if the Hugging Face Hub will be searched for source-target translation models
        """

        # Call parent constructor
        super().__init__(path if path else "facebook/m2m100_418M", quantize, gpu, batch)

        # Language detection
        self.detector = None
        self.langdetect = langdetect
        self.findmodels = findmodels

        # Language models
        self.models = {}
        self.ids = None

    def __call__(self, texts, target="en", source=None, showmodels=False):
        """
        Translates text from source language into target language.

        This method supports texts as a string or a list. If the input is a string,
        the return type is string. If text is a list, the return type is a list.

        Args:
            texts: text|list
            target: target language code, defaults to "en"
            source: source language code, detects language if not provided
            showmodels: return (text, language, model) tuples, with model set to None when no translation is needed

        Returns:
            list of translated text
        """

        values = [texts] if not isinstance(texts, list) else texts

        # Detect source languages
        languages = self.detect(values) if not source else [source] * len(values)
        unique = set(languages)

        # Build a dict from language to list of (index, text)
        langdict = {}
        for x, lang in enumerate(languages):
            if lang not in langdict:
                langdict[lang] = []
            langdict[lang].append((x, values[x]))

        results = {}
        for language in unique:
            # Get all indices and text values for a language
            inputs = langdict[language]

            # Translate text in batches
            outputs = []
            for chunk in self.batch([text for _, text in inputs], self.batchsize):
                outputs.extend(self.translate(chunk, language, target, showmodels))

            # Store output value
            for y, (x, _) in enumerate(inputs):
                if showmodels:
                    model, op = outputs[y]
                    results[x] = (op.strip(), language, model)
                else:
                    results[x] = outputs[y].strip()

        # Return results in same order as input
        results = [results[x] for x in sorted(results)]
        return results[0] if isinstance(texts, str) else results

    def modelids(self):
        """
        Runs a query to get a list of available language models from the Hugging Face API.

        Returns:
            list of source-target language model ids
        """

        ids = [x.id for x in huggingface_hub.hf_api.HfApi().list_models(author="Helsinki-NLP")] if self.findmodels else []
        return set(ids)

    def detect(self, texts):
        """
        Detects the language for each element in texts.

        Args:
            texts: list of text

        Returns:
            list of languages
        """

        # Default detector
        if not self.langdetect or isinstance(self.langdetect, str):
            return self.defaultdetect(texts)

        # Call external language detector
        return self.langdetect(texts)

    def defaultdetect(self, texts):
        """
        Default language detection model.

        Args:
            texts: list of text

        Returns:
            list of languages
        """

        if not self.detector:
            if not STATICVECTORS:
                raise ImportError('Language detection is not available - install "pipeline" extra to enable')

            # Get model path
            path = self.langdetect if self.langdetect else Translation.DEFAULT_LANG_DETECT

            # Load language detection model
            self.detector = StaticVectors(path)

        # Transform texts to format expected by language detection model
        texts = [x.lower().replace("\n", " ").replace("\r\n", " ") for x in texts]

        # Detect languages
        return [x[0][0] for x in self.detector.predict(texts)]

    def translate(self, texts, source, target, showmodels=False):
        """
        Translates text from source to target language.

        Args:
            texts: list of text
            source: source language code
            target: target language code

        Returns:
            list of translated text
        """

        # Return original if already in target language or no text has content to translate
        if source == target or not any(text.strip() for text in texts):
            return [(None, text) for text in texts] if showmodels else texts

        # Load model and tokenizer
        path, model, tokenizer = self.lookup(source, target)

        model.to(self.device)
        indices = None
        maxlength = Models.maxlength(model, tokenizer)

        with self.context():
            if hasattr(tokenizer, "lang_code_to_id"):
                source = self.langid(tokenizer.lang_code_to_id, source)
                target = self.langid(tokenizer.lang_code_to_id, target)

                tokenizer.src_lang = source
                tokens, indices = self.tokenize(tokenizer, texts)

                translated = model.generate(**tokens, forced_bos_token_id=tokenizer.lang_code_to_id[target], max_length=maxlength)
            else:
                # NLLB tokenizers only have language codes as special tokens
                languages = tokenizer.extra_special_tokens if hasattr(tokenizer, "src_lang") else []
                params = {"forced_bos_token_id": tokenizer.convert_tokens_to_ids(target)} if target in languages else {}

                if source in languages:
                    # Restore default source language after tokenizing, tokenizers are cached
                    default, tokenizer.src_lang = tokenizer.src_lang, source
                    tokens, indices = self.tokenize(tokenizer, texts)
                    tokenizer.src_lang = default
                else:
                    tokens, indices = self.tokenize(tokenizer, texts)

                translated = model.generate(**tokens, **params, max_length=maxlength)

        # Decode translations
        translated = tokenizer.batch_decode(translated, skip_special_tokens=True)

        # Combine translations - handle splits on newlines and large text from tokenizer
        results = {}
        for x, i in enumerate(indices):
            if i in results:
                if showmodels:
                    # Concatenate text portion of (path, text) tuple
                    prev = results[i]
                    results[i] = (prev[0], prev[1] + " " + translated[x])
                else:
                    results[i] += " " + translated[x]
            else:
                results[i] = (path, translated[x]) if showmodels else translated[x]

        # Return text without content (empty or only whitespace) as is
        return [results[x] if x in results else (None, text) if showmodels else text for x, text in enumerate(texts)]

    def lookup(self, source, target):
        """
        Retrieves a translation model for source->target language. This method caches each model loaded.

        Args:
            source: source language code
            target: target language code

        Returns:
            (model, tokenizer)
        """

        # Determine best translation model to use, load if necessary and return
        path = self.modelpath(source, target)
        if path not in self.models:
            self.models[path] = self.load(path, "text2text-generation", use_safetensors=True, revision=self.revision(path))

        return (path,) + self.models[path]

    def revision(self, path):
        """
        Finds an open safetensors PR for Helsinki-NLP models when missing from main.

        Args:
            path: model path

        Returns:
            revision string
        """

        rev = "main"
        api = huggingface_hub.hf_api.HfApi()

        if isinstance(path, str) and path.startswith("Helsinki-NLP/") and not api.file_exists(path, "model.safetensors"):
            for pr in api.get_repo_discussions(path, discussion_type="pull_request", discussion_status="open"):
                if pr.author == "SFconvertbot" and "safetensors" in pr.title.lower():
                    rev = f"refs/pr/{pr.num}"
                    break

        return rev

    def modelpath(self, source, target):
        """
        Derives a translation model path given source and target languages.

        Args:
            source: source language code
            target: target language code

        Returns:
            model path
        """

        # Lazy load model ids
        if self.ids is None:
            self.ids = self.modelids()

        # First try direct model
        template = "Helsinki-NLP/opus-mt-%s-%s"
        path = template % (source, target)
        if path in self.ids:
            return path

        # Use multi-language - english model
        if self.findmodels and target == "en":
            return template % ("mul", target)

        # Default model if no suitable model found
        return self.path

    def langid(self, languages, target):
        """
        Searches a list of languages for a prefix match on target.

        Args:
            languages: list of languages
            target: target language code

        Returns:
            best match or None if no match found
        """

        for lang in languages:
            if lang.startswith(target):
                return lang

        return None
