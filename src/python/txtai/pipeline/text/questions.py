"""
Questions module
"""

from ..hfmodel import HFModel

# Core library imports
from ...util import Library

torch = Library().torch()


class Questions(HFModel):
    """
    Runs extractive QA for a series of questions and contexts.
    """

    def __init__(self, path=None, quantize=False, gpu=True, batch=64, **kwargs):
        # Default model
        path = path if path else "distilbert-base-cased-distilled-squad"

        # Call parent constructor
        super().__init__(path, quantize, gpu, batch)

        # Load model and tokenizer
        self.model, self.tokenizer = self.load(path, "question-answering", **kwargs)

    def __call__(self, questions, contexts, **kwargs):
        """
        Runs a extractive question-answering model against each question-context pair, finding the best answers.

        Args:
            questions: list of questions
            contexts: list of contexts to pull answers from
            kwargs: additional keyword arguments

        Returns:
            list of answers
        """

        answers = []

        for x, question in enumerate(questions):
            if question and contexts[x]:
                # Tokenize inputs
                tokens = self.tokenizer(question, contexts[x], truncation="only_second", return_tensors="pt").to(self.device)

                # Generate outputs
                with torch.no_grad():
                    outputs = self.model(**tokens)

                # Unpack results
                startlogits, endlogits = (outputs.start_logits, outputs.end_logits) if hasattr(outputs, "start_logits") else outputs

                # Get best span as answer
                start, end = self.span(startlogits[0], endlogits[0], tokens)
                answer = self.answer(contexts[x], tokens, start, end)

                # Calculate span score
                startprob = torch.nn.functional.softmax(startlogits, dim=-1)[0]
                endprob = torch.nn.functional.softmax(endlogits, dim=-1)[0]
                score = startprob[start] * endprob[end]

                # Require score to be at least 0.05
                if score < 0.05:
                    answer = None

                # Add answer
                answers.append(answer)
            else:
                answers.append(None)

        return answers

    def span(self, startlogits, endlogits, tokens):
        """
        Finds the best answer span. This is the (start, end) token pair with the highest combined
        score where the end token doesn't come before the start token and neither token is in the question.

        Args:
            startlogits: start token logits
            endlogits: end token logits
            tokens: tokenized inputs

        Returns:
            (start, end) token indices
        """

        # Answers come from the context, exclude question tokens
        question = torch.tensor([x == 0 for x in tokens.sequence_ids(0)], device=startlogits.device)
        startlogits = startlogits.masked_fill(question, float("-inf"))
        endlogits = endlogits.masked_fill(question, float("-inf"))

        # Score all (start, end) token pairs and exclude pairs that end before they start
        scores = startlogits.unsqueeze(1) + endlogits.unsqueeze(0)
        scores = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).tril(-1), float("-inf"))

        return divmod(scores.argmax().item(), scores.shape[1])

    def answer(self, context, tokens, start, end):
        """
        Extracts an answer snippet from context.

        Args:
            context: context
            tokens: tokenized inputs
            start: start index of answer
            end: end index of answer

        Returns:
            answer
        """

        startword = tokens.token_to_word(start)
        endword = tokens.token_to_word(end)

        # Special tokens, such as the CLS no-answer prediction, have no word mapping.
        if startword is None or endword is None:
            return None

        startindex = tokens.word_to_chars(startword, sequence_index=1)[0]
        endindex = tokens.word_to_chars(endword, sequence_index=1)[1]

        return context[startindex:endindex]
