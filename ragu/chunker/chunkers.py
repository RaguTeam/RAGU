import nltk
import numpy as np
from bisect import bisect_right
from collections.abc import Sequence

from typing import Callable
from razdel import sentenize
from tqdm import tqdm
from typing_extensions import override

from ragu.chunker.base_chunker import BaseChunker
from ragu.chunker.types import Chunk
from ragu.utils.ragu_utils import compute_mdhash_id


class SimpleChunker(BaseChunker):
    """
    A simple chunker that splits text into fixed-size overlapping chunks.
    """

    def __init__(self, max_chunk_size: int, overlap: int = 0) -> None:
        """
        Initializes the simple chunker.

        :param max_chunk_size: Maximum chunk size in characters.
        :param overlap: Number of overlapping characters between consecutive chunks.
        :raises ValueError: If the size is not positive or overlap is outside
            ``0 <= overlap < max_chunk_size``.
        """
        super().__init__()
        if not isinstance(max_chunk_size, int) or max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be a positive integer")
        if not isinstance(overlap, int) or not 0 <= overlap < max_chunk_size:
            raise ValueError("overlap must satisfy 0 <= overlap < max_chunk_size")
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap

    @override
    def split(self, documents: str | Sequence[str]) -> list[Chunk]:
        """
        Splits documents into fixed-size overlapping chunks.

        :param documents: A single document or a sequence of documents.
        :return: List of text chunks.
        """

        if isinstance(documents, str):
            documents = [documents]

        all_chunks: list[Chunk] = []
        for doc_idx, document in enumerate(tqdm(documents, desc="Splitting documents")):
            sentences = [chunk.text for chunk in sentenize(document) if chunk.text.strip()]
            chunks = self._split_sentences(sentences)

            # TODO: add doc_id from Document class, do not calculate it here
            doc_id = compute_mdhash_id(document)

            for i, text in enumerate(chunks):
                all_chunks.append(
                    Chunk(content=text, chunk_order_idx=i, doc_id=doc_id)
                )

        return all_chunks

    def _split_sentences(self, sentences: list[str]) -> list[str]:
        """Prefer sentence and word boundaries while keeping overlap in budget."""
        text = " ".join(sentences)
        sentence_ends: list[int] = []
        offset = 0
        for sentence in sentences:
            sentence_ends.append(offset + len(sentence))
            offset += len(sentence) + 1

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self.max_chunk_size, len(text))
            if end < len(text):
                index = bisect_right(sentence_ends, end) - 1
                minimum_end = start + self.overlap
                if index >= 0 and sentence_ends[index] > minimum_end:
                    end = sentence_ends[index]
                else:
                    word_end = end
                    while word_end > minimum_end and not text[word_end].isspace():
                        word_end -= 1
                    if word_end > minimum_end:
                        end = word_end
            if content := text[start:end].strip():
                chunks.append(content)
            if end == len(text):
                break
            start = end - self.overlap
            while start < len(text) and text[start].isspace():
                start += 1
        return chunks


class SemanticTextChunker(BaseChunker):
    """
    A semantic chunker that splits text into coherent chunks
    based on sentence boundaries and semantic similarity.
    """

    def __init__(
        self,
        model_name: str,
        max_chunk_size: int,
        device: str = "cuda:0",
    ) -> None:
        """
        Initializes the semantic chunker.

        :param model_name: Name of the sentence-transformer model.
        :param max_chunk_size: Maximum number of tokens per chunk.
        :param device: Device for model execution.
        :raises ValueError: If the token budget is not a positive integer.
        """
        super().__init__()
        if not isinstance(max_chunk_size, int) or max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be a positive integer")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            print(e)
            raise ImportError(
                "Please install 'sentence_transformers' for SemanticTextChunker:\n"
                "    pip install sentence_transformers"
                "Or install RAGU 'local' package (pip install graph_ragu[local]) "
            )

        self.model = SentenceTransformer(model_name).to(device)
        self.model.eval()
        self.max_chunk_size = max_chunk_size

    @staticmethod
    def _sentenize(text: str) -> list[str]:
        """
        Splits text into sentences.
        """
        return [chunk.text for chunk in sentenize(text)]

    def _embed(self, texts: list[str]) -> np.ndarray:
        """
        Computes embeddings for a list of sentences.
        """
        embeddings = self.model.encode(
            texts, convert_to_tensor=True, show_progress_bar=False
        )
        return embeddings.cpu().numpy()

    @staticmethod
    def _compute_similarities(embeddings: np.ndarray) -> np.ndarray:
        """
        Computes cosine similarities between consecutive embeddings.
        """
        if len(embeddings) < 2:
            return np.array([])
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = np.divide(
            embeddings, norms, out=np.zeros_like(embeddings, dtype=float), where=norms != 0,
        )
        sims = np.sum(normalized[:-1] * normalized[1:], axis=1)
        return sims

    def _merge_sentences(self, sentences: list[str], similarities: np.ndarray) -> list[str]:
        """
        Group adjacent sentences within the untruncated token budget.
        """
        chunks: list[str] = []
        pending = [(0, len(sentences))]
        while pending:
            start, end = pending.pop()
            if end - start < 2:
                chunks.extend(sentences[start:end])
                continue

            text = " ".join(sentences[start:end])
            n_tokens = len(self.model.tokenizer.encode(
                text, add_special_tokens=True, truncation=False,
            ))
            if n_tokens <= self.max_chunk_size:
                chunks.append(text)
                continue

            split = start + int(np.argmin(similarities[start:end - 1])) + 1
            pending.extend([(split, end), (start, split)])
        return chunks

    @override
    def split(self, documents: str | Sequence[str]) -> list[Chunk]:
        """
        Splits input documents into semantically coherent chunks.

        :param documents: A single document or a sequence of documents.
        :return: List of `Chunk` objects with content and IDs.
        """
        if isinstance(documents, str):
            documents = [documents]

        all_chunks: list[Chunk] = []

        for doc_idx, document in enumerate(tqdm(documents, desc="Splitting documents semantically")):
            sentences = [sentence for sentence in self._sentenize(document) if sentence.strip()]
            if not sentences:
                continue

            embeddings = self._embed(sentences)
            similarities = self._compute_similarities(embeddings)
            merged_chunks = self._merge_sentences(sentences, similarities)
            bounded_chunks = [
                part for text in merged_chunks for part in self._split_long_chunk(text)
            ]

            # TODO: add doc_id from Document class, do not calculate it here
            doc_id = compute_mdhash_id(document)
            for i, text in enumerate(bounded_chunks):
                all_chunks.append(
                    Chunk(content=text, chunk_order_idx=i, doc_id=doc_id)
                )

        return all_chunks

    def _split_long_chunk(self, text: str) -> list[str]:
        """Split oversized text at word boundaries, then at Unicode characters."""
        def token_count(value: str) -> int:
            return len(self.model.tokenizer.encode(
                value, add_special_tokens=True, truncation=False,
            ))

        if token_count(text) <= self.max_chunk_size:
            return [text]

        chunks: list[str] = []
        start = 0
        while start < len(text):
            while start < len(text) and text[start].isspace():
                start += 1
            if start == len(text):
                break
            low, high, end = start + 1, len(text), start
            while low <= high:
                middle = (low + high) // 2
                if token_count(text[start:middle].strip()) <= self.max_chunk_size:
                    end = middle
                    low = middle + 1
                else:
                    high = middle - 1
            if end == start:
                # Completing a BPE or WordPiece token can reduce the token count.
                # Binary search can therefore miss every fitting prefix.
                for candidate in range(start + 1, len(text) + 1):
                    if token_count(text[start:candidate].strip()) <= self.max_chunk_size:
                        end = candidate
                        break
                if end == start:
                    raise ValueError("max_chunk_size cannot fit any text prefix with special tokens")

            if end < len(text):
                boundary = end
                while boundary > start and not text[boundary].isspace():
                    boundary -= 1
                if boundary > start and token_count(text[start:boundary].strip()) <= self.max_chunk_size:
                    end = boundary
            chunks.append(text[start:end].strip())
            start = end
        return chunks


class SmartSemanticChunker(BaseChunker):
    """
    A smart semantic chunker using a reranker-based algorithm to prepare a long document for retrieval augmented generation.

    For more information, see https://github.com/bond005/smart_chunker/tree/main
    """

    def __init__(
        self,
        reranker_name: str = "BAAI/bge-reranker-v2-m3",
        newline_as_separator: bool = False,
        sentence_tokenizer: Callable[[str], list[str]] = nltk.sent_tokenize,
        word_tokenizer: Callable[[str], list[str]] = nltk.wordpunct_tokenize,
        device: str = "cuda:0",
        max_chunk_length: int = 250,
        minibatch_size: int = 8,
        verbose: bool = False,
    ) -> None:
        """
        Initializes the smart semantic chunker.

        :param reranker_name: Model name used for semantic reranking.
        :param newline_as_separator: Whether to split text by newlines.
        :param sentence_tokenizer: Function to tokenize sentences.
        :param word_tokenizer: Function to tokenize words.
        :param device: Device for computation.
        :param max_chunk_length: Maximum number of tokens per chunk.
        :param minibatch_size: Batch size for embedding computation.
        :param verbose: Whether to display detailed progress logs.
        """
        super().__init__()
        try:
            from smart_chunker.chunker import SmartChunker
        except ImportError:
            raise ImportError(
                "The 'smart_chunker' module is required. "
                "Install it with: pip install smart_chunker "
                "Or install RAGU 'local' package (pip install graph_ragu[local]) "
            )

        self.chunker = SmartChunker(
            reranker_name=reranker_name,
            newline_as_separator=newline_as_separator,
            sentence_tokenizer=sentence_tokenizer,
            word_tokenizer=word_tokenizer,
            device=device,
            max_chunk_length=max_chunk_length,
            minibatch_size=minibatch_size,
            verbose=verbose,
        )

    @override
    def split(self, documents: str | Sequence[str]) -> list[Chunk]:
        """
        Splits documents using the SmartChunker model.

        :param documents: A single document or a sequence of documents.
        :return: List of `Chunk` objects with per-document indexing.
        """
        if isinstance(documents, str):
            documents = [documents]

        all_chunks: list[Chunk] = []

        for doc_idx, document in enumerate(tqdm(documents, desc="Splitting documents")):
            # TODO: add doc_id from Document class, do not calculate it here
            doc_id = compute_mdhash_id(document)
            parts = self.chunker.split_into_chunks(source_text=document)

            for i, text in enumerate(parts):
                all_chunks.append(Chunk(content=text, chunk_order_idx=i, doc_id=doc_id))

        return all_chunks
