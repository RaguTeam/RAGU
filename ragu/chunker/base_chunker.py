from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import replace
from typing import cast

from ragu.chunker.types import Chunk
from ragu.chunker.types import Document


class BaseChunker(ABC):
    """
    Abstract base class for text chunking strategies.
    Should be subclassed with specific chunking implementations.
    """

    def __init__(self) -> None:
        pass

    @abstractmethod
    def split(self, documents: str | Sequence[str]) -> list[Chunk]:
        """
        Abstract method for splitting documents into smaller chunks.
        Must be implemented in subclasses.

        :param documents: A single document or a sequence of documents.
        :return: List of text chunks.
        """
        pass

    async def a_split(self, documents: str | Document | Sequence[str | Document]) -> list[Chunk]:
        """
        Adapt synchronous splitting for the async pipeline.

        String inputs are passed to :meth:`split` as a batch. Document inputs
        are split individually to preserve their source IDs. Subclasses can
        override this method when splitting requires asynchronous operations.

        :param documents: Input documents.
        :return: Chunks in source order.
        """
        if isinstance(documents, str):
            return self.split(documents)
        if isinstance(documents, Document):
            documents = [documents]
        if all(isinstance(document, str) for document in documents):
            return self.split(cast(Sequence[str], documents))

        chunks: list[Chunk] = []
        for document in documents:
            if isinstance(document, Document):
                chunks.extend(
                    replace(chunk, doc_id=document.id)
                    for chunk in self.split(document.content)
                )
            else:
                chunks.extend(self.split(document))
        return chunks

    def __call__(self, documents: str | Sequence[str]) -> list[Chunk]:
        """
        Calls the chunker on a given document or sequence of documents.

        :param documents: A single document or a sequence of documents.
        :return: List of text chunks.
        """
        return self.split(documents)
