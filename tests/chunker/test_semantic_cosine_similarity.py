import numpy as np
import pytest

from ragu.chunker.chunkers import SemanticTextChunker


def test_cosine_uses_direction_instead_of_vector_magnitude():
    vectors = np.array([[100.0, 0.0], [1.0, 1.0], [0.001, 0.001]])
    np.testing.assert_allclose(
        SemanticTextChunker._compute_similarities(vectors), [1 / np.sqrt(2), 1.0],
    )


def test_cosine_is_invariant_to_positive_rescaling():
    vectors = np.array([[1.0, 2.0], [-3.0, 4.0], [5.0, 6.0]])
    expected = SemanticTextChunker._compute_similarities(vectors)
    np.testing.assert_allclose(
        SemanticTextChunker._compute_similarities(vectors * np.array([[100.0], [0.01], [7.0]])),
        expected,
    )


def test_zero_vectors_have_finite_zero_similarity():
    actual = SemanticTextChunker._compute_similarities(np.array([[0, 0], [1, 2], [0, 0]]))
    np.testing.assert_array_equal(actual, [0.0, 0.0])


@pytest.mark.parametrize("count", [0, 1])
def test_fewer_than_two_vectors_have_no_boundaries(count):
    assert SemanticTextChunker._compute_similarities(np.zeros((count, 2))).size == 0
