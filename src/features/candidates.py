from collections import defaultdict
from itertools import combinations
from typing import Optional, Sequence

from config import FEATURE_CONFIG
from src.data.schema import Pair, Post
from src.features.gemma import GemmaSimilarity
from src.preprocess.text_processor import TextProcessor


class CandidateBuilder:
    """Select scored pairs of usable posts for each user before NLI."""

    def __init__(
        self,
        min_text_length: int = FEATURE_CONFIG["min_text_length"],
        *,
        lexical_range: tuple[float, float] = FEATURE_CONFIG["lexical_similarity_range"],
        semantic_range: tuple[float, float] = FEATURE_CONFIG["semantic_similarity_range"],
        similarity: Optional[GemmaSimilarity] = None,
    ):
        self.min_text_length = min_text_length
        self.lexical_range = lexical_range
        self.semantic_range = semantic_range
        self.similarity = similarity
        self.processor = TextProcessor()

    def build(self, posts: Sequence[Post]) -> list[Pair]:
        grouped: dict[str, list[Post]] = defaultdict(list)
        for post in posts:
            if len(post.text.strip()) >= self.min_text_length and self.processor.process(post.text):
                grouped[post.user_id].append(post)

        selected: list[Pair] = []
        for user_id, user_posts in grouped.items():
            selected.extend(self._select_pairs(user_id, user_posts))
        return selected

    def _select_pairs(self, user_id: str, user_posts: list[Post]) -> list[Pair]:
        pairs = [
            Pair(
                text_a=post_a.text,
                text_b=post_b.text,
                user_id=user_id,
                post_id_a=post_a.post_id,
                post_id_b=post_b.post_id,
                platform_a=post_a.platform,
                platform_b=post_b.platform,
                timestamp_a=post_a.timestamp,
                timestamp_b=post_b.timestamp,
            )
            for post_a, post_b in combinations(user_posts, 2)
        ]
        if self.similarity is None or not pairs:
            return pairs

        scores = self.similarity.score_pairs(pairs)
        ranked = sorted(scores, key=lambda index: scores[index].relevance, reverse=True)
        lexical_min, lexical_max = self.lexical_range
        semantic_min, semantic_max = self.semantic_range
        eligible: list[Pair] = []
        for index in ranked:
            score = scores[index]
            lexical_match = lexical_min <= score.lexical <= lexical_max
            semantic_match = semantic_min <= score.semantic <= semantic_max
            if lexical_match or semantic_match:
                pair = pairs[index]
                pair.similarity = score.relevance
                eligible.append(pair)

        # A missing score is a service failure, not evidence that the pair is unrelated.
        eligible.extend(pair for index, pair in enumerate(pairs) if index not in scores)
        return eligible
