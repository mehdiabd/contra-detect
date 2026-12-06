import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import requests

from src.data.schema import Pair

logger = logging.getLogger("uvicorn.error.contra_detect")
PROMPT = Path(__file__).with_name("gemma_similarity_prompt.txt").read_text(encoding="utf-8")
BATCH_SIZE = 40


@dataclass(frozen=True)
class SimilarityScores:
    lexical: float
    semantic: float

    @property
    def relevance(self) -> float:
        return max(self.lexical, self.semantic)


def _unique_json_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        result[key] = None if key in result else value
    return result


class GemmaSimilarity:
    def __init__(self, url: str, model: str, api_key: str = ""):
        self.url = url
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def score_pairs(self, pairs: Sequence[Pair]) -> dict[int, SimilarityScores]:
        scores: dict[int, SimilarityScores] = {}
        for start in range(0, len(pairs), BATCH_SIZE):
            batch = [
                {
                    "pair_id": index,
                    "text_a": pair.text_a,
                    "text_b": pair.text_b,
                    "timestamp_a": pair.timestamp_a,
                    "timestamp_b": pair.timestamp_b,
                }
                for index, pair in enumerate(pairs[start : start + BATCH_SIZE])
            ]
            try:
                batch_scores = self._score_batch(batch)
            except requests.RequestException as error:
                logger.warning("gemma_request_failed error_type=%s pairs_remaining=%d", type(error).__name__, len(pairs) - start)
                break
            except (ValueError, KeyError, TypeError, IndexError):
                logger.warning("gemma_invalid_response batch_size=%d", len(batch))
                continue

            missing = len(batch)
            for pair_id in range(len(batch)):
                values = batch_scores.get(str(pair_id))
                if not isinstance(values, list) or len(values) != 2 or any(
                    type(value) is not int or not 0 <= value <= 100 for value in values
                ):
                    continue
                lexical, semantic = values
                scores[start + pair_id] = SimilarityScores(lexical / 100, semantic / 100)
                missing -= 1
            if missing:
                logger.warning("gemma_missing_scores batch_size=%d missing=%d", len(batch), missing)
        return scores

    def _score_batch(self, batch: list[dict]) -> dict[str, object]:
        score_pair_schema = {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": {"type": "integer", "minimum": 0, "maximum": 100},
        }
        pair_ids = [str(pair["pair_id"]) for pair in batch]
        scores_schema = {
            "type": "object",
            "properties": dict.fromkeys(pair_ids, score_pair_schema),
            "required": pair_ids,
            "additionalProperties": False,
        }
        response = requests.post(
            self.url,
            headers=self.headers,
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": json.dumps({"pairs": batch}, ensure_ascii=False)},
                ],
                "temperature": 0,
                "max_tokens": 32 * len(batch) + 32,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "pair_similarity_scores",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"scores": scores_schema},
                            "required": ["scores"],
                            "additionalProperties": False,
                        },
                    },
                },
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=(5, 25),
            allow_redirects=False,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("Gemma response was incomplete")
        scores = json.loads(choice["message"]["content"], object_pairs_hook=_unique_json_keys)["scores"]
        if not isinstance(scores, dict):
            raise ValueError("Gemma scores must be an object")
        return scores
