import json
from datetime import date
from unittest import TestCase
from unittest.mock import Mock, patch

import requests
from fastapi.testclient import TestClient

from src.api.main import app
from src.data.errors import DataSourceError
from src.data.schema import Post
from src.detection.engine import ContradictionEngine
from src.features.candidates import CandidateBuilder
from src.features.gemma import GemmaSimilarity, SimilarityScores


ENDPOINTS = ("contradiction", "contradictory-posts", "contradiction-score")


class StubPredictor:
    def __init__(self, score=.1):
        self.score = score

    def predict_pairs(self, pairs):
        return [{"pair": pair, "contradiction_score": self.score,
                 "label": "contradiction" if self.score >= .55 else "neutral"} for pair in pairs]


def make_posts(user_id="audit-user"):
    return [
        Post(user_id, "من از تولید داخلی حمایت می‌کنم.", timestamp="2026-01-01"),
        Post(user_id, "من از تولید داخلی حمایت نمی‌کنم.", timestamp="2026-01-02"),
    ]


class AnalysisStatusTests(TestCase):
    def test_no_usable_pair_is_unknown_without_loading_or_calling_model(self):
        cases = [[], make_posts()[:1], [Post("audit-user", "کوتاه"), Post("audit-user", "متن")],
                 [Post("audit-user", "https://example.com/a"), Post("audit-user", "https://example.com/b")]]
        for posts in cases:
            with self.subTest(posts=posts), patch("src.detection.engine.ContradictionPredictor") as load_model:
                row = ContradictionEngine().analyze_users(["audit-user"], posts=posts)[0]
                self.assertEqual(row["analysis_status"], "insufficient_data")
                self.assertIsNone(row["has_contradiction"])
                self.assertIsNone(row["score"])
                self.assertEqual(row["pair_count"], 0)
                load_model.assert_not_called()

    def test_date_filter_can_leave_insufficient_data(self):
        row = ContradictionEngine(predictor=Mock()).analyze_users(
            ["audit-user"], posts=make_posts(), start_date=date(2026, 2, 1),
        )[0]
        self.assertEqual(row["analysis_status"], "insufficient_data")
        self.assertEqual(row["post_count"], 0)
        self.assertIsNone(row["has_contradiction"])

    def test_mixed_users_keep_individual_analysis_status(self):
        engine = ContradictionEngine(predictor=StubPredictor())
        rows = engine.analyze_users(["audit-user", "missing-user"], posts=make_posts())
        self.assertEqual([r["analysis_status"] for r in rows], ["completed", "insufficient_data"])
        self.assertIs(rows[0]["has_contradiction"], False)
        self.assertIsInstance(rows[0]["score"], float)
        self.assertIsNone(rows[1]["has_contradiction"])


class AnalysisApiTests(TestCase):
    def setUp(self):
        self.engine = ContradictionEngine(predictor=StubPredictor())
        engine_patch = patch("src.api.main.get_engine", return_value=self.engine)
        engine_patch.start()
        self.addCleanup(engine_patch.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def request(self, endpoint, posts):
        body = {"user_ids": ["audit-user"], "platform_name": "twitter"}
        if posts is not None:
            body["posts"] = [post.to_dict() for post in posts]
        return self.client.post("/api/v1/users/" + endpoint, json=body)

    def test_all_endpoints_identify_insufficient_data(self):
        for endpoint in ENDPOINTS:
            with self.subTest(endpoint=endpoint):
                response = self.request(endpoint, [])
                self.assertEqual(response.status_code, 200)
                row = response.json()["results"][0]
                self.assertEqual(row["analysis_status"], "insufficient_data")
                self.assertEqual(row["post_count"], 0)
                self.assertEqual(row["pair_count"], 0)
                for key in ("has_contradiction", "score"):
                    if key in row:
                        self.assertIsNone(row[key])

    def test_completed_negative_result_remains_distinct_from_unknown(self):
        for endpoint in ENDPOINTS:
            with self.subTest(endpoint=endpoint):
                response = self.request(endpoint, make_posts())
                self.assertEqual(response.status_code, 200)
                row = response.json()["results"][0]
                self.assertEqual(row["analysis_status"], "completed")
                self.assertEqual(row["pair_count"], 1)
                if "has_contradiction" in row:
                    self.assertIs(row["has_contradiction"], False)
                if "score" in row:
                    self.assertEqual(row["score"], .025)

    def test_completed_positive_result_is_preserved(self):
        self.engine.predictor = StubPredictor(.9)
        row = self.request("contradiction", make_posts()).json()["results"][0]
        self.assertEqual(row["analysis_status"], "completed")
        self.assertIs(row["has_contradiction"], True)
        self.assertEqual(row["score"], .9)

    def test_gemma_sends_all_eligible_candidates_to_nli(self):
        self.engine.candidates.similarity = GemmaSimilarity("https://example.invalid/chat/completions", "gemma")
        texts = [f"من با این پیشنهاد موافقم، شماره {index}." for index in range(15)]
        posts = [Post("audit-user", text, post_id=str(index)) for index, text in enumerate(texts)]
        scores = {index: SimilarityScores(.04, .07) for index in range(105)}
        scores.update({index: SimilarityScores(.42, .53) for index in range(80)})
        scores[80] = SimilarityScores(.01, 1.0)
        scores[81] = SimilarityScores(.99, .90)
        scores[82] = SimilarityScores(.12, .01)
        scores[83] = SimilarityScores(.99, .11)
        scores[84] = SimilarityScores(.95, .01)
        scores[85] = SimilarityScores(.01, .12)

        with patch.object(self.engine.candidates.similarity, "score_pairs", return_value=scores) as score, \
                patch.object(self.engine.predictor, "predict_pairs", wraps=self.engine.predictor.predict_pairs) as run:
            response = self.request("contradiction", posts)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"][0]["pair_count"], 85)
        candidates = score.call_args.args[0]
        self.assertEqual(len(candidates), 105)
        self.assertEqual(
            run.call_args.args[0],
            [candidates[80], candidates[81], candidates[84], *candidates[:80], candidates[82], candidates[85]],
        )

    def test_independent_similarity_ranges_include_both_endpoints(self):
        similarity = Mock()
        similarity.score_pairs.return_value = {
            0: SimilarityScores(.20, .81),
            1: SimilarityScores(.61, .80),
            2: SimilarityScores(.61, .81),
        }
        self.engine.candidates = CandidateBuilder(
            lexical_range=(.20, .60), semantic_range=(.30, .80), similarity=similarity,
        )
        posts = make_posts() + [Post("audit-user", "آب‌وهوای امروز بسیار گرم است.")]

        with patch.object(self.engine.predictor, "predict_pairs", wraps=self.engine.predictor.predict_pairs) as run:
            response = self.request("contradiction", posts)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"][0]["pair_count"], 2)
        candidates = similarity.score_pairs.call_args.args[0]
        self.assertEqual(run.call_args.args[0], candidates[:2])

    def test_partial_gemma_output_preserves_unscored_pairs_and_filters_low_scores(self):
        self.engine.predictor = StubPredictor(.9)
        self.engine.candidates.similarity = GemmaSimilarity("https://example.invalid/chat/completions", "gemma")
        posts = make_posts() + [Post("audit-user", "آب‌وهوای امروز بسیار گرم است.")]
        completion = Mock()
        content = '{"scores":{"2":[0,3],"0":[75,96],"1":[25,30],"1":[50,50]}}'
        completion.json.return_value = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}

        with patch("src.features.gemma.requests.post", return_value=completion) as send:
            response = self.request("contradictory-posts", posts)

        self.assertEqual(response.status_code, 200)
        row = response.json()["results"][0]
        self.assertEqual(row["pair_count"], 2)
        hits = row["contradictory_posts"]
        self.assertEqual([hit["similarity"] for hit in hits], [.96, None])
        sent_pairs = json.loads(send.call_args.kwargs["json"]["messages"][1]["content"])["pairs"]
        self.assertEqual([pair["pair_id"] for pair in sent_pairs], [0, 1, 2])
        self.assertNotIn("user_id", sent_pairs[0])
        schema = send.call_args.kwargs["json"]["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["scores"]["required"], ["0", "1", "2"])

    def test_gemma_timeout_still_returns_nli_results(self):
        self.engine.predictor = StubPredictor(.9)
        self.engine.candidates.similarity = GemmaSimilarity("https://example.invalid/chat/completions", "gemma")
        with patch("src.features.gemma.requests.post", side_effect=requests.Timeout):
            response = self.request("contradictory-posts", make_posts())

        self.assertEqual(response.status_code, 200)
        row = response.json()["results"][0]
        self.assertEqual(row["pair_count"], 1)
        self.assertEqual(row["contradictory_posts"][0]["contradiction_score"], .9)
        self.assertIsNone(row["contradictory_posts"][0]["similarity"])

    def test_batch_local_gemma_ids_map_back_to_the_correct_pairs(self):
        self.engine.predictor = StubPredictor(.9)
        similarity = GemmaSimilarity("https://example.invalid/chat/completions", "gemma")
        self.engine.candidates.similarity = similarity
        posts = make_posts() + [Post("audit-user", "آب‌وهوای امروز بسیار گرم است.")]

        def complete(batch):
            self.assertEqual([pair["pair_id"] for pair in batch], list(range(len(batch))))
            return {"0": [25, 30]} if len(batch) == 1 else {"0": [75, 96], "1": [0, 13]}

        with patch("src.features.gemma.BATCH_SIZE", 2), patch.object(similarity, "_score_batch", side_effect=complete):
            response = self.request("contradictory-posts", posts)

        self.assertEqual(response.status_code, 200)
        hits = response.json()["results"][0]["contradictory_posts"]
        self.assertEqual([hit["similarity"] for hit in hits], [.96, .3, .13])

    def test_gemma_skips_nli_when_all_pairs_score_below_the_threshold(self):
        self.engine.predictor = Mock()
        self.engine.candidates.similarity = GemmaSimilarity("https://example.invalid/chat/completions", "gemma")
        posts = make_posts() + [Post("audit-user", "آب‌وهوای امروز بسیار گرم است.")]
        scores = {0: SimilarityScores(.02, .07), 1: SimilarityScores(.11, .11), 2: SimilarityScores(.04, .05)}

        with patch.object(self.engine.candidates.similarity, "score_pairs", return_value=scores):
            response = self.request("contradictory-posts", posts)

        self.assertEqual(response.status_code, 200)
        row = response.json()["results"][0]
        self.assertEqual((row["analysis_status"], row["pair_count"], row["contradictory_posts"]), ("insufficient_data", 0, []))
        self.engine.predictor.predict_pairs.assert_not_called()

    def test_source_failure_returns_503_on_all_endpoints_without_internal_details(self):
        with patch("src.detection.engine.elastic.is_configured", return_value=True), \
             patch("src.detection.engine.elastic.fetch_posts", side_effect=DataSourceError("private source details")):
            for endpoint in ENDPOINTS:
                with self.subTest(endpoint=endpoint):
                    response = self.request(endpoint, None)
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.json()["detail"]["code"], "data_source_unavailable")
                    self.assertNotIn("results", response.json())
                    self.assertNotIn("private source details", response.text)

    def test_empty_successful_source_is_insufficient_data_not_source_failure(self):
        with patch("src.detection.engine.elastic.is_configured", return_value=True), \
             patch("src.detection.engine.elastic.fetch_posts", return_value=[]):
            response = self.request("contradiction", None)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"][0]["analysis_status"], "insufficient_data")

    def test_supplied_posts_do_not_require_source_availability(self):
        with patch("src.detection.engine.elastic.fetch_posts", side_effect=DataSourceError("offline")) as fetch:
            response = self.request("contradiction", make_posts())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"][0]["analysis_status"], "completed")
        fetch.assert_not_called()
