import unittest

from crawler.models import CrawledDoc
from crawler.nodes.url_verifier import (
    _is_blocked,
    _is_true_duplicate,
    _normalize_url,
    _pair_features,
    _token_set,
)


class URLVerifierUtilsTests(unittest.TestCase):
    def test_normalize_url_strips_trackers_and_www(self):
        url = "https://www.example.com/path/?utm_source=google&id=42&ref=abc"
        self.assertEqual(_normalize_url(url), "example.com/path?id=42")

    def test_blocked_marker_detection(self):
        self.assertTrue(_is_blocked("Access Denied", "Please verify you are human"))
        self.assertFalse(_is_blocked("Top incubators in India", "Comparative metrics and funding data"))

    def test_duplicate_feature_rule(self):
        d1 = CrawledDoc(
            url="https://example.com/startups/top-incubators-2026",
            content="funding equity sectors top incubators",
            word_count=120,
            crawl_method="httpx",
            page_title="Top Incubators 2026",
            meta_description="Funding and equity comparison",
            meta_keywords=["incubators", "funding", "equity"],
            category="startup",
        )
        d2 = CrawledDoc(
            url="https://www.example.com/startups/top-incubators-2026?utm_source=x",
            content="funding equity sectors top incubators detailed",
            word_count=130,
            crawl_method="httpx",
            page_title="Top Incubators 2026",
            meta_description="Funding and equity comparison",
            meta_keywords=["incubators", "funding", "equity"],
            category="startup",
        )

        docs = [d1, d2]
        token_sets = [_token_set(d) for d in docs]
        feats = _pair_features(0, 1, docs, token_sets)

        self.assertTrue(feats["same_host"])
        self.assertTrue(_is_true_duplicate(feats))


if __name__ == "__main__":
    unittest.main()
