import unittest

from fastapi.testclient import TestClient

from api import app


class A2ADeprecationTests(unittest.TestCase):
    def test_a2a_endpoint_returns_deprecated_response(self):
        client = TestClient(app)
        payload = {
            "query": "top incubators in india",
            "required_metrics": ["Funding Amount"],
            "max_rounds": 2,
        }
        response = client.post("/crawl/a2a", json=payload)
        self.assertEqual(response.status_code, 200)

        body = response.json()
        self.assertEqual(body.get("status"), "deprecated")
        self.assertIn("/crawl/rank", body.get("message", ""))


if __name__ == "__main__":
    unittest.main()
