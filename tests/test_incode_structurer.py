import unittest

from crawler.models import ExtractedEntity
from crawler.nodes.incode_structurer import build_structured_results
from crawler.state import State


class InCodeStructurerTests(unittest.IsolatedAsyncioTestCase):
    async def test_build_structured_results_merges_same_entity(self):
        state = State(
            user_query="top incubators",
            extracted_entities=[
                ExtractedEntity(
                    name="Alpha Labs",
                    description="Short",
                    metrics={"Funding": "$2M", "Location": "Bengaluru"},
                    source_url="https://a.example",
                    priority_score=0.7,
                ),
                ExtractedEntity(
                    name="Alpha Labs",
                    description="Longer description for Alpha Labs",
                    metrics={"Funding": "$2M", "Equity Taken": "5%"},
                    source_url="https://b.example, https://a.example",
                    priority_score=0.9,
                ),
            ],
        )

        out = await build_structured_results(state)
        rows = out["structured_results"]

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.name, "Alpha Labs")
        self.assertIn("Funding", row.properties)
        self.assertIn("Equity Taken", row.properties)
        self.assertIn("Location", row.properties)
        self.assertEqual(row.priority_score, 0.9)
        self.assertGreaterEqual(len(row.source_urls), 2)
        self.assertEqual(row.relationships, [])


if __name__ == "__main__":
    unittest.main()
