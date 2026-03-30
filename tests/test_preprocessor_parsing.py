import unittest

from crawler.nodes.preprocessor import _chunk_text, _parse_entities_response


class PreprocessorParsingTests(unittest.TestCase):
    def test_parse_entities_response_handles_truncated_tail(self):
        raw = (
            '[{"name":"Alpha Labs","description":"Seed-focused incubator",'
            '"metrics":{"Funding Amount":"$1M"},"priority_score":0.9},'
            '{"name":"Broken Entity","description":"unterminated'
        )

        entities = _parse_entities_response(raw)

        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0].get("name"), "Alpha Labs")

    def test_parse_entities_response_accepts_wrapped_dict(self):
        raw = '{"entities":[{"name":"Beta","description":"desc","metrics":{},"priority_score":0.5}]}'
        entities = _parse_entities_response(raw)
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0].get("name"), "Beta")

    def test_chunk_text_splits_long_content(self):
        text = "word " * 12000
        chunks = _chunk_text(text)

        self.assertGreater(len(chunks), 1)
        self.assertLessEqual(len(chunks), 8)
        self.assertTrue(all(len(c) <= 5000 for c in chunks))


if __name__ == "__main__":
    unittest.main()
