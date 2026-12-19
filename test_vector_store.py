import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import vector_store


class VectorStoreTests(unittest.TestCase):
    def test_roundtrip_with_unicode_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / "учеба" / "индекс.faiss"
            hash_path = index_path.with_name("chunks_hash.txt")
            chunks_path = Path(tmp) / "chunks.jsonl"
            chunks_path.write_text("{}", encoding="utf-8")
            vectors = np.eye(2, dtype=np.float32)
            original = vector_store.create_index(vectors)

            with patch.multiple(vector_store, INDEX_PATH=index_path,
                                HASH_PATH=hash_path, CHUNKS_PATH=chunks_path):
                self.assertFalse(vector_store.is_index_valid())
                vector_store.save_index(original)
                self.assertTrue(vector_store.is_index_valid())
                loaded = vector_store.load_index()
                self.assertEqual(loaded.ntotal, 2)
                scores, ids = loaded.search(vectors[:1], 1)
                np.testing.assert_array_equal(ids, [[0]])
                np.testing.assert_allclose(scores, [[1.0]])
                chunks_path.write_text('{"changed": true}', encoding="utf-8")
                self.assertFalse(vector_store.is_index_valid())
