import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from api import server


class ChunkedUploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.raw = Path(self.temp.name) / "raw"
        self.raw.mkdir()
        upload_root = self.raw / ".uploads"
        upload_root.mkdir()
        patches = patch.multiple(server, RAW_ROOT=self.raw, UPLOAD_ROOT=upload_root,
                                 uploads={}, jobs={}, CHUNK_BYTES=4)
        patches.start()
        self.addCleanup(patches.stop)
        pipeline = patch.object(server, "run_analysis_job")
        pipeline.start()
        self.addCleanup(pipeline.stop)
        self.client = TestClient(server.app)

    def begin(self, size=8):
        response = self.client.post("/api/uploads", json={
            "filename": "Screen Recording 10.20.39\u202fPM.mov", "size": size})
        self.assertEqual(response.status_code, 200)
        return response.json()["uploadId"]

    def test_reassembles_upload_and_starts_job_only_after_completion(self):
        upload_id = self.begin()
        for index, data in enumerate([b"abcd", b"efgh"]):
            response = self.client.put(f"/api/uploads/{upload_id}/chunks/{index}", content=data)
            self.assertEqual(response.status_code, 200)
        self.assertFalse(server.jobs)
        response = self.client.post(f"/api/uploads/{upload_id}/complete")
        self.assertEqual(response.status_code, 200)
        job = response.json()
        self.assertEqual((self.raw / f"{job['videoId']}.mov").read_bytes(), b"abcdefgh")
        self.assertIn(job["jobId"], server.jobs)
        self.assertEqual(self.client.post(f"/api/uploads/{upload_id}/complete").status_code, 404)

    def test_rejects_incomplete_out_of_order_and_oversized_chunks(self):
        upload_id = self.begin()
        base = f"/api/uploads/{upload_id}"
        self.assertEqual(self.client.put(f"{base}/chunks/1", content=b"abcd").status_code, 409)
        self.assertEqual(self.client.put(f"{base}/chunks/0", content=b"abcde").status_code, 413)
        self.assertEqual(self.client.post(f"{base}/complete").status_code, 400)
        self.assertFalse(server.jobs)
        self.assertEqual(self.client.put(f"{base}/chunks/0", content=b"abcd").status_code, 200)

    def test_rejects_invalid_metadata_and_unknown_uploads(self):
        for filename, size in [("bad.txt", 1), ("a.mov", 0), ("a.mov", server.MAX_UPLOAD_BYTES + 1)]:
            self.assertGreaterEqual(self.client.post("/api/uploads", json={
                "filename": filename, "size": size}).status_code, 400)
        self.assertEqual(self.client.put("/api/uploads/unknown/chunks/0", content=b"x").status_code, 404)

    def test_direct_upload_still_starts_analysis(self):
        response = self.client.post("/api/analyze", files={"file": ("test.mov", b"video", "video/quicktime")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual((self.raw / f"{response.json()['videoId']}.mov").read_bytes(), b"video")


if __name__ == "__main__":
    unittest.main()
