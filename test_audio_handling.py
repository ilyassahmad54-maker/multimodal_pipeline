import tempfile
import unittest
from pathlib import Path

from main import extract_audio


SILENT_VIDEO = Path(
    "data/raw/14913339_1920_1080_60fps.mp4"
)


class AudioHandlingTests(unittest.TestCase):
    def test_extract_audio_returns_none_for_video_without_audio(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            audio_path = extract_audio(
                SILENT_VIDEO,
                output_dir,
            )

            self.assertIsNone(audio_path)
            self.assertFalse((output_dir / "audio.wav").exists())