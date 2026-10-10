import unittest

from modules.speech import get_speech_for_interval
from schemas import SpeechResult, WordTimestamp


class TemporalAlignmentTests(unittest.TestCase):

    def setUp(self):
        self.words = [
            WordTimestamp("A", 4.0, 4.8),
            WordTimestamp("B", 4.8, 5.2),
            WordTimestamp("C", 5.2, 5.8),
            WordTimestamp("D", 5.8, 6.2),
            WordTimestamp("E", 6.2, 6.8),
        ]

        self.segment = SpeechResult(
            text="A B C D E",
            start_time=4.0,
            end_time=6.8,
            language="en",
            language_probability=0.99,
            words=self.words,
        )

    def test_words_are_owned_by_midpoint(self):
        event = get_speech_for_interval(
            [self.segment],
            0.0,
            5.0,
        )

        self.assertIsNotNone(event)
        self.assertEqual(event.text, "A")
        self.assertEqual(len(event.words), 1)

    def test_boundary_crossing_word_belongs_to_second_event(self):
        event = get_speech_for_interval(
            [self.segment],
            5.0,
            10.0,
        )

        self.assertIsNotNone(event)
        self.assertEqual(event.text, "B C D E")

    def test_original_word_timestamps_are_preserved(self):
        event = get_speech_for_interval(
            [self.segment],
            5.0,
            10.0,
        )

        self.assertIsNotNone(event)

        first_word = event.words[0]

        self.assertEqual(first_word.word, "B")
        self.assertEqual(first_word.start_time, 4.8)
        self.assertEqual(first_word.end_time, 5.2)

    def test_exact_midpoint_uses_start_inclusive_end_exclusive_policy(self):
        event_1 = get_speech_for_interval(
            [self.segment],
            0.0,
            5.0,
        )

        event_2 = get_speech_for_interval(
            [self.segment],
            5.0,
            10.0,
        )

        self.assertEqual(
            [word.word for word in event_1.words],
            ["A"],
        )

        self.assertEqual(
            [word.word for word in event_2.words],
            ["B", "C", "D", "E"],
        )

    def test_no_word_timestamps_use_segment_fallback(self):
        segment = SpeechResult(
            text="No word timestamps",
            start_time=1.0,
            end_time=2.0,
            language="en",
            language_probability=0.99,
            words=[],
        )

        event = get_speech_for_interval(
            [segment],
            0.0,
            5.0,
        )

        self.assertIsNotNone(event)
        self.assertEqual(event.text, "No word timestamps")
        self.assertEqual(event.start_time, 1.0)
        self.assertEqual(event.end_time, 2.0)
        self.assertEqual(event.words, [])

    def test_duplicate_words_are_not_returned(self):
        duplicate_words = [
            WordTimestamp("hello", 1.0, 1.4),
            WordTimestamp("hello", 1.0, 1.4),
            WordTimestamp("world", 1.5, 1.9),
        ]

        segment = SpeechResult(
            text="hello hello world",
            start_time=1.0,
            end_time=1.9,
            language="en",
            language_probability=0.99,
            words=duplicate_words,
        )

        event = get_speech_for_interval(
            [segment],
            0.0,
            5.0,
        )

        self.assertIsNotNone(event)

        self.assertEqual(
            [word.word for word in event.words],
            ["hello", "world"],
        )


if __name__ == "__main__":
    unittest.main()
