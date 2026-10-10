import unittest

from modules.topics import identify_topics


def topic_names(text):
    return [
        result.topic
        for result in identify_topics(text)
    ]


class TestMultilingualTopicIntelligence(unittest.TestCase):

    def test_english_computer_vision(self):
        topics = topic_names(
            "We trained a convolutional neural network "
            "to recognize objects in images."
        )

        self.assertIn(
            "Computer Vision",
            topics,
        )

    def test_urdu_machine_learning(self):
        topics = topic_names(
            "ہم ایک ایسا ماڈل بنا رہے ہیں جو ڈیٹا سے سیکھتا ہے "
            "اور نتائج کی پیش گوئی کرتا ہے۔"
        )

        self.assertIn(
            "Machine Learning",
            topics,
        )

        self.assertNotIn(
            "Relationships & Family",
            topics,
        )

    def test_code_switched_computer_vision(self):
        topics = topic_names(
            "یہ system images ko analyze karta hai "
            "aur objects detect karta hai."
        )

        self.assertIn(
            "Computer Vision",
            topics,
        )

        self.assertNotIn(
            "Relationships & Family",
            topics,
        )

    def test_roman_urdu_machine_learning(self):
        topics = topic_names(
            "Hum machine ko data se train karte hain "
            "taa ke woh predictions kar sake."
        )

        self.assertIn(
            "Machine Learning",
            topics,
        )

    def test_urdu_fire_hospital(self):
        topics = topic_names(
            "اس ویڈیو میں ہسپتال میں آگ لگنے کے واقعے "
            "اور بچوں کے وارڈ کے بارے میں بات کی گئی ہے۔"
        )

        self.assertIn(
            "Fire & Emergency",
            topics,
        )

        self.assertNotIn(
            "Interviews & Conversations",
            topics,
        )

    def test_negative_controls(self):
        negatives = [
            "The weather is pleasant today and I am going to drink tea.",
            "Hum chai peene ke liye ghar ja rahe hain.",
        ]

        for text in negatives:
            with self.subTest(text=text):
                self.assertEqual(
                    identify_topics(text),
                    [],
                )


if __name__ == "__main__":
    unittest.main()


class TestTopicPrecisionSafeguards(unittest.TestCase):

    def test_urdu_fire_word_boundary(self):
        topics = topic_names(
            "لیکن دو قدم اس سے آگے بڑھ کے ایک بات کرتے ہیں"
        )

        self.assertNotIn(
            "Fire & Emergency",
            topics,
        )

    def test_weak_political_sentence_not_emotion(self):
        topics = topic_names(
            "یہ خواہش تھی بہت سے لوگوں کی جو پین اسلامسٹ تھے"
        )

        self.assertNotIn(
            "Emotions & Personal Experience",
            topics,
        )


class TestFinalTopicRegressionCases(unittest.TestCase):

    def test_country_names_alone_do_not_imply_geopolitics(self):
        topics = topic_names(
            "پاکستان اینڈ ترکی یہ"
        )

        self.assertNotIn(
            "Geopolitics & International Relations",
            topics,
        )

    def test_urdu_bombardment_is_conflict(self):
        topics = topic_names(
            "انہوں نے بہت سے اسلامی ممالک کو بومبارڈ کیا"
        )

        self.assertIn(
            "Conflict & Warfare",
            topics,
        )

    def test_whisper_defense_agreement_variant(self):
        topics = topic_names(
            "پاکستان اور سعودی عربیہ کے درمیان "
            "جو دفاعی معایدہ ہوا تھا"
        )

        self.assertIn(
            "Diplomacy & Agreements",
            topics,
        )

        self.assertIn(
            "Military & Defense",
            topics,
        )
