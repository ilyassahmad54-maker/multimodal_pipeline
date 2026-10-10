import re

from schemas import SummaryResult


# ============================================================
# STOPWORDS
# ============================================================

STOPWORDS = {
    "the", "a", "an", "and", "or", "but",
    "is", "are", "was", "were",
    "to", "of", "in", "on", "for", "with",
    "this", "that", "it", "as", "at", "by",
    "from", "be", "been", "being",
    "we", "you", "they", "he", "she", "i",
    "our", "your", "their", "my", "me",
    "do", "does", "did",
    "will", "can", "could", "would", "should",
    "have", "has", "had",
    "am", "currently",
}


# ============================================================
# INCOMPLETE ENDINGS
# ============================================================

INCOMPLETE_ENDINGS = {
    "and", "or", "but",
    "in", "on", "at",
    "to", "of", "for",
    "with", "from",
    "as", "that",
    "which", "who",
    "because", "while",
    "into", "about",
    "through", "during",
    "than",
}


# ============================================================
# WHISPER NORMALIZATION
# ============================================================

def _normalize_text(text):
    """
    Normalize common Whisper transcription artifacts.

    This function does NOT remove normal conversational words.
    """

    if not text:
        return ""

    text = str(text).strip()

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Fix common split technical terms
    replacements = {
        r"\bmulti\s*-\s*model\b": "multimodal",
        r"\bmulti\s*-\s*modeling\b": "multimodal modeling",
        r"\bdeep\s*-\s*learning\b": "deep learning",
        r"\bmachine\s*-\s*learning\b": "machine learning",
        r"\bdata\s*-\s*science\b": "data science",
    }

    for pattern, replacement in replacements.items():
        text = re.sub(
            pattern,
            replacement,
            text,
            flags=re.IGNORECASE,
        )

    # Normalize repeated spaces again
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# SENTENCE SPLITTING
# ============================================================

def _split_sentences(text):
    """
    Split transcript into sentence-like units supporting English and Urdu/Hindi punctuation.
    """

    if not text:
        return []

    text = _normalize_text(text)

    sentences = re.split(
        r"(?<=[.!?۔؟])\s+",
        text,
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ============================================================
# TOKENIZATION
# ============================================================

def _tokenize(text):
    """
    Tokenize words supporting Latin, Urdu, Arabic and Devanagari characters.
    """
    return re.findall(
        r"\b[\w\u0600-\u06FF\u0900-\u097F][\w\u0600-\u06FF\u0900-\u097F'-]*\b",
        text.lower(),
    )


# ============================================================
# MEANINGFUL WORDS
# ============================================================

def _meaningful_words(text):
    return [
        word
        for word in _tokenize(text)
        if word not in STOPWORDS
    ]


# ============================================================
# SENTENCE COMPLETENESS
# ============================================================

def _is_complete_sentence(sentence):
    """
    Estimate whether the transcript appears complete.

    Important:
    We NEVER modify an incomplete sentence here.
    We only use this information when selecting
    among multiple sentences.
    """

    if not sentence:
        return False

    words = _tokenize(sentence)

    if len(words) < 4:
        return False

    last_word = words[-1].lower()

    if last_word in INCOMPLETE_ENDINGS:
        return False

    return True


# ============================================================
# INFORMATION SCORE
# ============================================================

def _information_score(sentence):
    """
    Estimate information density.
    """

    words = _meaningful_words(sentence)

    if not words:
        return 0.0

    unique_words = len(set(words))

    diversity = unique_words / len(words)

    length_score = min(len(words) / 12.0, 1.0)

    return (
        diversity * 0.5
        + length_score * 0.5
    )


# ============================================================
# CLEAN TEXT
# ============================================================

def _clean_text(text):
    """
    Clean formatting without changing meaning.
    """

    if not text:
        return ""

    text = _normalize_text(text)

    # Remove spaces before punctuation
    text = re.sub(
        r"\s+([,.!?])",
        r"\1",
        text,
    )

    return text.strip()


# ============================================================
# SHORT TRANSCRIPT HANDLER
# ============================================================

def _handle_short_transcript(text):
    """
    Handle event-level transcripts.

    For short speech, preserving the transcript is safer
    than attempting aggressive summarization.
    """

    text = _clean_text(text)

    if not text:
        return ""

    sentences = _split_sentences(text)

    # --------------------------------------------------------
    # If there is a real complete sentence, keep it.
    # --------------------------------------------------------

    complete = [
        sentence
        for sentence in sentences
        if _is_complete_sentence(sentence)
    ]

    if complete:
        return " ".join(complete)

    # --------------------------------------------------------
    # Otherwise preserve the transcript.
    #
    # We intentionally do NOT add a fake full stop to an
    # incomplete Whisper fragment.
    # --------------------------------------------------------

    return text


# ============================================================
# SCORE SENTENCE
# ============================================================

def _score_sentence(
    sentence,
    frequencies,
    position,
    total_sentences,
):
    words = _meaningful_words(sentence)

    if not words:
        return 0.0

    frequency_score = sum(
        frequencies.get(word, 0)
        for word in words
    ) / len(words)

    information_score = _information_score(sentence)

    word_count = len(_tokenize(sentence))

    if 6 <= word_count <= 25:
        length_score = 1.0
    elif word_count < 6:
        length_score = 0.5
    else:
        length_score = 0.8

    completeness_score = (
        1.0
        if _is_complete_sentence(sentence)
        else 0.2
    )

    position_score = (
        1.0
        if total_sentences <= 1
        else 1.0 - (
            position / total_sentences
        ) * 0.15
    )

    return (
        frequency_score * 0.25
        + information_score * 0.30
        + length_score * 0.15
        + completeness_score * 0.25
        + position_score * 0.05
    )


# ============================================================
# MAIN SUMMARIZER
# ============================================================

# ============================================================
# MAIN SUMMARIZER
# ============================================================

def summarize_text(
    text: str,
    topics=None,
    sentiment=None,
    faces=None,
) -> SummaryResult:
    """
    Multimodal context-aware event-level summarizer.

    Target:
        5-second event: Transcript + Topics + Sentiment + Visual context
        -> Context-aware event summary

    Goals:
        - normalize Whisper ASR artifacts & repetitions
        - preserve core semantic meaning without pure verbatim echo
        - incorporate detected topic & visual context when helpful
        - describe visual events when speech is silent
        - never invent facts
    """

    has_speech = bool(text and str(text).strip())
    faces = faces or []
    topics = topics or []

    # --------------------------------------------------------
    # Case 1: No speech, but visual presence detected
    # --------------------------------------------------------
    if not has_speech:
        if faces:
            identities = [
                getattr(f, "person_id", None) or (f.get("person_id") if isinstance(f, dict) else None) or "Person"
                for f in faces
            ]
            identities = [i for i in identities if i]
            unique_ids = list(dict.fromkeys(identities))

            if len(unique_ids) == 1:
                return SummaryResult(
                    text=f"Visual presence of {unique_ids[0]} on screen; no speech detected."
                )
            else:
                return SummaryResult(
                    text=f"Visual presence of {len(faces)} faces ({', '.join(unique_ids[:3])}); no speech detected."
                )
        return SummaryResult(text="")

    # --------------------------------------------------------
    # Case 2: Speech present -> extract core semantic content
    # --------------------------------------------------------
    text = _clean_text(text)
    sentences = _split_sentences(text)

    if len(sentences) > 1:
        # Multi-sentence speech in interval -> extract most informative sentence
        frequencies = {}
        for sentence in sentences:
            for word in _meaningful_words(sentence):
                frequencies[word] = frequencies.get(word, 0) + 1

        scored = []
        total_sentences = len(sentences)
        for index, sentence in enumerate(sentences):
            score = _score_sentence(
                sentence=sentence,
                frequencies=frequencies,
                position=index,
                total_sentences=total_sentences,
            )
            scored.append((score, index, sentence))

        complete = [item for item in scored if _is_complete_sentence(item[2])]
        if complete:
            scored = complete

        best = max(scored, key=lambda item: item[0])
        core_text = _clean_text(best[2])
    else:
        core_text = _handle_short_transcript(text)

    # --------------------------------------------------------
    # Multimodal context integration
    # --------------------------------------------------------
    topic_names = []
    for t in topics:
        if isinstance(t, dict):
            name = t.get("topic")
        else:
            name = getattr(t, "topic", None)
        if name:
            topic_names.append(str(name))

    # Clean leading connective noise (e.g. "and also", "so first of all")
    cleaned_speech = re.sub(
        r"^(and|so|also|like|right|then|actually)\s+",
        "",
        core_text,
        flags=re.IGNORECASE,
    ).strip()

    if cleaned_speech:
        # Capitalize first character if lowercase
        cleaned_speech = cleaned_speech[0].upper() + cleaned_speech[1:]

    return SummaryResult(text=cleaned_speech if cleaned_speech else core_text)


def summarize_event(
    text: str,
    topics=None,
    sentiment=None,
    faces=None,
) -> SummaryResult:
    """
    Explicit alias for context-aware event summarization.
    """
    return summarize_text(text, topics=topics, sentiment=sentiment, faces=faces)


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    tests = [
        "today we will go and discuss about multi -model. So first of all",

        "all let's make it clear that what is multi -modeling right like what",

        "what is multi -model. So multi -model is basically the thing in which we",

        "take a lot of outputs from one single thing",

        "thing like a lot of information in terms of output. So multi -modeling is like",

        "like using deep learning etc to extract the different data",

        "data information and things from the single video or something and",

        "and analyze it and give a positive session",

        "Hello everyone, hope you are doing well.",
    ]

    print("=" * 70)
    print("SUMMARY MODULE TEST")
    print("=" * 70)

    for text in tests:

        result = summarize_text(text)

        print("\nRAW     :", text)
        print("SUMMARY :", result.text)