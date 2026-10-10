from pathlib import Path
import os

import numpy as np
from insightface.app import FaceAnalysis

from schemas import FaceResult


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ROOT = (
    Path(os.environ.get("MODEL_ROOT", str(Path(__file__).resolve().parent.parent / "models")))
)

SIMILARITY_THRESHOLD = 0.45

DETECTION_SIZE = (320, 320)


# ============================================================
# INSIGHTFACE LAZY LOADER
# ============================================================

_app = None


def get_face_analyzer():
    """
    Lazily initialize and return the InsightFace FaceAnalysis application.
    """
    global _app

    if _app is None:
        _app = FaceAnalysis(
            name="buffalo_l",
            root=str(MODEL_ROOT),
            providers=[
                "CPUExecutionProvider"
            ],
        )
        _app.prepare(
            ctx_id=0,
            det_size=DETECTION_SIZE,
        )

    return _app


def __getattr__(name):
    if name == "app":
        return get_face_analyzer()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


# ============================================================
# IDENTITY MEMORY
# ============================================================

known_faces = {}

NEXT_PERSON_ID = 1


# ============================================================
# FRAME CACHE
# ============================================================

face_cache = {}


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(a, b):
    """
    Calculate cosine similarity between two embeddings.
    """

    a = np.asarray(
        a,
        dtype=np.float32,
    )

    b = np.asarray(
        b,
        dtype=np.float32,
    )

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(
        np.dot(a, b)
        / (norm_a * norm_b)
    )


# ============================================================
# RESET STATE
# ============================================================

_current_video_id = None


def reset_identity_memory(video_id=None):
    """
    Reset all identities before processing a new video.

    This prevents identities from one video being incorrectly
    matched against identities from another video.
    """

    global known_faces
    global NEXT_PERSON_ID
    global face_cache
    global _current_video_id

    known_faces = {}

    NEXT_PERSON_ID = 1

    face_cache = {}

    _current_video_id = video_id


# ============================================================
# GET PERSON ID
# ============================================================

def get_person_id(embedding):
    """
    Match an embedding against previously observed identities.

    If similarity is above the threshold, reuse the identity.

    Otherwise create a new identity.
    """

    global NEXT_PERSON_ID

    embedding = np.asarray(
        embedding,
        dtype=np.float32,
    )

    best_person = None
    best_similarity = -1.0

    # --------------------------------------------------------
    # FIND BEST MATCH
    # --------------------------------------------------------

    for (
        person_id,
        known_embedding,
    ) in known_faces.items():

        similarity = cosine_similarity(
            embedding,
            known_embedding,
        )

        if similarity > best_similarity:

            best_similarity = similarity

            best_person = person_id

    # --------------------------------------------------------
    # EXISTING PERSON
    # --------------------------------------------------------

    if (
        best_person is not None
        and best_similarity >= SIMILARITY_THRESHOLD
    ):

        old_embedding = known_faces[
            best_person
        ]

        # Moving average update
        updated_embedding = (
            0.8 * old_embedding
            + 0.2 * embedding
        )

        norm = np.linalg.norm(
            updated_embedding
        )

        if norm > 0:

            updated_embedding = (
                updated_embedding / norm
            )

        known_faces[
            best_person
        ] = updated_embedding

        return best_person

    # --------------------------------------------------------
    # NEW PERSON
    # --------------------------------------------------------

    person_id = (
        f"Person_{NEXT_PERSON_ID:03d}"
    )

    NEXT_PERSON_ID += 1

    known_faces[
        person_id
    ] = embedding

    return person_id


# ============================================================
# FACE DETECTION
# ============================================================

def detect_faces(
    frame,
    cache_key=None,
):
    """
    Detect and recognize faces using InsightFace.

    Returns:
        List[FaceResult]
    """

    # --------------------------------------------------------
    # AUTOMATIC RUN SCOPING
    # --------------------------------------------------------

    global _current_video_id

    if cache_key is not None and ":" in cache_key:
        vid = cache_key.split(":", 1)[0]
        if _current_video_id is not None and vid != _current_video_id:
            reset_identity_memory(vid)
        elif _current_video_id is None:
            _current_video_id = vid

    # --------------------------------------------------------
    # INVALID FRAME
    # --------------------------------------------------------

    if frame is None:
        return []

    # --------------------------------------------------------
    # CACHE
    # --------------------------------------------------------

    if (
        cache_key is not None
        and cache_key in face_cache
    ):

        return face_cache[
            cache_key
        ]

    # --------------------------------------------------------
    # RUN INSIGHTFACE
    # --------------------------------------------------------

    try:

        analyzer = get_face_analyzer()
        faces = analyzer.get(frame)

    except Exception as exc:

        print(
            f"[FACE] Error during detection: {exc}"
        )

        return []

    results = []

    # --------------------------------------------------------
    # PROCESS EACH FACE
    # --------------------------------------------------------

    for face in faces:

        try:

            embedding = getattr(
                face,
                "embedding",
                None,
            )

            if embedding is None:
                continue

            embedding = np.asarray(
                embedding,
                dtype=np.float32,
            )

            norm = np.linalg.norm(
                embedding
            )

            if norm == 0:
                continue

            embedding = (
                embedding / norm
            )

            # ----------------------------------------------
            # IDENTITY
            # ----------------------------------------------

            person_id = get_person_id(
                embedding
            )

            # ----------------------------------------------
            # DETECTION SCORE
            # ----------------------------------------------

            confidence = float(
                getattr(
                    face,
                    "det_score",
                    0.0,
                )
            )

            confidence = max(
                0.0,
                min(
                    1.0,
                    confidence,
                ),
            )

            # ----------------------------------------------
            # RESULT
            # ----------------------------------------------

            results.append(
                FaceResult(
                    person_id=person_id,
                    confidence=confidence,
                )
            )

        except Exception as exc:

            print(
                f"[FACE] Failed to process face: {exc}"
            )

            continue

    # --------------------------------------------------------
    # CACHE
    # --------------------------------------------------------

    if cache_key is not None:

        face_cache[
            cache_key
        ] = results

    return results
