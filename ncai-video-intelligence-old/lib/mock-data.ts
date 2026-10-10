import {
  CoverageMap,
  DetectedFace,
  Modality,
  SentimentLabel,
  TopicItem,
  VideoEvent,
  VideoMetrics,
} from "./types";

/**
 * MOCK DATA GENERATION LAYER
 * ---------------------------------------------------------------------
 * This module exists so the frontend is fully interactive before the
 * FastAPI backend is wired up. It never fabricates results for a real
 * analysis — it only stands in for the pipeline response shape during
 * local development. Every function here is called from a single place
 * (lib/api.ts) so it can be deleted once real endpoints are connected.
 */

const TOPIC_POOL = [
  "Artificial Intelligence",
  "Machine Learning",
  "Data Science",
  "Computer Vision",
  "Natural Language Processing",
  "Neural Networks",
  "Model Evaluation",
  "Deployment Infrastructure",
  "Research Methodology",
  "Human-Computer Interaction",
];

const TRANSCRIPT_POOL = [
  "The model was trained on data to predict outcomes.",
  "We evaluated performance across several benchmark datasets.",
  "This approach generalizes well to unseen examples.",
  "The team reviewed the results during the weekly sync.",
  "Latency was reduced significantly after the optimization pass.",
  "Precision improved once the labeling process was refined.",
  "The pipeline synchronizes multiple modalities in real time.",
  "Feedback from early users shaped the next iteration.",
  "We compared this method against the existing baseline.",
  "The dataset was cleaned before the training run began.",
];

const NAME_POOL = [
  "Person_001",
  "Person_002",
  "Person_003",
  "Person_004",
  null, // unrecognized face
];

function seededRandom(seed: number) {
  let value = seed;
  return () => {
    value = (value * 9301 + 49297) % 233280;
    return value / 233280;
  };
}

function pick<T>(arr: T[], rand: () => number): T {
  return arr[Math.floor(rand() * arr.length)];
}

function round(n: number, digits = 2): number {
  const f = 10 ** digits;
  return Math.round(n * f) / f;
}

export interface GeneratedAnalysis {
  events: VideoEvent[];
  metrics: VideoMetrics;
}

/**
 * Produces a deterministic-but-varied mock analysis for a video of the
 * given duration. Deterministic per videoId so repeated reads are stable.
 */
export function generateMockAnalysis(
  videoId: string,
  durationSeconds: number
): GeneratedAnalysis {
  const seed = hashString(videoId) || 42;
  const rand = seededRandom(seed);

  const EVENT_LENGTH = 5;
  const eventCount = Math.max(1, Math.round(durationSeconds / EVENT_LENGTH));

  const events: VideoEvent[] = [];
  const sentimentCounts: Record<SentimentLabel, number> = {
    positive: 0,
    neutral: 0,
    negative: 0,
  };
  const topicCounts: Record<string, number> = {};
  const dominantModalityCounts: Record<string, number> = {};

  const coverageHits: Record<Modality, number> = {
    vision: 0,
    speech: 0,
    sentiment: 0,
    topics: 0,
    summary: 0,
    fusion: 0,
  };

  let fusionSum = 0;
  let fusionCount = 0;
  let faceSum = 0;

  for (let i = 0; i < eventCount; i++) {
    const start = i * EVENT_LENGTH;
    const end = Math.min(durationSeconds, start + EVENT_LENGTH);

    // Vision: usually present, occasionally no faces detected.
    const hasVision = rand() > 0.04;
    const faceCount = hasVision ? Math.floor(rand() * 4) : 0;
    const faces: DetectedFace[] = Array.from({ length: faceCount }).map(
      () => {
        const label = pick(NAME_POOL, rand);
        return {
          personId: label ?? `unrecognized_${Math.floor(rand() * 999)}`,
          label,
          confidence: round(0.55 + rand() * 0.44, 2),
        };
      }
    );
    if (hasVision) coverageHits.vision++;
    faceSum += faceCount;

    // Speech: mostly present.
    const hasSpeech = rand() > 0.08;
    if (hasSpeech) coverageHits.speech++;

    // Sentiment: depends on speech being usable.
    const hasSentiment = hasSpeech && rand() > 0.05;
    let sentimentLabel: SentimentLabel | null = null;
    if (hasSentiment) {
      const r = rand();
      sentimentLabel = r < 0.62 ? "neutral" : r < 0.88 ? "positive" : "negative";
      sentimentCounts[sentimentLabel]++;
      coverageHits.sentiment++;
    }

    // Topics: sparser modality.
    const hasTopics = rand() > 0.18;
    let topics: TopicItem[] | null = null;
    if (hasTopics) {
      const count = 1 + Math.floor(rand() * 2);
      const chosen = new Set<string>();
      while (chosen.size < count) chosen.add(pick(TOPIC_POOL, rand));
      topics = Array.from(chosen).map((label) => ({
        label,
        confidence: round(0.5 + rand() * 0.48, 2),
      }));
      topics.forEach((t) => {
        topicCounts[t.label] = (topicCounts[t.label] ?? 0) + 1;
      });
      coverageHits.topics++;
    }

    // Summary: present when at least one modality had signal.
    const hasSummary = hasSpeech || hasVision;
    if (hasSummary) coverageHits.summary++;

    // Fusion: combines modalities into an evidence-strength score.
    const hasFusion = hasSpeech || hasVision || hasSentiment;
    let fusionStrength: number | null = null;
    let dominant: Modality | null = null;
    if (hasFusion) {
      fusionStrength = round(0.35 + rand() * 0.6, 2);
      fusionSum += fusionStrength;
      fusionCount++;
      coverageHits.fusion++;
      const candidates: Modality[] = [];
      if (hasSpeech) candidates.push("speech");
      if (hasVision) candidates.push("vision");
      if (hasSentiment) candidates.push("sentiment");
      if (topics) candidates.push("topics");
      dominant = pick(candidates, rand);
      dominantModalityCounts[dominant] =
        (dominantModalityCounts[dominant] ?? 0) + 1;
    }

    events.push({
      id: `${videoId}-event-${i + 1}`,
      index: i + 1,
      startTime: start,
      endTime: end,
      vision: hasVision ? { faces } : { faces: [] },
      speech: hasSpeech
        ? { transcript: pick(TRANSCRIPT_POOL, rand), confidence: round(0.6 + rand() * 0.38, 2) }
        : { transcript: null, confidence: null },
      sentiment: { label: sentimentLabel, confidence: hasSentiment ? round(0.55 + rand() * 0.4, 2) : null },
      topics,
      summary: hasSummary
        ? { text: summarize(hasSpeech, topics, sentimentLabel) }
        : { text: null },
      fusion: { evidenceStrength: fusionStrength, dominantModality: dominant },
    });
  }

  const coverage: CoverageMap = {
    vision: mkCoverage(coverageHits.vision, eventCount),
    speech: mkCoverage(coverageHits.speech, eventCount),
    sentiment: mkCoverage(coverageHits.sentiment, eventCount),
    topics: mkCoverage(coverageHits.topics, eventCount),
    summary: mkCoverage(coverageHits.summary, eventCount),
    fusion: mkCoverage(coverageHits.fusion, eventCount),
  };

  const overall =
    (coverage.vision.percentage +
      coverage.speech.percentage +
      coverage.sentiment.percentage +
      coverage.topics.percentage +
      coverage.summary.percentage +
      coverage.fusion.percentage) /
    6;

  const metrics: VideoMetrics = {
    videoId,
    events: eventCount,
    durationSeconds,
    coverage,
    sentimentDistribution: sentimentCounts,
    topicDistribution: topicCounts,
    dominantModalities: dominantModalityCounts,
    averageFusionConfidence: fusionCount > 0 ? round(fusionSum / fusionCount, 3) : null,
    averageFacesPerEvent: eventCount > 0 ? round(faceSum / eventCount, 2) : null,
    overallModalityCoverage: round(overall, 2),
  };

  return { events, metrics };
}

function mkCoverage(hits: number, total: number) {
  return {
    events: hits,
    percentage: total > 0 ? round((hits / total) * 100, 1) : 0,
  };
}

function summarize(
  hasSpeech: boolean,
  topics: TopicItem[] | null,
  sentiment: SentimentLabel | null
): string {
  const topicPart = topics?.length
    ? `discusses ${topics.map((t) => t.label).join(" and ")}`
    : "shows limited verbal content";
  const sentimentPart = sentiment ? ` with a ${sentiment} tone` : "";
  return hasSpeech
    ? `The speaker ${topicPart}${sentimentPart}.`
    : `Visual content only ${topicPart}${sentimentPart}.`;
}

function hashString(str: string): number {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    hash = (hash << 5) - hash + str.charCodeAt(i);
    hash |= 0;
  }
  return Math.abs(hash);
}
