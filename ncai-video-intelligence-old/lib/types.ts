/**
 * Domain types for the NCAI Multimodal Video Intelligence frontend.
 *
 * These mirror the conceptual shape of the existing Python pipeline's
 * output (metrics.json / events.json). The exact backend schema will be
 * connected later — treat these as the contract the API layer normalizes
 * real responses into, not as ground truth the UI should assume.
 */

export type ProcessingStage =
  | "uploading"
  | "ingestion"
  | "frame_extraction"
  | "face_analysis"
  | "speech_transcription"
  | "sentiment_analysis"
  | "topic_detection"
  | "event_synchronization"
  | "multimodal_fusion"
  | "summary_generation"
  | "complete"
  | "failed";

export const PROCESSING_STAGE_ORDER: ProcessingStage[] = [
  "uploading",
  "ingestion",
  "frame_extraction",
  "face_analysis",
  "speech_transcription",
  "sentiment_analysis",
  "topic_detection",
  "event_synchronization",
  "multimodal_fusion",
  "summary_generation",
  "complete",
];

export const PROCESSING_STAGE_LABEL: Record<ProcessingStage, string> = {
  uploading: "Uploading",
  ingestion: "Video ingestion",
  frame_extraction: "Frame extraction",
  face_analysis: "Face analysis",
  speech_transcription: "Speech transcription",
  sentiment_analysis: "Sentiment analysis",
  topic_detection: "Topic detection",
  event_synchronization: "Event synchronization",
  multimodal_fusion: "Multimodal fusion",
  summary_generation: "Summary generation",
  complete: "Analysis complete",
  failed: "Processing failed",
};

export type VideoStatus = "processing" | "ready" | "failed";

export interface VideoSummary {
  id: string;
  filename: string;
  displayName: string;
  durationSeconds: number;
  uploadedAt: string; // ISO 8601
  status: VideoStatus;
  currentStage?: ProcessingStage;
  eventCount: number;
  overallModalityCoverage: number | null; // 0-100, null if not yet computed
  thumbnailUrl?: string | null;
  videoUrl?: string | null;
  errorMessage?: string | null;
}

export type Modality =
  | "vision"
  | "speech"
  | "sentiment"
  | "topics"
  | "summary"
  | "fusion";

export interface ModalityCoverage {
  events: number;
  percentage: number; // 0-100
}

export type CoverageMap = Record<Modality, ModalityCoverage>;

export interface VideoMetrics {
  videoId: string;
  events: number;
  durationSeconds: number;
  coverage: CoverageMap;
  sentimentDistribution: {
    positive: number;
    neutral: number;
    negative: number;
  };
  topicDistribution: Record<string, number>;
  dominantModalities: Record<string, number>;
  averageFusionConfidence: number | null; // 0-1
  averageFacesPerEvent: number | null;
  overallModalityCoverage: number; // 0-100
}

export type SentimentLabel = "positive" | "neutral" | "negative";

export interface DetectedFace {
  personId: string;
  label: string | null; // human-readable name if recognized, else null
  confidence: number; // 0-1
}

export interface VisionData {
  faces: DetectedFace[];
}

export interface SpeechData {
  transcript: string | null;
  confidence: number | null;
}

export interface SentimentData {
  label: SentimentLabel | null;
  confidence: number | null;
}

export interface TopicItem {
  label: string;
  confidence: number | null;
}

export interface SummaryData {
  text: string | null;
}

export interface FusionData {
  evidenceStrength: number | null; // 0-1, NOT an accuracy metric
  dominantModality: Modality | null;
}

export interface VideoEvent {
  id: string;
  index: number; // 1-based display index within the video
  startTime: number; // seconds
  endTime: number; // seconds
  vision: VisionData | null;
  speech: SpeechData | null;
  sentiment: SentimentData | null;
  topics: TopicItem[] | null;
  summary: SummaryData | null;
  fusion: FusionData | null;
}

export interface AnalyzeJobStatus {
  videoId: string;
  stage: ProcessingStage;
  progress: number; // 0-100 within current stage, informational only
  message?: string;
}

export interface ApiError {
  code: string;
  message: string;
}
