"use client";

import { forwardRef, useImperativeHandle, useRef } from "react";
import { PlayCircle } from "lucide-react";

export interface VideoPlayerHandle {
  seekTo: (seconds: number) => void;
}

interface VideoPlayerProps {
  src: string | null;
  onTimeUpdate?: (time: number) => void;
}

export const VideoPlayer = forwardRef<VideoPlayerHandle, VideoPlayerProps>(
  ({ src, onTimeUpdate }, ref) => {
    const videoRef = useRef<HTMLVideoElement>(null);

    useImperativeHandle(ref, () => ({
      seekTo: (seconds: number) => {
        if (videoRef.current) {
          videoRef.current.currentTime = seconds;
          videoRef.current.play().catch(() => {});
        }
      },
    }));

    if (!src) {
      return (
        <div className="flex aspect-video w-full items-center justify-center rounded-xl border border-base-border bg-base-surface">
          <div className="flex flex-col items-center gap-2 text-ink-faint">
            <PlayCircle size={28} strokeWidth={1.25} />
            <span className="text-sm">Video source unavailable</span>
          </div>
        </div>
      );
    }

    return (
      <div className="overflow-hidden rounded-xl border border-base-border bg-black">
        <video
          ref={videoRef}
          src={src}
          controls
          className="aspect-video w-full bg-black"
          onTimeUpdate={(e) => onTimeUpdate?.(e.currentTarget.currentTime)}
        />
      </div>
    );
  }
);
VideoPlayer.displayName = "VideoPlayer";
