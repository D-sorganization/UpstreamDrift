import { Button } from '@/components/ui/Button';
import { VideoReviewDialog } from '@/components/video/VideoReviewDialog';
import { useLocalVideo } from '@/components/video/useLocalVideo';
import { KeypointOverlay } from '@/components/visualization/KeypointOverlay';
/**
 * VideoAnalyzer - Video-based swing analysis tool page.
 *
 * Provides video upload/playback, frame-by-frame analysis with overlay
 * controls, and integration with existing REST video endpoints.
 *
 * See issue #1206
 */
import { Button as PositionButton } from '@/components/ui/Button';
import { PositionStudio } from '@/components/video/positions/PositionStudio';

import { useState, useCallback, useRef, useEffect } from 'react';
import { apiFetchForm } from '@/api/fetch';
import { ToolShell } from '@/components/layout/ToolShell';
import {
  VideoForceOverlay,
  type ProjectedGlyphSetPayload,
} from '@/components/video/VideoForceOverlay';
import { launcherFetch } from '../api/launcherFetch';

import { TraceButton, TraceWorkspace } from '@/components/video/tracing/VideoTrace';

import { useLesson } from '@/components/video/cues/useLesson';
import { LessonControl } from '@/components/video/cues/LessonControl';

/** Video analysis result from the API. See issue #1206 */
export interface VideoAnalysisResult {
  filename: string;
  total_frames: number;
  valid_frames: number;
  average_confidence: number;
  quality_metrics: Record<string, number>;
  pose_data: PoseFrame[];
}

/** A single pose frame. See issue #1206 */
export interface PoseFrame {
  timestamp: number;
  confidence: number;
  joint_angles: Record<string, number>;
  keypoints: Record<string, number[]>;
}

/** Async task status. See issue #1206 */
export interface TaskStatus {
  task_id: string;
  status: 'started' | 'processing' | 'completed' | 'failed';
  progress?: number;
  result?: Record<string, unknown>;
  error?: string;
}
import { VideoLens } from '@/components/video/lens/VideoLens';

/**
 * PoseOverlay - Renders joint keypoints over the video frame.
 */
function PoseOverlay({
  frame,
  width,
  height,
}: {
  frame: PoseFrame | null;
  width: number;
  height: number;
}) {
  if (!frame || !frame.keypoints) return null;

  const points = Object.fromEntries(Object.entries(frame.keypoints)
    .filter(([, coords]) => coords && coords.length >= 2)
    .map(([name, coords]) => [name, {x: coords[0], y: coords[1], visibility: null}]));
  return <KeypointOverlay points={points} coordinates="image_pixels" width={width} height={height} />;
}

/**
 * JointAngleChart - Simple bar chart of joint angles.
 */
function JointAngleChart({
  angles,
}: {
  angles: Record<string, number>;
}) {
  const entries = Object.entries(angles);
  if (entries.length === 0) {
    return (
      <div className="text-xs text-gray-400 italic text-center py-2">
        No joint angle data
      </div>
    );
  }

  const maxAngle = Math.max(...entries.map(([, v]) => Math.abs(v)), 1);

  return (
    <div className="space-y-1" data-testid="joint-angle-chart">
      {entries.slice(0, 12).map(([name, value]) => (
        <div key={name} className="flex items-center gap-2">
          <span className="text-xs text-gray-400 w-24 truncate">{name}</span>
          <div className="flex-1 h-2 bg-gray-700 rounded overflow-hidden">
            <div
              className="h-full bg-blue-500 rounded"
              style={{ width: `${(Math.abs(value) / maxAngle) * 100}%` }}
            />
          </div>
          <span className="text-xs text-gray-300 font-mono w-12 text-right">
            {value.toFixed(1)}
          </span>
        </div>
      ))}
    </div>
  );
}

function findFrameIndex(
  currentTime: number,
  poseData?: PoseFrame[],
  defaultFps: number = 30,
): number {

  if (!poseData || poseData.length === 0) {
    return Math.max(0, Math.round(currentTime * defaultFps));
  }
  let closestIdx = 0;
  let minDiff = Math.abs(currentTime - poseData[0].timestamp);
  for (let i = 1; i < poseData.length; i++) {
    const diff = Math.abs(currentTime - poseData[i].timestamp);
    if (diff < minDiff) {
      minDiff = diff;
      closestIdx = i;
    }
  }
  return closestIdx;
}

/**
 * VideoAnalyzerPage - Full video analysis tool page.
 *
 * See issue #1206
 */
export function VideoAnalyzerPage() {
  const [file, setFile] = useState<File | null>(null);
  const [videoUrl, chooseVideo] = useLocalVideo();
  const [reviewing, setReviewing] = useState(false);
  const [analysis, setAnalysis] = useState<VideoAnalysisResult | null>(null);
  const [currentFrameIdx, setCurrentFrameIdx] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tracing, setTracing] = useState(false);
  const [estimatorType, setEstimatorType] = useState('mediapipe');
  const lesson = useLesson(file);
  const [minConfidence, setMinConfidence] = useState(0.5);
  const [showOverlay, setShowOverlay] = useState(true);
  const [showForceOverlay, setShowForceOverlay] = useState(true);
  const [forceScale, setForceScale] = useState(1.0);
  const [forceGlyphs, setForceGlyphs] = useState<ProjectedGlyphSetPayload | null>(null);
  const [videoDimensions, setVideoDimensions] = useState<{ width: number; height: number }>({
    width: 640,
    height: 480,
  });
  const videoRef = useRef<HTMLVideoElement>(null);
  const [positionsOpen, setPositionsOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Handle video metadata loading (resolves actual video resolution)
  const handleLoadedMetadata = useCallback(() => {
    if (videoRef.current) {
      const w = videoRef.current.videoWidth || 640;
      const h = videoRef.current.videoHeight || 480;
      setVideoDimensions({ width: w, height: h });
    }
  }, []);

  // Frame synchronization: requestVideoFrameCallback with timeupdate fallback
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    let callbackId: number | null = null;
    let isMounted = true;

    type FrameCallback = (now: DOMHighResTimeStamp, metadata?: { mediaTime?: number }) => void;
    const videoWithRfc = video as unknown as {
      requestVideoFrameCallback?: (cb: FrameCallback) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    };

    const onFrame: FrameCallback = (_now, metadata) => {
      if (!isMounted) return;
      const t = metadata?.mediaTime ?? video.currentTime;
      const idx = findFrameIndex(t, analysis?.pose_data);
      setCurrentFrameIdx(idx);
      if (typeof videoWithRfc.requestVideoFrameCallback === 'function') {
        callbackId = videoWithRfc.requestVideoFrameCallback(onFrame);
      }
    };

    if (typeof videoWithRfc.requestVideoFrameCallback === 'function') {
      callbackId = videoWithRfc.requestVideoFrameCallback(onFrame);
    }

    return () => {
      isMounted = false;
      if (callbackId !== null && typeof videoWithRfc.cancelVideoFrameCallback === 'function') {
        videoWithRfc.cancelVideoFrameCallback(callbackId);
      }
    };
  }, [analysis, videoUrl]);

  const handleTimeUpdate = useCallback(() => {
    const video = videoRef.current;
    if (video && typeof (video as unknown as { requestVideoFrameCallback?: unknown }).requestVideoFrameCallback !== 'function') {
      const t = video.currentTime;
      const idx = findFrameIndex(t, analysis?.pose_data);
      setCurrentFrameIdx(idx);
    }
  }, [analysis]);


  // Fetch projected force glyphs when enabled
  useEffect(() => {
    if (!showForceOverlay || !analysis?.filename) {
      setForceGlyphs(null);
      return;
    }
    const sourceId = encodeURIComponent(analysis.filename);
    const url = `/api/overlays/video/${sourceId}/frames/${currentFrameIdx}/glyphs?scale=${forceScale}`;
    let isMounted = true;
    launcherFetch(url)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: ProjectedGlyphSetPayload | null) => {
        if (isMounted && data) {
          setForceGlyphs(data);
        }
      })
      .catch(() => {
        if (isMounted) setForceGlyphs(null);
      });
    return () => {
      isMounted = false;
    };
  }, [showForceOverlay, analysis?.filename, currentFrameIdx, forceScale]);

  // Handle file selection
  const handleFileSelect = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const selected = e.target.files?.[0];
      if (selected) {
        setFile(selected);
        setReviewing(false);
        chooseVideo(selected);
        setAnalysis(null);
        setCurrentFrameIdx(0);
        setError(null);
      }
    },
    [chooseVideo],
  );

  // Upload and analyze
  const handleAnalyze = useCallback(async () => {
    if (!file) {
      setError('Please select a video file first');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const params = new URLSearchParams({
        estimator_type: estimatorType,
        min_confidence: minConfidence.toString(),
        enable_smoothing: 'true',
      });

      const data = await apiFetchForm<VideoAnalysisResult>(
        `/api/analyze/video?${params.toString()}`,
        formData,
      );
      setAnalysis(data);
      setCurrentFrameIdx(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed');
    } finally {
      setLoading(false);
    }
  }, [file, estimatorType, minConfidence]);

  // Frame navigation
  const totalFrames = analysis?.pose_data.length ?? 0;
  const currentFrame =
    analysis && totalFrames > 0
      ? analysis.pose_data[Math.min(currentFrameIdx, totalFrames - 1)]
      : null;

  const handlePrevFrame = useCallback(() => {
    setCurrentFrameIdx((prev) => {
      const nextIdx = Math.max(0, prev - 1);
      if (videoRef.current) {
        const targetTime = analysis?.pose_data[nextIdx]?.timestamp ?? nextIdx / 30;
        videoRef.current.currentTime = targetTime;
      }
      return nextIdx;
    });
  }, [analysis]);

  const handleNextFrame = useCallback(() => {
    setCurrentFrameIdx((prev) => {
      const nextIdx = Math.min(totalFrames - 1, prev + 1);
      if (videoRef.current) {
        const targetTime = analysis?.pose_data[nextIdx]?.timestamp ?? nextIdx / 30;
        videoRef.current.currentTime = targetTime;
      }
      return nextIdx;
    });
  }, [totalFrames, analysis]);


  const leftPanel = (
    <div className="flex flex-col flex-1 min-h-0">
        <div className="p-4 border-b border-gray-700">
          <h1 className="heading-page mb-1">Video Analyzer</h1>
          <p className="text-xs text-gray-400">
            Upload and analyze golf swing videos
          </p>
        </div>

        {/* Upload */}
        <div className="p-4 border-b border-gray-700 space-y-3">
          <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider">
            Video Upload
          </h3>
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*"
            onChange={handleFileSelect}
            className="hidden"
            data-testid="video-file-input"
          />
          <button
            onClick={() => fileInputRef.current?.click()}
            className="w-full py-2 px-4 bg-gray-700 hover:bg-gray-600 text-gray-200 text-sm rounded border border-gray-600 transition-colors"
          >
            {file ? file.name : 'Choose Video File...'}
          </button>
          {file && (
            <div className="text-xs text-gray-400">
              Size: {(file.size / 1024 / 1024).toFixed(1)} MB
            </div>
          )}
          {videoUrl && (
            <TraceButton open={() => setTracing(true)} />
          )}
        </div>

        {videoUrl && (
          <div className="px-4 pt-3">
            <Button className="w-full" onClick={() => {
              videoRef.current?.pause();
              setReviewing(true);
            }}>Compare Videos</Button>
          </div>
        )}

        {/* Analysis Settings */}
        <div className="p-4 border-b border-gray-700 space-y-3">
          {videoUrl && (
            <PositionButton size="sm" variant="secondary" aria-haspopup="dialog" className="w-full"
              onClick={() => setPositionsOpen(true)}>
              Compare positions
            </PositionButton>
          )}
          <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider">
            Settings
          </h3>
          {videoUrl && file && (
            <LessonControl
              key={videoUrl}
              notebook={lesson}
              source={videoUrl}
              file={file}
              player={videoRef}
              onApply={(time) => {
                if (videoRef.current) videoRef.current.currentTime = time;
              }}
            />
          )}

          <div>
            <label className="text-xs text-gray-400 block mb-1">
              Pose Estimator
            </label>
            <select
              value={estimatorType}
              onChange={(e) => setEstimatorType(e.target.value)}
              className="w-full bg-gray-700 text-gray-200 rounded px-2 py-1.5 text-sm border-none focus:ring-1 focus:ring-blue-400"
            >
              <option value="mediapipe">MediaPipe (BlazePose)</option>
              <option value="openpose">OpenPose</option>
            </select>
          </div>

          <div>
            <label className="text-xs text-gray-400 block mb-1">
              Min Confidence: {minConfidence.toFixed(2)}
            </label>
            <input
              type="range"
              min={0.1}
              max={0.95}
              step={0.05}
              value={minConfidence}
              onChange={(e) =>
                setMinConfidence(parseFloat(e.target.value))
              }
              className="w-full h-1.5 bg-gray-600 rounded-lg appearance-none cursor-pointer"
              aria-label="Minimum confidence threshold"
            />
          </div>

          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={showOverlay}
              onChange={(e) => setShowOverlay(e.target.checked)}
              className="rounded border-gray-600 bg-gray-700"
            />
            <span className="text-xs text-gray-300">Show Pose Overlay</span>
          </label>

          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={showForceOverlay}
              onChange={(e) => setShowForceOverlay(e.target.checked)}
              className="rounded border-gray-600 bg-gray-700"
              data-testid="force-overlay-toggle"
            />
            <span className="text-xs text-gray-300">Show Force / Torque Overlay</span>
          </label>

          {showForceOverlay && (
            <div>
              <label className="text-xs text-gray-400 block mb-1">
                Force Scale: {forceScale.toFixed(1)}x
              </label>
              <input
                type="range"
                min={0.1}
                max={5.0}
                step={0.1}
                value={forceScale}
                onChange={(e) => setForceScale(parseFloat(e.target.value))}
                className="w-full h-1.5 bg-gray-600 rounded-lg appearance-none cursor-pointer"
                aria-label="Force scale"
                data-testid="force-scale-slider"
              />
            </div>
          )}
        </div>


        {/* Analyze Button */}
        <div className="p-4 border-b border-gray-700">
          <button
            onClick={handleAnalyze}
            disabled={loading || !file}
            className="w-full py-2 px-4 bg-green-600 hover:bg-green-500 disabled:bg-gray-600 text-white text-sm font-medium rounded transition-colors"
            data-testid="analyze-btn"
          >
            {loading ? 'Analyzing...' : 'Analyze Video'}
          </button>
        </div>

        {/* Frame Navigation */}
        {analysis && (
          <div className="p-4 border-b border-gray-700 space-y-3">
            <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider">
              Frame Navigation
            </h3>

            <div className="flex items-center gap-2">
              <button
                onClick={handlePrevFrame}
                disabled={currentFrameIdx <= 0}
                className="px-3 py-1 bg-gray-700 hover:bg-gray-600 disabled:bg-gray-700/50 text-gray-200 text-xs rounded"
              >
                Prev
              </button>
              <span className="text-xs text-gray-300 font-mono flex-1 text-center">
                {currentFrameIdx + 1} / {totalFrames}
              </span>
              <button
                onClick={handleNextFrame}
                disabled={currentFrameIdx >= totalFrames - 1}
                className="px-3 py-1 bg-gray-700 hover:bg-gray-600 disabled:bg-gray-700/50 text-gray-200 text-xs rounded"
              >
                Next
              </button>
            </div>

            <input
              type="range"
              min={0}
              max={Math.max(0, totalFrames - 1)}
              value={currentFrameIdx}
              onChange={(e) =>
                setCurrentFrameIdx(parseInt(e.target.value, 10))
              }
              className="w-full h-1.5 bg-gray-600 rounded-lg appearance-none cursor-pointer"
              aria-label="Frame scrubber"
            />
          </div>
        )}

        {videoUrl && <VideoLens source={videoUrl} player={videoRef} />}

        {/* Error */}
        {error && (
          <div className="mx-4 mb-4 text-xs text-red-400 bg-red-900/20 p-2 rounded">
            {error}
          </div>
        )}
    </div>
  );

  const mainContent = (
    <div className="flex-1 flex items-center justify-center bg-gray-950 relative min-w-0 min-h-0 p-2 sm:p-4">
        {videoUrl ? (
          <div className="relative w-full max-w-3xl aspect-video" data-testid="video-overlay-container">
            <video
              ref={videoRef}
              src={videoUrl}
              controls
              onLoadedMetadata={handleLoadedMetadata}
              onTimeUpdate={handleTimeUpdate}
              className="w-full h-full rounded-lg"
              data-testid="video-player"
            />
            {showOverlay && currentFrame && (
              <PoseOverlay
                frame={currentFrame}
                width={videoDimensions.width}
                height={videoDimensions.height}
              />
            )}
            {showForceOverlay && (
              <VideoForceOverlay
                glyphs={forceGlyphs}
                width={videoDimensions.width}
                height={videoDimensions.height}
                scale={forceScale}
              />
            )}
          </div>
        ) : (
          <div className="text-center">
            <div className="text-4xl mb-4 text-gray-600">
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="w-16 h-16 mx-auto text-gray-600"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={1}
                  d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z"
                />
              </svg>
            </div>
            <h3 className="text-lg font-semibold text-gray-400 mb-2">
              Upload a Video
            </h3>
            <p className="text-sm text-gray-400 max-w-xs">
              Select a golf swing video to analyze pose estimation,
              joint angles, and swing metrics.
            </p>
          </div>
        )}
        {videoUrl && (
          <TraceWorkspace
            // Prefixed: a sibling tool in this container is keyed by the same URL.
            key={'trace:' + videoUrl}
            open={tracing}
            source={videoUrl}
            player={videoRef}
            close={() => setTracing(false)}
          />
        )}
    </div>
  );

  const rightPanel = (
    <div className="flex flex-col flex-1 min-h-0">
        {/* Summary */}
        <div className="p-4 border-b border-gray-700">
          <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-3">
            Analysis Summary
          </h3>

          {analysis ? (
            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-gray-400">Filename</span>
                <span className="text-gray-200 truncate max-w-[120px]">
                  {analysis.filename}
                </span>
              </div>
              <div className="flex justify-between text-xs">
                <span className="text-gray-400">Total Frames</span>
                <span className="text-gray-200 font-mono">
                  {analysis.total_frames}
                </span>
              </div>
              <div className="flex justify-between text-xs">
                <span className="text-gray-400">Valid Frames</span>
                <span className="text-gray-200 font-mono">
                  {analysis.valid_frames}
                </span>
              </div>
              <div className="flex justify-between text-xs">
                <span className="text-gray-400">Avg Confidence</span>
                <span className="text-blue-400 font-mono">
                  {(analysis.average_confidence * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          ) : (
            <div className="text-xs text-gray-400 italic text-center py-4">
              No analysis yet
            </div>
          )}
        </div>

        {/* Quality Metrics */}
        {analysis && Object.keys(analysis.quality_metrics).length > 0 && (
          <div className="p-4 border-b border-gray-700">
            <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-3">
              Quality Metrics
            </h3>
            <div className="space-y-1">
              {Object.entries(analysis.quality_metrics).map(([key, val]) => (
                <div key={key} className="flex justify-between text-xs">
                  <span className="text-gray-400">{key}</span>
                  <span className="text-gray-200 font-mono">
                    {typeof val === 'number' ? val.toFixed(3) : String(val)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Current Frame Data */}
        <div className="p-4 flex-1">
          <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-3">
            Frame Joint Angles
          </h3>

          {currentFrame ? (
            <>
              <div className="text-xs text-gray-400 mb-2">
                t={currentFrame.timestamp.toFixed(3)}s | conf={' '}
                {(currentFrame.confidence * 100).toFixed(1)}%
              </div>
              <JointAngleChart angles={currentFrame.joint_angles} />
            </>
          ) : (
            <div className="text-xs text-gray-400 italic text-center py-4">
              Analyze a video to view joint data
            </div>
          )}
        </div>
    </div>
  );

  const primaryDisabledReason = !file
    ? 'Select a video file to enable pose analysis'
    : loading
      ? 'Analyzing video frames…'
      : undefined;

  return (
    <>
      {videoUrl && (
        <PositionStudio
          key={videoUrl}
          open={positionsOpen}
          source={videoUrl}
          player={videoRef}
          close={() => setPositionsOpen(false)}
        />
      )}
    <ToolShell
      workspaceId="capture_analyze"
      toolId="video_analyzer"
      toolName="Video Analyzer"
      description="Video-based swing analysis with pose estimation, joint angles, and force overlays"
      primaryActionDisabledReason={primaryDisabledReason}
      leftPanel={leftPanel}
      rightPanel={rightPanel}
      leftPanelLabel="Controls"
      rightPanelLabel="Analysis Results"
      nextStep={{
        title: 'Compare Swing Objectives',
        description:
          'Evaluate competing downswing optimization objectives in Optimize & Train',
        actionLabel: 'Go to Swing Objective Lab',
        href: '/tools/swing-objective-lab',
      }}
    >
      {mainContent}
      {reviewing && videoUrl && (
        <VideoReviewDialog primary={videoUrl} close={() => setReviewing(false)} />
      )}
    </ToolShell>
    </>
  );
}
