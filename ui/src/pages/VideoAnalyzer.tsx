import { Button } from '@/components/ui/Button';
import { VideoReviewDialog } from '@/components/video/VideoReviewDialog';
import { useLocalVideo } from '@/components/video/useLocalVideo';
import { KeypointOverlay } from '@/components/visualization/KeypointOverlay';
import { LandmarkControl, LandmarkReview } from '@/components/video/landmarks/LandmarkReview';
import { useLandmarks, type ImageDetections } from '@/components/video/landmarks/observations';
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

import { VideoGuides } from '@/components/video/guides/VideoGuides';
import { VideoLens } from '@/components/video/lens/VideoLens';
import { useState, useCallback, useRef, useEffect } from 'react';
import { PoseTimeline } from '@/components/video/timeline/PoseTimeline';
import { usePosePlayback, validPoseClock } from '@/components/video/timeline/playback';
import { apiFetchForm } from '@/api/fetch';
import { StillAlignment } from '@/components/video/stillAlignment/StillAlignment';
import { SwingSequence } from '@/components/video/SwingSequence';
import { ToolShell } from '@/components/layout/ToolShell';
import { AngleInspector } from '@/components/video/angle/AngleInspector';
import {
  VideoForceOverlay,
} from '@/components/video/VideoForceOverlay';
import { ExposureReview } from '@/components/video/exposures/ExposureReview';
import { useTimedForces } from '@/components/video/useTimedForces';

import { TraceButton, TraceWorkspace } from '@/components/video/tracing/VideoTrace';

import { TempoControl } from '@/components/video/tempo/TempoControl';
import { useTempoStudy } from '@/components/video/tempo/useTempoStudy';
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

import { useAngleLayout } from '@/components/video/angle/useAngleLayout';
import { FrameAngleModes } from '@/components/video/angle/PairedAngles';

/** A single pose frame. See issue #1206 */
export interface PoseFrame extends ImageDetections {
  timestamp: number;
  confidence: number;
  joint_angles: Record<string, number>;
}

import { SignalControl } from '@/components/video/signals/SignalControl';

/** Async task status. See issue #1206 */
export interface TaskStatus {
  task_id: string;
  status: 'started' | 'processing' | 'completed' | 'failed';
  progress?: number;
  result?: Record<string, unknown>;
  error?: string;
}

function PoseOverlay({
  frame,
  width,
  height,
}: {
  frame: ImageDetections;
  width: number;
  height: number;
}) {
  const data = useLandmarks(frame);
  if (!data) return null;
  return (
    <KeypointOverlay
      points={data.points}
      coordinates={data.coordinates}
      width={width}
      height={height}
      showVisibility
      scoreStyle
    />
  );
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

/**
 * VideoAnalyzerPage - Full video analysis tool page.
 *
 * See issue #1206
 */
export function VideoAnalyzerPage() {
  return (
    <LandmarkReview>
      <VideoAnalyzer />
    </LandmarkReview>
  );
}

function VideoAnalyzer() {
  const [aligning, setAligning] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [videoUrl, chooseVideo] = useLocalVideo();
  const [reviewing, setReviewing] = useState(false);
  const [analysis, setAnalysis] = useState<VideoAnalysisResult | null>(null);
  const pending = useRef<AbortController | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tracing, setTracing] = useState(false);
  const [estimatorType, setEstimatorType] = useState('mediapipe');
  const lesson = useLesson(file);
  const [minConfidence, setMinConfidence] = useState(0.5);
  const tempo = useTempoStudy(videoUrl);
  const [showOverlay, setShowOverlay] = useState(true);
  const [forcesRequested, setShowForceOverlay] = useState(true);
  const [forceScale, setForceScale] = useState(1.0);
  const [videoDimensions, setVideoDimensions] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  });
  const [clipReady, setClipReady] = useState(false);
  const [exposure, setExposure] = useState<{ end: number; duration: number } | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [positionsOpen, setPositionsOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Read the decoded pixel grid once for guides, pose and calibrated overlays.
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    const update = () => {
      const { videoWidth: width, videoHeight: height } = video;
      setClipReady(Number.isFinite(video.duration) && video.duration > 0);
      setVideoDimensions((old) =>
        old.width === width && old.height === height ? old : { width, height },
      );
    };
    update();
    video.addEventListener('loadedmetadata', update);
    video.addEventListener('resize', update);
    video.addEventListener('durationchange', update);
    return () => {
      video.removeEventListener('loadedmetadata', update);
      video.removeEventListener('resize', update);
      video.removeEventListener('durationchange', update);
    };
  }, [videoUrl]);

  const clock = usePosePlayback(videoRef, analysis?.pose_data);
  const { index: currentFrameIdx, update: handleTimeUpdate, sync } = clock;
  const showForceOverlay = forcesRequested && currentFrameIdx >= 0;
  useEffect(() => () => pending.current?.abort(), []);


  const { glyphs: forceGlyphs, message: forceMessage } = useTimedForces({
    analysis,
    index: currentFrameIdx,
    enabled: showForceOverlay,
    scale: forceScale,
  });

  // Handle file selection
  const handleFileSelect = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const selected = e.target.files?.[0];
      if (selected) {
        setClipReady(false);
        setExposure(null);
        setVideoDimensions({ width: 0, height: 0 });
        setFile(selected);
        setReviewing(false);
        chooseVideo(selected);
        setAnalysis(null);
        pending.current?.abort();
        setLoading(false);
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

    pending.current?.abort();
    const request = new AbortController();
    pending.current = request;
    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const params = new URLSearchParams({
        estimator_type: estimatorType,
        min_confidence: minConfidence.toString(),
        enable_smoothing: 'true',
        pose_preview: 'spread',
      });

      const data = await apiFetchForm<VideoAnalysisResult>(
        `/api/analyze/video?${params.toString()}`,
        formData,
        { signal: request.signal },
      );
      if (request.signal.aborted) return;
      if (!validPoseClock(data.pose_data)) {
        setAnalysis(null);
        throw new Error('Review requires increasing pose timestamps.');
      }
      setAnalysis(data);
      sync();
    } catch (err) {
      if (request.signal.aborted) return;
      setError(err instanceof Error ? err.message : 'Analysis failed');
    } finally {
      if (!request.signal.aborted) setLoading(false);
    }
  }, [file, estimatorType, minConfidence, sync]);

  const currentFrame = analysis?.pose_data[currentFrameIdx] ?? null;

  const leftPanel = (
    <div className="flex flex-col flex-1 min-h-0">
        <div className="p-4 border-b border-gray-700">
          <h1 className="heading-page mb-1">Video Analyzer</h1>
          <p className="text-xs text-gray-400">
            Upload and analyze golf swing videos
          </p>
        </div>

        <div className="px-4 pt-3">
          <Button className="w-full" variant="secondary" onClick={() => {
            videoRef.current?.pause();
            setAligning(true);
          }}>Align Swing Stills</Button>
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
          <div className="px-4 pt-3 space-y-2">
            <Button
              variant="secondary"
              className="w-full"
              disabled={!clipReady}
              disabledReason="Wait for a playable clip with a known duration."
              onClick={() => {
                const video = videoRef.current;
                if (!video || !Number.isFinite(video.duration) || video.duration <= 0) return;
                video.pause();
                setExposure({ end: Math.round(video.currentTime * 1000), duration: video.duration });
              }}
            >
              Swing Exposures
            </Button>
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
          {showOverlay && currentFrame && <LandmarkControl frame={currentFrame} />}

          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={forcesRequested}
              onChange={(e) => setShowForceOverlay(e.target.checked)}
              className="rounded border-gray-600 bg-gray-700"
              data-testid="force-overlay-toggle"
            />
            <span className="text-xs text-gray-300">Show Force / Torque Overlay</span>
          </label>

          {forcesRequested && (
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
              {forceMessage && <p className="mt-1 text-xs text-token-muted">{forceMessage}</p>}
            </div>
          )}
        </div>


        {videoUrl && (
          <div className="border-b border-token-border p-4">
            <TempoControl source={videoUrl} player={videoRef} study={tempo} />
          </div>
        )}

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
          {analysis && videoUrl && (
            <div className="mt-3">
              <AngleInspector
                key={videoUrl}
                source={videoUrl}
                poses={analysis.pose_data}
                videoRef={videoRef}
              />
            </div>
          )}
        </div>

        {videoUrl && <VideoLens source={videoUrl} player={videoRef} />}

        {/* Error */}
        {error && (
          <div className="mx-4 mb-4 text-xs text-red-400 bg-red-900/20 p-2 rounded">
            {error}
          </div>
        )}
    </div>
  );

  const image = videoDimensions.width > 0 && videoDimensions.height > 0 ? videoDimensions : null;
  const mainContent = (
    <div className="flex-1 flex items-center justify-center bg-gray-950 relative min-w-0 min-h-fit p-2 sm:p-4">
        {videoUrl ? (
          <VideoGuides key={videoUrl} videoRef={videoRef} image={image}>
            {(drawing) => (
              <>
                <video
                  ref={videoRef}
                  src={videoUrl}
                  playsInline
                  controls={!drawing}
                  onTimeUpdate={handleTimeUpdate}
                  className="block w-full h-full rounded-lg object-contain"
                  data-testid="video-player"
                />
                {image && showOverlay && currentFrame && (
                  <PoseOverlay
                    frame={currentFrame}
                    width={image.width}
                    height={image.height}
                  />
                )}
                {image && showForceOverlay && (
                  <VideoForceOverlay
                    glyphs={forceGlyphs}
                    width={image.width}
                    height={image.height}
                    scale={forceScale}
                  />
                )}
              </>
            )}
          </VideoGuides>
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

  const angleLayout = useAngleLayout(videoUrl);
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
        <FrameAngleModes layout={angleLayout} available={!!analysis} frame={currentFrame}>
          <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-3">
            Frame Joint Angles (rad)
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
              {analysis ? 'No measured angles at this time' : 'Analyze a video to view joint data'}
            </div>
          )}
        </FrameAngleModes>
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
      actions={videoUrl && (
        <SignalControl
          key={videoUrl}
          source={videoUrl}
          player={videoRef}
          onApply={(time) => {
            if (videoRef.current) videoRef.current.currentTime = time;
          }}
        />
      )}
      primaryActionDisabledReason={primaryDisabledReason}
      leftPanel={leftPanel}
      bottomPanel={videoUrl ? <SwingSequence key={videoUrl} player={videoRef} /> : undefined}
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
      {analysis && (
        <PoseTimeline poses={analysis.pose_data} valid={analysis.valid_frames} clock={clock} />
      )}
      {mainContent}
      {videoUrl && exposure && (
        <ExposureReview source={videoUrl} {...exposure} onDismiss={() => setExposure(null)} />
      )}
      {aligning && <StillAlignment onDismiss={() => setAligning(false)} />}
      {reviewing && videoUrl && (
        <VideoReviewDialog primary={videoUrl} close={() => setReviewing(false)} />
      )}
    </ToolShell>
    </>
  );
}
