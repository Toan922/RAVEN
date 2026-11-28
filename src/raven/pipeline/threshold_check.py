"""
ThresholdCheck (detailed design Figures 6 and 11): the last filter. Keeps the detections at or above the session's
confidence threshold (FR-10.1); for a frame with any left, saves the frame image and publishes a HumanDetected event
on the Detection Event Bus, which triggers Post Discord Alert.
"""

from pathlib import Path

from raven.console.vault import write_image
from raven.event_bus.events import HumanDetected
from raven.pipeline.filter import Filter


class ThresholdCheck(Filter):
    def __init__(self, threshold, frames_dir, bus, drone="", source="", session_id=""):
        """bus must be safe to call from the caller's thread (a ThreadSafeBus)."""
        self.threshold = threshold
        self.frames_dir = Path(frames_dir)
        self.bus = bus
        self.drone = drone
        self.source = str(source)
        self.session_id = session_id
        # HumanDetected events published so far
        self.published = 0

    def process(self, results):
        """
        Yield every result with only its qualifying detections. A frame with people is saved, then published;
        if it can't be saved, nothing is published for it, since subscribers must be able to open the frame.
        """
        for result in results:
            result.detections = [d for d in result.detections if d.confidence >= self.threshold]
            if result.detections and self.save_frame_image(result.frame):
                self.bus.dispatch(HumanDetected(
                    session_id=self.session_id,
                    frame_path=str(self._frame_path(result.frame)),
                    frame_index=result.frame.index,
                    timestamp=result.frame.timestamp,
                    telemetry=result.frame.telemetry,
                    detections=result.detections,
                    drone=self.drone,
                    source=self.source,
                    video_time=result.frame.video_time,
                    frame_width=result.frame.image.shape[1],
                    frame_height=result.frame.image.shape[0],
                ))
                self.published += 1
            yield result

    def _frame_path(self, frame) -> Path:
        if frame.video_time is None:
            # a stream's frame indexes restart after a reconnect, so its frames are named by capture time
            return self.frames_dir / f"frame_{int(frame.timestamp * 1000)}.jpg"
        return self.frames_dir / f"frame_{frame.index:06d}.jpg"

    def save_frame_image(self, frame) -> bool:
        """Save the frame (encrypted when the console turned encryption on). False if it can't be saved."""
        path = self._frame_path(frame)
        if write_image(path, frame.image):
            return True
        print(f"Failed to save frame {frame.index} to {path}, detection not published", flush=True)
        return False
