import math

import cv2


class VideoSource:
    def __init__(self, video_path):
        self.video_path = video_path

    def frames(self):
        """
        Preserved existing public interface.

        Yields decoded frames only. Existing callers using:

            for frame in source.frames():
                ...

        continue to work unchanged.
        """
        for frame, _, _, _ in self.frames_with_metadata():
            yield frame

    def frames_with_metadata(self):
        """
        Yield:
            (frame, frame_index, media_timestamp_s, timestamp_is_approximate)

        `media_timestamp_s` may be None.

        Timestamp policy:
        - Prefer cv2.CAP_PROP_POS_MSEC when it is finite, non-negative, and
          strictly greater than the last timestamp actually yielded.
        - Otherwise fall back to frame_index / fps, again only if it is
          strictly greater than the last timestamp actually yielded.
        - If neither source produces a valid, monotonic timestamp (for
          example, FPS is invalid, or a fallback would go backwards relative
          to the last yielded value), yield None. Callers must treat None as
          "no usable media timestamp; skip IMU synchronization for this
          frame."
        - Never substitute a frame index for a timestamp in seconds.
        - Never use wall-clock processing time.
        """
        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open video: {self.video_path}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            fps_is_valid = math.isfinite(fps) and fps > 0.0
        except (TypeError, ValueError):
            fps = None
            fps_is_valid = False

        # Tracks the last timestamp actually yielded (None is not counted).
        # Every new candidate must be strictly greater than this value.
        last_output_ts = None
        frame_index = 0

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                media_timestamp_s = None
                timestamp_is_approximate = True

                # 1) Try the container/media timestamp.
                candidate_ts = None
                if (
                    isinstance(pos_msec, (int, float))
                    and math.isfinite(pos_msec)
                    and pos_msec >= 0.0
                ):
                    candidate_ts = float(pos_msec) / 1000.0

                if candidate_ts is not None and (
                    last_output_ts is None or candidate_ts > last_output_ts
                ):
                    media_timestamp_s = candidate_ts
                    timestamp_is_approximate = False

                # 2) Fall back to FPS-derived timestamp, still respecting
                #    monotonicity against the last yielded value.
                if media_timestamp_s is None and fps_is_valid:
                    fallback_ts = frame_index / fps
                    if last_output_ts is None or fallback_ts > last_output_ts:
                        media_timestamp_s = fallback_ts
                        timestamp_is_approximate = True

                # 3) Otherwise: no usable timestamp. Leave as None so callers
                #    skip IMU synchronization rather than receiving a
                #    fabricated or out-of-order time value.

                if media_timestamp_s is not None:
                    last_output_ts = media_timestamp_s

                yield (
                    frame,
                    frame_index,
                    media_timestamp_s,
                    timestamp_is_approximate,
                )

                frame_index += 1
        finally:
            cap.release()