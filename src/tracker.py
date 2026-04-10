from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
import logging

logger = logging.getLogger(__name__)

class ObjectTracker:
    def __init__(self):
        self.tracker = DeepSort(
            max_age=30,
            n_init=3,
            max_iou_distance=0.7
        )
        self.track_history = {}
        logger.info("DeepSORT tracker initialized!")

    def update(self, detections, frame):
        """
        Update tracker with new detections
        Returns: tracks with IDs
        """
        if not detections:
            return []

        # Format for DeepSORT
        # Expected: ([x1,y1,w,h], confidence, class)
        det_list = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            w = x2 - x1
            h = y2 - y1
            det_list.append((
                [x1, y1, w, h],
                det['confidence'],
                det['class_name']
            ))

        # Update tracker
        tracks = self.tracker.update_tracks(
            det_list, frame=frame
        )

        # Format output
        active_tracks = []
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()
            class_name = track.get_det_class()

            active_tracks.append({
                'track_id': track_id,
                'bbox': ltrb.tolist(),
                'class_name': class_name
            })

            # Store history
            if track_id not in self.track_history:
                self.track_history[track_id] = []
            cx = (ltrb[0] + ltrb[2]) / 2
            cy = (ltrb[1] + ltrb[3]) / 2
            self.track_history[track_id].append((cx, cy))

        return active_tracks

    def get_stats(self):
        """Get tracking statistics"""
        return {
            'total_tracks': len(self.track_history),
            'active_tracks': len(self.track_history)
        }