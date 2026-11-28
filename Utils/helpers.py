"""Video I/O, geometry and single-face temporal smoothing."""
import os
import csv
import cv2 as cv
import numpy as np
from Utils.landmarks import Landmark


class Helpers:
    _prev_pts = None
    _alpha = 0.7
    _last_landmarks = None

    @staticmethod
    def ensure_dirs(output_video, csv_path=None, save_csv=False):
        for path in [output_video] + ([csv_path] if save_csv and csv_path else []):
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)

    @staticmethod
    def check_files(paths):
        for p in paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f'Missing file: {p}')

    @staticmethod
    def open_video(input_path, output_path):
        cap = cv.VideoCapture(input_path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError('Cannot open input video.')
        fps = cap.get(cv.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        for codec in ('mp4v', 'avc1', 'XVID'):
            writer = cv.VideoWriter(output_path, cv.VideoWriter_fourcc(*codec), fps, (w, h))
            if writer.isOpened():
                return cap, writer, fps, w, h
            writer.release()
        cap.release()
        raise RuntimeError('Cannot open VideoWriter with common codecs (mp4v/avc1/XVID).')

    @staticmethod
    def init_csv(csv_path):
        f = open(csv_path, 'w', newline='', encoding='utf-8')
        writer = csv.writer(f)
        writer.writerow(['frame_idx'] + [f'x{i}' for i in range(68)] + [f'y{i}' for i in range(68)])
        return f, writer

    @staticmethod
    def pad_box(x, y, w, h, scale, W, H):
        cx, cy = x + w/2.0, y + h/2.0
        nw, nh = w * scale, h * scale
        nx, ny = int(max(0, cx - nw/2.0)), int(max(0, cy - nh/2.0))
        nw, nh = int(min(nw, W - nx)), int(min(nh, H - ny))
        return nx, ny, nw, nh

    @staticmethod
    def set_smoothing(alpha=0.7):
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must be in [0, 1]')
        Helpers._alpha = float(alpha)

    @staticmethod
    def reset_smoothing():
        Helpers._prev_pts = None
        Helpers._last_landmarks = None

    @staticmethod
    def process_frame(frame, frame_idx, det, facemark, conf_thresh, max_faces,
                      csv_writer=None, save_csv=False, pad_scale=1.25,
                      draw_boxes=True, connect=True, skip=False, alpha=None):
        if max_faces != 1:
            raise ValueError('Temporal smoothing supports exactly one face')
        a = Helpers._alpha if alpha is None else float(alpha)
        if not 0 <= a <= 1:
            raise ValueError('alpha must be in [0, 1]')
        if skip:
            for pts in Helpers._last_landmarks or []:
                Landmark.draw_landmarks(frame, pts, connect=connect)
            return frame
        boxes = det.detect_faces_dnn(frame, conf_thresh)
        if len(boxes) > max_faces:
            boxes = sorted(boxes, key=lambda b: b[2]*b[3], reverse=True)[:max_faces]
        if not boxes:
            Helpers.reset_smoothing()
            return frame
        H, W = frame.shape[:2]
        boxes = [Helpers.pad_box(x, y, bw, bh, pad_scale, W, H) for x, y, bw, bh in boxes]
        try:
            ok, landmarks = facemark.fit(frame, np.array(boxes, dtype=np.int32))
        except cv.error:
            Helpers.reset_smoothing()
            return frame
        if not ok or landmarks is None or len(landmarks) != 1:
            Helpers.reset_smoothing()
            return frame
        pts = np.asarray(landmarks[0]).reshape(-1, 2)
        if pts.shape != (68, 2) or not np.isfinite(pts).all():
            Helpers.reset_smoothing()
            return frame
        smooth = pts.copy() if Helpers._prev_pts is None else a * Helpers._prev_pts + (1-a) * pts
        Helpers._prev_pts = smooth
        Helpers._last_landmarks = [smooth]
        Landmark.draw_landmarks(frame, smooth, connect=connect)
        if save_csv and csv_writer:
            csv_writer.writerow([frame_idx] + smooth[:,0].astype(float).tolist() + smooth[:,1].astype(float).tolist())
        if draw_boxes:
            for x, y, bw, bh in boxes:
                cv.rectangle(frame, (x, y), (x+bw, y+bh), (0,150,255), 1)
        return frame
