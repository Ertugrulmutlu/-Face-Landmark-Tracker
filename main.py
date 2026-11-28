"""Offline single-face landmark extraction and annotated video export."""
import argparse
from pathlib import Path

import cv2 as cv
from Utils.helpers import Helpers
from Utils.detector import Detector

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'video/example.mp4')
    p.add_argument('--output', type=Path, default=ROOT/'runs/annotated.mp4')
    p.add_argument('--csv', type=Path, default=ROOT/'runs/landmarks.csv')
    p.add_argument('--no-csv', action='store_true')
    p.add_argument('--confidence', type=float, default=0.6)
    p.add_argument('--alpha', type=float, default=0.7, help='Weight of previous landmarks')
    p.add_argument('--skip', type=int, default=0, help='Frames to skip between detections')
    p.add_argument('--proto', type=Path, default=ROOT/'model/deploy.prototxt')
    p.add_argument('--weights', type=Path, default=ROOT/'model/res10_300x300_ssd_iter_140000_fp16.caffemodel')
    p.add_argument('--lbf', type=Path, default=ROOT/'model/lbfmodel.yaml')
    p.add_argument('--overwrite', action='store_true', help='Allow replacing existing outputs')
    args = p.parse_args(argv)
    if not 0 <= args.confidence <= 1 or not 0 <= args.alpha <= 1 or args.skip < 0:
        p.error('confidence and alpha must be in [0,1]; skip must be non-negative')
    inputs = {x.resolve() for x in (args.input, args.proto, args.weights, args.lbf)}
    outputs = [args.output] + ([] if args.no_csv else [args.csv])
    if len({x.resolve() for x in outputs}) != len(outputs) or any(x.resolve() in inputs for x in outputs):
        p.error('Output paths must be distinct and must not overwrite inputs or model files')
    if not args.overwrite and any(x.exists() for x in outputs):
        p.error('An output already exists; choose a different path or pass --overwrite')
    return args


def main(argv=None):
    args = parse_args(argv)
    Helpers.check_files([str(x) for x in (args.input, args.proto, args.weights, args.lbf)])
    det = Detector(str(args.proto), str(args.weights))
    det.load_face_detector()
    det.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    det.net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    if not hasattr(cv, 'face'):
        raise RuntimeError('Install opencv-contrib-python for Facemark LBF')
    facemark = cv.face.createFacemarkLBF()
    facemark.loadModel(str(args.lbf))
    Helpers.reset_smoothing()
    Helpers.ensure_dirs(str(args.output), str(args.csv), not args.no_csv)
    cap, writer, _, _, _ = Helpers.open_video(str(args.input), str(args.output))
    csv_file = csv_writer = None
    frame_idx = 0
    try:
        if not args.no_csv:
            csv_file, csv_writer = Helpers.init_csv(str(args.csv))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = Helpers.process_frame(frame, frame_idx, det, facemark,
                args.confidence, 1, csv_writer, not args.no_csv,
                skip=frame_idx % (args.skip + 1) != 0, alpha=args.alpha)
            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
        if csv_file:
            csv_file.close()
        Helpers.reset_smoothing()
    print(f'Processed {frame_idx} frames. Video: {args.output}')
    if not args.no_csv:
        print(f'Landmarks: {args.csv}')


if __name__ == '__main__':
    main()
