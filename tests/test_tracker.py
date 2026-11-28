import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np
from Utils.helpers import Helpers
from main import parse_args
from scripts.plot_landmark_motion import aggregate


class TrackerTests(unittest.TestCase):
    def setUp(self):
        Helpers.reset_smoothing()
        self.frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.det = Mock()
        self.det.detect_faces_dnn.return_value = [(10, 10, 50, 50)]
        self.fit = Mock()
        self.points = np.full((1, 68, 2), 20., dtype=np.float32)
        self.fit.fit.return_value = (True, [self.points])

    def run_frame(self, idx=0, **kwargs):
        return Helpers.process_frame(self.frame.copy(), idx, self.det, self.fit, .6, 1, **kwargs)

    def test_smoothing(self):
        self.run_frame()
        self.fit.fit.return_value = (True, [self.points + 10])
        self.run_frame(1, alpha=.7)
        np.testing.assert_allclose(Helpers._prev_pts, 23.)

    def test_no_face_clears_state(self):
        self.run_frame()
        self.det.detect_faces_dnn.return_value = []
        self.run_frame(1)
        self.assertIsNone(Helpers._last_landmarks)
        self.assertIsNone(Helpers._prev_pts)

    def test_failed_fit_clears_state(self):
        self.run_frame()
        self.fit.fit.return_value = (False, None)
        self.run_frame(1)
        self.assertIsNone(Helpers._last_landmarks)
        self.assertIsNone(Helpers._prev_pts)

    def test_skip_reuses_points_without_csv(self):
        buf = io.StringIO(); writer = csv.writer(buf)
        self.run_frame(save_csv=True, csv_writer=writer)
        self.run_frame(1, skip=True, save_csv=True, csv_writer=writer)
        self.assertEqual(self.det.detect_faces_dnn.call_count, 1)
        self.assertEqual(len(buf.getvalue().splitlines()), 1)
        self.assertEqual(len(buf.getvalue().strip().split(',')), 137)

    def test_padding_bounds(self):
        x,y,w,h = Helpers.pad_box(85,85,15,15,1.25,100,100)
        self.assertTrue(0 <= x < x+w <= 100 and 0 <= y < y+h <= 100)

    def test_csv_schema(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'data.csv'
            f,_ = Helpers.init_csv(path); f.close()
            header = path.read_text().strip().split(',')
            self.assertEqual(len(header), 137)
            self.assertEqual(header[1:69], [f'x{i}' for i in range(68)])
            self.assertEqual(header[69:], [f'y{i}' for i in range(68)])

    def test_invalid_cli_and_output_guard(self):
        with patch('sys.stderr', new=io.StringIO()):
            with self.assertRaises(SystemExit): parse_args(['--skip','-1'])
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/'exists.mp4'; path.touch()
                with self.assertRaises(SystemExit): parse_args(['--output',str(path)])
                self.assertEqual(parse_args(['--output',str(path),'--overwrite','--no-csv']).output,path)

    def test_aggregate_skips_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'sample.csv'; f,w = Helpers.init_csv(p)
            with f:
                for idx,x,y in [(0,0,0),(1,3,4),(3,100,100),(4,103,104)]:
                    w.writerow([idx]+[x]*68+[y]*68)
            self.assertEqual(aggregate(p), [(1,2,5.)])

if __name__ == '__main__': unittest.main()
