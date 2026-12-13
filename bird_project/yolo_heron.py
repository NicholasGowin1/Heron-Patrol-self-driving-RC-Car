import argparse
import os
import signal
import time
from collections import deque
from pathlib import Path

PAD = 0.08  # context around each box; must match prepare_data.py
SCRIPT_DIR = Path(__file__).resolve().parent
IGNORE = {"person", "tree", "rock", "fence", "car", "plant", "branch",
          "sign", "building", "boat", "dog", "cat"}


def square_crop(frame, box, pad=PAD):
    """Square region centred on the box (plus padding), kept inside the frame."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    side = min(max(x2 - x1, y2 - y1) * (1 + 2 * pad), width, height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = int(round(min(max(cx - side / 2, 0), width - side)))
    top = int(round(min(max(cy - side / 2, 0), height - side)))
    s = int(round(side))
    return frame[top:top + s, left:left + s]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class HeronTracker:
    """Follows each bird across frames; confirms it only on repeated heron votes."""

    def __init__(self, window=5, min_votes=3, iou_thr=0.3, max_missed=8):
        self.window, self.min_votes = window, min_votes
        self.iou_thr, self.max_missed = iou_thr, max_missed
        self.tracks = []  # each: {"box", "votes", "missed"}

    def update(self, boxes, is_heron):
        """boxes + per-box heron vote -> list of confirmed-heron boxes."""
        pairs = sorted(
            ((iou(t["box"], b), ti, bi)
             for ti, t in enumerate(self.tracks) for bi, b in enumerate(boxes)),
            reverse=True)
        used_t, match = set(), {}
        for score, ti, bi in pairs:
            if score < self.iou_thr:
                break
            if ti in used_t or bi in match:
                continue
            used_t.add(ti)
            match[bi] = ti
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t["missed"] += 1

        confirmed = []
        for bi, (box, vote) in enumerate(zip(boxes, is_heron)):
            if bi in match:
                track = self.tracks[match[bi]]
                track["box"], track["missed"] = box, 0
            else:
                track = {"box": box, "votes": deque(maxlen=self.window), "missed": 0}
                self.tracks.append(track)
            track["votes"].append(bool(vote))
            if sum(track["votes"]) >= self.min_votes:
                confirmed.append(box)
        self.tracks = [t for t in self.tracks if t["missed"] <= self.max_missed]
        return confirmed


class HeronStatus:
    """Tracks seeing/not-seeing a confirmed heron; fires on the falling edge."""

    def __init__(self, pid=None):
        self.pid = os.getppid() if pid is None else pid
        self.seeing = False

    def update(self, seeing):
        """Return True only on the seeing -> not-seeing transition."""
        was, self.seeing = self.seeing, bool(seeing)
        if was and not self.seeing:
            if self.pid and self.pid > 1:
                try:
                    os.kill(self.pid, signal.SIGUSR1)
                except (ProcessLookupError, PermissionError):
                    pass
            return True
        return False


def open_source(args, cv2):
    """Return (grab_frame, close). Default: Pi camera, else webcam 0."""
    if args.source is None:
        try:
            from picamera2 import Picamera2
        except ImportError:
            print("picamera2 not found (not on a Pi), using webcam 0 instead.")
            args.source = "0"
    if args.source is None:
        cam = Picamera2()
        cam.preview_configuration.main.size = (args.cam_size, args.cam_size)
        cam.preview_configuration.main.format = "RGB888"  # arrives as BGR, what OpenCV expects
        cam.preview_configuration.align()
        cam.configure("preview")
        cam.start()
        return cam.capture_array, cam.stop

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")
    return (lambda: cap.read()[1] if cap.isOpened() else None), cap.release


def find_weights(name, *fallbacks):
    for candidate in (name, *fallbacks):
        if not candidate:
            continue
        for base in (Path.cwd(), SCRIPT_DIR):
            if (base / candidate).exists():
                return str(base / candidate)
    return None


def run(args):
    import cv2
    from ultralytics import YOLO

    detector_path = find_weights(args.detector, "bird_det.pt", "world_birds.pt", "weights.pt")
    classifier_path = find_weights(args.classifier, "species.pt")
    if not detector_path:
        raise SystemExit("No detector weights found. Put bird_det.pt (or weights.pt) next to this script.")
    print(f"Detector:   {detector_path}")
    print(f"Classifier: {classifier_path or 'none (detector labels only)'}")

    detector = YOLO(detector_path)
    classifier = YOLO(classifier_path) if classifier_path else None
    tracker = HeronTracker(args.window, args.min_votes)
    grab, close = open_source(args, cv2)
    font, fps, last = cv2.FONT_HERSHEY_SIMPLEX, 0.0, time.perf_counter()
    last_signal = float("-inf")
    status = HeronStatus(args.signal_pid)
    got_frame = False

    while True:
        frame = grab()
        if frame is None:
            if not got_frame:
                print("Could not read any frames. Try --source 1 or --source path/to/clip.mp4")
            break
        got_frame = True

        result = detector(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        boxes, votes = [], []
        for box, cls_id in zip(result.boxes.xyxy.cpu().numpy(),
                               result.boxes.cls.cpu().numpy()):
            name = str(detector.names[int(cls_id)]).lower()
            if name in IGNORE:
                continue
            box = tuple(float(v) for v in box)
            if classifier is None:
                vote = name == "heron"
            else:
                crop = square_crop(frame, box)
                if args.grayscale and crop.size:
                    crop = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                                        cv2.COLOR_GRAY2BGR)
                vote = False
                if crop.size:
                    probs = classifier(crop, imgsz=args.cls_imgsz, verbose=False)[0].probs
                    vote = (classifier.names[int(probs.top1)].lower() == "heron"
                            and float(probs.top1conf) >= args.species_conf)
            boxes.append(box)
            votes.append(vote)

        herons = tracker.update(boxes, votes)
        for x1, y1, x2, y2 in herons:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
            cv2.putText(frame, "heron", (int(x1), max(int(y1) - 6, 14)),
                        font, 0.6, (0, 200, 0), 2, cv2.LINE_AA)
        if herons and time.monotonic() - last_signal >= args.signal_cooldown:
            print(f"HERON {len(herons)}", flush=True)
            last_signal = time.monotonic()
        if status.update(bool(herons)):
            print("NO_HERON", flush=True)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
        last = now
        cv2.putText(frame, f"herons: {len(herons)}  FPS: {fps:.1f}", (10, 28),
                    font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Heron tracker", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Heron-only tracker")
    ap.add_argument("--detector", default=None, help="stage 1 weights (default: bird_det.pt, else weights.pt)")
    ap.add_argument("--classifier", default=None, help="stage 2 weights (default: species.pt if it exists)")
    ap.add_argument("--source", default=None, help="0 for a webcam, or a video path; default Pi camera")
    ap.add_argument("--imgsz", type=int, default=640, help="detector input size")
    ap.add_argument("--conf", type=float, default=0.25, help="detector confidence threshold")
    ap.add_argument("--cls-imgsz", type=int, default=224, help="classifier input size")
    ap.add_argument("--species-conf", type=float, default=0.70,
                    help="min classifier confidence for a heron vote")
    ap.add_argument("--window", type=int, default=5, help="frames of history per bird")
    ap.add_argument("--min-votes", type=int, default=3,
                    help="heron votes needed within the window to confirm")
    ap.add_argument("--signal-cooldown", type=float, default=5.0,
                    help="minimum seconds between HERON lines printed to stdout")
    ap.add_argument("--signal-pid", type=int, default=None,
                    help="PID to send SIGUSR1 to when a heron is lost "
                         "(default: parent process; 0 disables)")
    ap.add_argument("--grayscale", action="store_true",
                    help="only if you built the crops with --grayscale")
    ap.add_argument("--cam-size", type=int, default=1280, help="Pi camera frame size")
    run(ap.parse_args())
