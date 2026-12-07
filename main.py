
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

VEHICLES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

COLORS = {
    "Car": (0, 255, 0),
    "Motorcycle": (255, 200, 0),
    "Bus": (0, 165, 255),
    "Truck": (255, 0, 255)
}


def main():
    parser = argparse.ArgumentParser(
        description="Smart Traffic Monitoring and Vehicle Counting System"
    )

    parser.add_argument("--source", required=True)
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--line-position", type=float, default=0.60)
    parser.add_argument("--output", default="outputs/traffic_counted.mp4")
    parser.add_argument("--show", action="store_true")

    args = parser.parse_args()

    if not 0 < args.line_position < 1:
        raise SystemExit("Line position must be between 0 and 1.")

    source = int(args.source) if args.source.isdigit() else args.source

    print("Loading YOLO model...")
    model = YOLO(args.weights)

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1:
        fps = 25

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        cap.release()
        raise SystemExit("Unable to read video dimensions.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise SystemExit("Unable to create output video.")

    counting_line = int(height * args.line_position)

    counts = defaultdict(int)
    counted_ids = set()
    previous_y = {}

    frame_number = 0

    print("Processing video...")
    print("Please wait. Processing may take time on CPU.")

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=args.confidence,
                classes=list(VEHICLES.keys()),
                imgsz=args.imgsz,
                verbose=False
            )[0]

            # Counting line
            cv2.line(
                frame,
                (0, counting_line),
                (width, counting_line),
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "COUNTING LINE",
                (10, max(25, counting_line - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            # Vehicle detection and tracking
            if result.boxes is not None and result.boxes.id is not None:

                boxes = result.boxes.xyxy.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                track_ids = result.boxes.id.cpu().numpy().astype(int)
                confidences = result.boxes.conf.cpu().numpy()

                for box, class_id, track_id, confidence in zip(
                    boxes, class_ids, track_ids, confidences
                ):

                    if class_id not in VEHICLES:
                        continue

                    x1, y1, x2, y2 = map(int, box)
                    center_y = (y1 + y2) // 2

                    vehicle_name = VEHICLES[class_id]
                    color = COLORS[vehicle_name]

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    label = f"{vehicle_name} ID:{track_id} {confidence:.2f}"

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(20, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2
                    )

                    # Count vehicle only once when it crosses the line
                    if (
                        track_id in previous_y
                        and track_id not in counted_ids
                    ):

                        old_y = previous_y[track_id]

                        crossed = (
                            old_y < counting_line <= center_y
                            or old_y > counting_line >= center_y
                        )

                        if crossed:
                            counts[vehicle_name] += 1
                            counted_ids.add(track_id)

                    previous_y[track_id] = center_y

            # Dashboard overlay
            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (8, 8),
                (270, 175),
                (15, 15, 15),
                -1
            )

            cv2.addWeighted(
                overlay,
                0.70,
                frame,
                0.30,
                0,
                frame
            )

            cv2.putText(
                frame,
                "SMART TRAFFIC MONITOR",
                (17, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            y = 62

            for name in ("Car", "Motorcycle", "Bus", "Truck"):

                cv2.putText(
                    frame,
                    f"{name}: {counts[name]}",
                    (17, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    COLORS[name],
                    2
                )

                y += 24

            cv2.putText(
                frame,
                f"Total Vehicles: {sum(counts.values())}",
                (17, y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Frame: {frame_number}",
                (width - 180, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            writer.write(frame)

            if args.show:
                cv2.imshow("Smart Traffic Monitoring", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\nProcessing stopped by user.")

    finally:
        cap.release()
        writer.release()

        if args.show:
            cv2.destroyAllWindows()

    print("\nProcessing finished.")
    print("------------------------------")
    print("Vehicle Count Summary")

    for name in ("Car", "Motorcycle", "Bus", "Truck"):
        print(f"{name}: {counts[name]}")

    print("------------------------------")
    print(f"Total Vehicles: {sum(counts.values())}")
    print(f"Processed Frames: {frame_number}")
    print(f"Output Video: {output_path.resolve()}")


if __name__ == "__main__":
    main()
