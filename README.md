# Smart Traffic Monitoring and Vehicle Counting System

Detects and tracks Cars, Motorcycles, Buses and Trucks in a traffic video, then counts each tracked vehicle when it crosses a virtual horizontal line.

## Technologies
- Python
- YOLOv8n (COCO pretrained weights)
- OpenCV
- ByteTrack multi-object tracking

## Setup (PowerShell, VS Code terminal)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run

Place a traffic video in this folder, for example `traffic.mp4`.

```powershell
python main.py --source traffic.mp4
```

Show annotated preview:
```powershell
python main.py --source traffic.mp4 --show
```

Use webcam:
```powershell
python main.py --source 0 --show
```

Adjust counting line (60% of frame height by default):
```powershell
python main.py --source traffic.mp4 --line-position 0.65 --confidence 0.4 --show
```

Output is saved to `outputs/traffic_counted.mp4`.

## How it works
1. YOLOv8n detects vehicles in each frame.
2. ByteTrack assigns tracking IDs to detected vehicles.
3. The program tracks each vehicle's vertical centre position.
4. When an ID crosses the horizontal counting line, its vehicle class count increases once.
5. The annotated video shows bounding boxes, IDs and class-wise totals.

## Notes / limitations
- The pretrained COCO model recognizes the four listed vehicle classes without custom training.
- First run downloads `yolov8n.pt`, so internet is required.
- This counts vehicles crossing the line, not vehicles simply visible in one still image.
- Use a fixed camera and a clear traffic video. Occlusion, camera movement, dense traffic or ID switches can affect counts.
- This is a starter/demo system; validate counts before using them for official traffic statistics.
