# 

# \# Smart Traffic Monitoring and Vehicle Counting System

# 

# An AI-powered traffic monitoring system that detects, tracks, and counts vehicles from traffic videos using YOLOv8 and ByteTrack.

# 

# The system detects Cars, Motorcycles, Buses, and Trucks and counts each tracked vehicle when it crosses a virtual horizontal counting line.

# 

# \## Features

# 

# \- Real-time vehicle detection on video frames

# \- Vehicle tracking with unique tracking IDs

# \- Automatic vehicle counting using line crossing

# \- Class-wise vehicle counting

# \- Annotated output video with bounding boxes

# \- Dashboard displaying vehicle counts

# \- Supports video files and webcam input

# 

# \## Technologies Used

# 

# \- Python

# \- YOLOv8n (COCO Pretrained Model)

# \- OpenCV

# \- ByteTrack

# \- NumPy

# 

# \## Project Structure

# 

# ```text

# Smart-Traffic-Monitoring-Vehicle-Counting/

# │

# ├── main.py

# ├── requirements.txt

# ├── README.md

# ├── .gitignore

# │

# ├── traffic\_video/

# │   └── ADD\_VIDEO\_HERE.txt

# │

# └── outputs/

# &#x20;   └── README.txt

# ```

# 

# \## Installation

# 

# \### 1. Clone the Repository

# 

# ```powershell

# git clone https://github.com/omdhumal2195-hash/Smart-Traffic-Monitoring-Vehicle-Counting.git

# ```

# 

# \### 2. Open Project Folder

# 

# ```powershell

# cd Smart-Traffic-Monitoring-Vehicle-Counting

# ```

# 

# \### 3. Create Virtual Environment

# 

# ```powershell

# python -m venv .venv

# ```

# 

# \### 4. Activate Virtual Environment

# 

# ```powershell

# .venv\\Scripts\\Activate.ps1

# ```

# 

# If PowerShell blocks activation:

# 

# ```powershell

# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# .venv\\Scripts\\Activate.ps1

# ```

# 

# \### 5. Install Dependencies

# 

# ```powershell

# python -m pip install --upgrade pip

# pip install -r requirements.txt

# ```

# 

# \## How to Run

# 

# \### 1. Add Traffic Video

# 

# Place your traffic video inside the `traffic\_video` folder.

# 

# Example:

# 

# `traffic\_video/traffic.mp4`

# 

# \### 2. Run Vehicle Detection and Counting

# 

# ```powershell

# python main.py --source traffic\_video/traffic.mp4 --imgsz 416 --output outputs/traffic\_counted.mp4

# ```

# 

# \### 3. Use Webcam

# 

# ```powershell

# python main.py --source 0 --show

# ```

# 

# Note: Webcam support depends on your system and camera availability.

# 

# \## How It Works

# 

# 1\. YOLOv8n detects vehicles in each video frame.

# 2\. ByteTrack assigns unique tracking IDs to detected vehicles.

# 3\. The system tracks the centre position of each vehicle.

# 4\. When a tracked vehicle crosses the virtual horizontal line, its count increases once.

# 5\. The output video displays bounding boxes, tracking IDs, and vehicle counts.

# 

# \## Vehicle Classes

# 

# | Vehicle | COCO Class ID |

# |---|---:|

# | Car | 2 |

# | Motorcycle | 3 |

# | Bus | 5 |

# | Truck | 7 |

# 

# \## Output

# 

# The processed video is saved in the `outputs` folder.

# 

# Example:

# 

# `outputs/traffic\_counted.mp4`

# 

# The terminal also displays the class-wise vehicle count and total vehicle count.

# 

# \## Notes and Limitations

# 

# \- Uses YOLOv8n pretrained COCO weights.

# \- The first run downloads `yolov8n.pt`; internet access is required.

# \- Counts vehicles crossing the virtual line, not simply vehicles visible in a frame.

# \- Fixed camera positioning and clear traffic videos provide better results.

# \- Occlusion, camera movement, dense traffic, and tracking ID switches may affect counting accuracy.

# \- This is a demonstration project. Validate results before using them for official traffic statistics.

# 

# \## Author

# 

# \*\*Om Ravindra Dhumal\*\*

# 

# \## License

# 

# This project is available for educational and demonstration purposes.



