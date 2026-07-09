# Real-Time Depth Estimation

Turn a single webcam into a live depth camera. This is a small Python pipeline
that reads RGB frames from your webcam, runs each frame through a pre-trained
monocular depth model, and renders a heat-mapped depth image next to the original
feed in real time — spatial perception from one ordinary camera, no depth sensor.

```
 [ webcam RGB ]  ──►  resize 384x384  ──►  Depth-Anything (Small)  ──►  normalize  ──►  JET colormap
                                                                                            │
 [ RGB | Depth ] side-by-side window  ◄──────────────────────────────────────────────────┘
```

## What it does

- Captures live frames from the webcam via OpenCV (AVFoundation backend on macOS).
- Runs [Depth-Anything](https://github.com/LiheYoung/Depth-Anything) **Small** —
  a pre-trained monocular depth estimator — on each frame.
- Uses Apple **MPS** (Metal) when available and falls back to CPU automatically.
- Normalizes the raw depth map and applies a JET colormap so near/far reads at a
  glance, then shows the RGB feed and the depth map side by side.

Nearer surfaces render warm (red/yellow), farther surfaces render cool (blue).

## Requirements

- Python 3.9+
- A webcam
- Packages in `requirements.txt` (`torch`, `torchvision`, `opencv-python`, `numpy`)
- The `depth_anything` package from the Depth-Anything project

## Setup

```bash
python -m venv depthenv
source depthenv/bin/activate            # Windows: depthenv\Scripts\activate

pip install -r requirements.txt
pip install git+https://github.com/LiheYoung/Depth-Anything.git
```

The model weights (`LiheYoung/depth-anything-small`) download automatically from
the Hugging Face Hub on first run.

## Run

```bash
python src/live_depth.py
```

Two panes appear in one window — the raw camera feed on the left, the colorized
depth map on the right. Press **Esc** to quit.

> Camera index: the script opens capture device `1`. If your webcam is device `0`
> (common on machines without an external camera), change `cv2.VideoCapture(1, ...)`
> to `cv2.VideoCapture(0, ...)` in `src/live_depth.py`.

## How it works

Each frame goes through the same short loop:

1. **Capture & resize** — grab a frame and downscale to 384x384 to keep inference fast.
2. **To tensor** — convert BGR to RGB, scale to `[0, 1]`, and reshape to `(1, 3, H, W)`.
3. **Inference** — a single forward pass through Depth-Anything Small under
   `torch.no_grad()`.
4. **Normalize** — min-max the depth map to `[0, 255]`.
5. **Colorize & display** — apply a JET colormap, resize back to the camera
   resolution, and stack it beside the original frame.

The resize-before-inference step is what keeps it smooth on local hardware without
a dedicated GPU: the model sees a fixed small input, and the colorized output is
scaled back up for display.

## Tech

Python · PyTorch · OpenCV · Depth-Anything (monocular depth) · Apple MPS / CPU

## License

MIT
