import torch
import cv2
import numpy as np
from depth_anything.dpt import DepthAnything

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# Load DA3 Small
model = DepthAnything.from_pretrained("LiheYoung/depth-anything-small")
model = model.to(device)
model.eval()

cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for speed
    frame_small = cv2.resize(frame, (384, 384))

    # Convert BGR → RGB
    rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)

    # Convert to tensor manually
    img = torch.from_numpy(rgb).float() / 255.0
    img = img.permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        depth = model(img)

    depth = depth.squeeze().cpu().numpy()

    # Normalize
    depth = (depth - depth.min()) / (depth.max() - depth.min())
    depth = (depth * 255).astype(np.uint8)

    depth_color = cv2.applyColorMap(depth, cv2.COLORMAP_JET)
    depth_color = cv2.resize(depth_color, (frame.shape[1], frame.shape[0]))

    combined = np.hstack((frame, depth_color))
    cv2.imshow("DA3 Small | RGB + Depth", combined)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()