import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from PIL import Image
from model_from_scratch import get_scratch_model
from model import DEVICE, TRANSFORM

COUNTRIES = ["Brazil", "Japan", "United States"]

model = get_scratch_model().to(DEVICE)
checkpoint = torch.load("scratch_weights.pt", map_location=DEVICE)
model.load_state_dict(checkpoint["model"])
model.eval()

#grabbing the last conv layer:
target_layer = model.features[6]
activations = None
gradients = None
def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

def generate_gradcam(image_path):

    # Load and transform image
    original_image = Image.open(image_path).convert("RGB")
    image_tensor = TRANSFORM(np.array(original_image)).unsqueeze(0).to(DEVICE)

    # Forward pass
    model.zero_grad()
    output = model(image_tensor)

    predicted_class = output.argmax(dim=1).item()

    score = output[0, predicted_class]
    score.backward()

    weights = gradients.mean(dim=(2, 3), keepdim=True)

    cam = (weights * activations).sum(dim=1)
    cam = F.relu(cam)

    cam = cam.squeeze()
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    cam = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0),
        size=(original_image.height, original_image.width),
        mode="bilinear",
        align_corners=False
    ).squeeze().detach().cpu().numpy()

    #  heatmap to colors
    heatmap = plt.cm.jet(cam)[:, :, :3]

    original = np.array(original_image) / 255.0
    overlay = 0.5 * original + 0.5 * heatmap
    overlay = np.clip(overlay, 0, 1)

    # Display results
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(original)
    plt.title("Original Image")
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap)
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")
    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title(
        f"Predicted: {COUNTRIES[predicted_class]}"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.show()
image_path = "data/test/IMG_3829.jpeg"

generate_gradcam(image_path)
