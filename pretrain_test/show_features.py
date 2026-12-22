from urllib.request import urlopen
from PIL import Image
import torch
import timm
import matplotlib.pyplot as plt

img_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/parrots.png"
img = Image.open(urlopen(img_url)).convert("RGB")

model = timm.create_model("starnet_s1.in1k", pretrained=True, features_only=True)
model.eval()

data_config = timm.data.resolve_model_data_config(model)
transform = timm.data.create_transform(**data_config, is_training=False)
x = transform(img).unsqueeze(0)

with torch.no_grad():
    features = model(x)  # Returns 4 stage feature maps

fig, axes = plt.subplots(1, 5, figsize=(15, 3))
axes[0].imshow(img.resize((224, 224)))
axes[0].set_title("Input (224x224)")
axes[0].axis("off")

for i, feat in enumerate(features):
    # Average across channels to turn each [C, H, W] tensor into a 2D map
    heatmap = feat[0].mean(dim=0).cpu().numpy()
    axes[i + 1].imshow(heatmap, cmap="viridis")
    axes[i + 1].set_title(f"Stage {i + 1}\n{list(feat.shape[1:])}")
    axes[i + 1].axis("off")

plt.tight_layout()
plt.savefig("feature_maps.png", dpi=150)
print("Saved feature_maps.png")
plt.show()
