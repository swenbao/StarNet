from urllib.request import urlopen
from PIL import Image
import matplotlib.pyplot as plt
from transformers import pipeline

# 1. Load image (to use a local photo, replace these 2 lines with: img = Image.open("my_test.jpg").convert("RGB"))
img_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/parrots.png"
img = Image.open(urlopen(img_url)).convert("RGB")

# 2. Run pretrained StarNet-S1 (reuses your cached weights)
pipe = pipeline("image-classification", model="timm/starnet_s1.in1k")
results = pipe(img)

# 3. Reverse order so the highest-scoring class sits at the top of the bar chart
labels = [r["label"].split(",")[0] for r in results][::-1]
scores = [r["score"] * 100 for r in results][::-1]

# 4. Draw image (left) and Top-5 bar chart (right)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.imshow(img)
ax1.set_title(f"Top-1: {labels[-1]} ({scores[-1]:.1f}%)")
ax1.axis("off")

bars = ax2.barh(labels, scores, color="steelblue")
ax2.set_xlim(0, 112)
ax2.set_xlabel("Confidence (%)")
ax2.set_title("StarNet-S1 Top-5 Predictions")
ax2.bar_label(bars, fmt="%.1f%%", padding=3)

plt.tight_layout()
plt.savefig("result_visual.png", dpi=150)  # Save BEFORE plt.show()
print("Saved result_visual.png")
plt.show()