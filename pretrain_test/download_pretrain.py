from transformers import pipeline

pipe = pipeline("image-classification", model="timm/starnet_s1.in1k")
results = pipe("./test_image/my_test.jpg")

for r in results:
    print(f"{r['label']}: {r['score']*100:.2f}%")