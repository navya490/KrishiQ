from transformers import pipeline
from PIL import Image
classifier=pipeline("image-classification",model="oshriagronov/tomadoc-mythos")
image=image.open("tomato_leaf.jpg").convert("RGB")
results=classifier(image)
print(results)