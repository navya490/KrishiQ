from transformers import pipeline
from PIL import Image
print("Loading tomato disease predictor")
classifier=pipeline("image-classification",model="oshriagronov/tomadoc-mythos")
print("model loaded successfully")
image=Image.open("dataset/tomato_leaf.jpg").convert("RGB")
print("ANALYZING TOMATO LEAF")
results=classifier(image)
print("\nPREDICTION RESULTS")
results=classifier(image)
for result in results:
    print(result["label"],":",round(result["score"]*100,2),"%")