# clip_scorer.py
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch, cv2, numpy as np

class CLIPScorer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)

    def score(self, frame, prompt):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = self.processor(text=[prompt], images=image, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits_per_image
            score = logits.softmax(dim=1)[0][0].item()
        return score
