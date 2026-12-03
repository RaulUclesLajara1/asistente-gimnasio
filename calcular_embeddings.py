from PIL import Image, ImageDraw
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, CLIPModel, CLIPProcessor
device = "cuda" if torch.cuda.is_available() else "cpu"

clip_id = "openai/clip-vit-base-patch32"
clip_processor = CLIPProcessor.from_pretrained(clip_id)
clip_model = CLIPModel.from_pretrained(clip_id).to(device)
clip_model.eval()

def get_image_embedding(pil_img: Image.Image) -> torch.Tensor:
  inputs = clip_processor(images=pil_img, return_tensors="pt").to(device)
  with torch.no_grad():
    out = clip_model.get_image_features(**inputs)
    if isinstance(out, torch.Tensor):
      emb = out
    elif hasattr(out, "image_embeds") and out.image_embeds is not None:
      emb = out.image_embeds
    elif hasattr(out, "pooler_output") and out.pooler_output is not None:
      emb = out.pooler_output
    else:
      emb = out[0]

    emb = emb / emb.norm(dim=-1, keepdim=True)  # normalización L2
  
  return emb.squeeze(0)  # forma: [dim]


# 3. Precalcular embeddings de tu dataset de referencia (ejemplo: máquinas de espalda)
# Sustituye estas rutas por las imágenes de tu dataset local/Drive
dataset_back_paths = [
    "remo_dorian.jpeg",
    "remo_dorian_1.jpeg",
    "remo_dorian_2.jpeg"
]

dataset_embs = []
for p in dataset_back_paths:
  ref_img = Image.open(p).convert("RGB")
  dataset_embs.append(get_image_embedding(ref_img))


output_path= 'embeddings.pt'
dataset_tensor = torch.stack(dataset_embs, dim=0)
torch.save(dataset_tensor, output_path)


