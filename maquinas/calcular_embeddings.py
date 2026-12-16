from pathlib import Path
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
device = "cuda" if torch.cuda.is_available() else "cpu"

clip_id = "openai/clip-vit-base-patch32"
clip_processor = CLIPProcessor.from_pretrained(clip_id)
clip_model = CLIPModel.from_pretrained(clip_id).to(device)
clip_model.eval()

def calcular_embedding(directorio_img):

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

  images_dir = Path(directorio_img).resolve()
  extensiones = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
  image_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in extensiones)

  dataset_embs = []
  for p in image_paths:
    ref_img = Image.open(p).convert("RGB")
    dataset_embs.append(get_image_embedding(ref_img))

  dataset_tensor = torch.stack(dataset_embs, dim=0)

  save_path = Path(__file__).resolve().parent / "embeddings" / f"{images_dir.name}.pt"
  save_path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(dataset_tensor, save_path)


calcular_embedding(Path(__file__).resolve().parent / "referencias" / "pierna")