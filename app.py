from pathlib import Path
from PIL import Image, ImageDraw
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, CLIPModel, CLIPProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Cargar detector open-vocabulary (Grounding DINO)
det_id = "IDEA-Research/grounding-dino-tiny"
det_processor = AutoProcessor.from_pretrained(det_id)
det_model = AutoModelForZeroShotObjectDetection.from_pretrained(det_id).to(device)
det_model.eval()

# 2. Cargar CLIP (solo para calcular el embedding de cada recorte detectado)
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
  return emb.squeeze(0).to(device)  # forma: [dim], en el mismo device


# 3. Cargar embeddings precalculados desde embeddings.pt -> matriz [N_refs, dim]
embeddings_path = Path(__file__).resolve().parent / "embeddings.pt"
dataset_matrix = torch.load(embeddings_path, map_location=device)



# Asegurar normalización L2 por fila para que el producto escalar sea similitud coseno
dataset_matrix = dataset_matrix / dataset_matrix.norm(dim=-1, keepdim=True)
dataset_matrix = dataset_matrix.to(device)


# 4. Detectar máquinas en la imagen de entrada del usuario y comparar con el dataset
def detectar_y_comparar(scene_img: Image.Image, umbral_similitud: float = 0.6):
  scene_img = scene_img.convert("RGB")
  text_prompt = "gym machine. weight machine. exercise equipment."

  inputs = det_processor(images=scene_img, text=text_prompt, return_tensors="pt").to(device)
  with torch.no_grad():
    outputs = det_model(**inputs)

  print("Inputs: ", len(inputs))   
  results = det_processor.post_process_grounded_object_detection(
      outputs,
      inputs.input_ids,
      threshold=0.35,
      text_threshold=0.25,
      target_sizes=[scene_img.size[::-1]],  # (alto, ancho)
  )[0]

  annotated = scene_img.copy()
  draw = ImageDraw.Draw(annotated)
  matches = []

  for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
    xmin, ymin, xmax, ymax = [int(v) for v in box.tolist()]

    # Evitar recortes vacíos o minúsculos
    if (xmax - xmin) < 20 or (ymax - ymin) < 20:
      continue

    crop = scene_img.crop((xmin, ymin, xmax, ymax))
    crop_emb = get_image_embedding(crop)  # [dim]

    # Similitud coseno frente a todas las imágenes de referencia del grupo muscular
    cos_sims = torch.matmul(dataset_matrix, crop_emb)  # [N_refs]
    max_sim = cos_sims.max().item()

    if max_sim >= umbral_similitud:
      matches.append((max_sim, (xmin, ymin, xmax, ymax)))
      draw.rectangle([xmin, ymin, xmax, ymax], outline="lime", width=4)
      draw.text((xmin, max(0, ymin - 18)), f"Espalda ({max_sim:.2f})", fill="lime")
    else:
      draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=2)
      draw.text((xmin, max(0, ymin - 18)), f"Otro ({max_sim:.2f})", fill="red")

  return annotated, matches


if __name__ == "__main__":
    sample_path ='sala.png'
    img = Image.open(sample_path)
    out_img, found = detectar_y_comparar(img)
    out_path = "resultado.jpg"
    out_img.save(out_path)
    print(f"Coincidencias encontradas: {len(found)} | Guardado en: {out_path}")