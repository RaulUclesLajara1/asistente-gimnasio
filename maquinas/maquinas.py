from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, CLIPModel, CLIPProcessor


def clasificar_maquina(image_path, output_path, umbral_deteccion: float = 0.2, k: int = 5):
    grupos = ["espalda", "pecho", "pierna"]
    embeddings_dir = Path(__file__).resolve().parent / "embeddings"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    det_id = "IDEA-Research/grounding-dino-tiny"
    det_processor = AutoProcessor.from_pretrained(det_id)
    det_model = AutoModelForZeroShotObjectDetection.from_pretrained(det_id).to(device).eval()

    image = Image.open(image_path).convert("RGB")
    text_prompt = "gym machine. weight machine. exercise equipment. gym."

    inputs = det_processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = det_model(**inputs)

    results = det_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=umbral_deteccion,
        text_threshold=0.25,
        target_sizes=[image.size[::-1]],
    )[0]

    if len(results["scores"]) == 0:
        return None, None

    mejor = results["scores"].argmax().item()
    box = [int(v) for v in results["boxes"][mejor].tolist()]
    crop = image.crop(box)

    clip_id = "openai/clip-vit-base-patch32"
    clip_processor = CLIPProcessor.from_pretrained(clip_id)
    clip_model = CLIPModel.from_pretrained(clip_id).to(device).eval()

    clip_inputs = clip_processor(images=crop, return_tensors="pt").to(device)
    with torch.no_grad():
        out = clip_model.get_image_features(**clip_inputs)

    emb = out if isinstance(out, torch.Tensor) else out.pooler_output
    emb = (emb / emb.norm(dim=-1, keepdim=True)).squeeze(0)

    matrices = []
    etiquetas = []
    for grupo in grupos:
        dataset_matrix = torch.load(embeddings_dir / f"{grupo}.pt", map_location=device)
        dataset_matrix = dataset_matrix / dataset_matrix.norm(dim=-1, keepdim=True)
        matrices.append(dataset_matrix)
        etiquetas.extend([grupo] * len(dataset_matrix))

    todos = torch.cat(matrices, dim=0)
    similitudes = torch.matmul(todos, emb)

  
    top = similitudes.topk(k)

    votos = {g: 0 for g in grupos}
    suma_sim = {g: 0.0 for g in grupos}
    for sim, idx in zip(top.values.tolist(), top.indices.tolist()):
        g = etiquetas[idx]
        votos[g] += 1
        suma_sim[g] += sim

    print(f"votos: {votos}")

    grupo = max(grupos, key=lambda g: (votos[g], suma_sim[g]))

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    grosor = max(3, image.width // 200)
    tamano = max(16, image.width // 30)
    texto = f"{grupo.replace('_', ' ').capitalize()} ({votos[grupo]}/{k})"
    draw.rectangle(box, outline="lime", width=grosor)
    posicion = (max(0, box[0]) + grosor, max(0, box[1]) + grosor)
    draw.rectangle(draw.textbbox(posicion, texto, font_size=tamano), fill="black")
    draw.text(posicion, texto, fill="lime", font_size=tamano)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    annotated.save(output_path)

    return grupo, annotated



carpeta = Path(__file__).resolve().parent
grupo, _ = clasificar_maquina(carpeta / "ejemplos/entrada/press.jpeg", carpeta / "ejemplos/salida/press.jpg")

if grupo is None:
    print("No se ha detectado ninguna máquina de gimnasio")