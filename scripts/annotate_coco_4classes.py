"""
Pre-anotación asistida por IA (Grounding DINO + SAM 2.1) + integración de máscaras clínicas
reales (FUSeg) y polígonos auditados del Laboratorio 2 para las 4 clases de heridas del
Proyecto Final `skin-wound-tracker`:

  1. diabetic_foot_ulcer  (500 imgs: 180 GT FUSeg + auditadas Lab v2 + Grounding DINO + SAM 2.1)
  2. pressure_ulcer       (308 imgs: Grounding DINO + SAM 2.1)
  3. venous_ulcer         (384 imgs: Grounding DINO + SAM 2.1)
  4. surgical_wound       (500 imgs: auditadas Lab v2 + Grounding DINO + SAM 2.1)
  +  normal_skin          (500 imgs registradas como piel sana / negativos sin anotaciones)

Diseño optimizado para GPU de 4 GB VRAM (RTX 3050):
  - Pasada 0 (CPU): extracción de polígonos desde máscaras GT reales (FUSeg) y JSON auditado Lab v2.
  - Pasada 1 (GPU, ~0.8 GB VRAM): Grounding DINO (`IDEA-Research/grounding-dino-base`, FP16) con
    prompts clínicos por clase y checkpoint incremental cada 100 imágenes.
  - Pasada 2 (GPU, ~0.6 GB VRAM): SAM 2.1 (`sam2.1_b.pt`) tras liberar Grounding DINO de VRAM,
    extracción de polígonos COCO suaves, filtro geométrico (marca de agua Medetec, contención de
    extremidad IoA >= 0.72, micro-ruido y máscaras invertidas) y validación estricta `masks_to_boxes`.

Salidas en `annotations_coco/`:
  - `train_anotaciones.json`, `val_anotaciones.json`, `test_anotaciones.json`
  - `annotation_summary.json`, `revisar_prioridad.txt`
  - `auditoria_visual/*.jpg` (hojas de contacto por clase, por split y casos prioritarios)

Uso:
    python scripts/annotate_coco_4classes.py
"""

from __future__ import annotations

import csv
import gc
import inspect
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import masks_to_boxes, nms

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
UNIFIED_DIR = PROJECT_ROOT / "dataset_unified"
SEG_DIR = PROJECT_ROOT / "dataset_segmentation"
META_DIR = PROJECT_ROOT / "metadata"
LAB_DIR = PROJECT_ROOT / "lab_deteccion"
OUT_DIR = PROJECT_ROOT / "annotations_coco"
AUDIT_DIR = OUT_DIR / "auditoria_visual"

MANIFEST_BALANCED = META_DIR / "manifest_balanced.csv"
MANIFEST_SEG = META_DIR / "manifest_segmentation.csv"

CATEGORIES = [
    {"id": 1, "name": "diabetic_foot_ulcer"},
    {"id": 2, "name": "pressure_ulcer"},
    {"id": 3, "name": "venous_ulcer"},
    {"id": 4, "name": "surgical_wound"},
]
NAME_TO_CAT_ID = {c["name"]: c["id"] for c in CATEGORIES}
CAT_ID_TO_NAME = {c["id"]: c["name"] for c in CATEGORIES}

# Prompts clínicos específicos por clase (primario + respaldo)
PROMPTS: Dict[str, Tuple[str, str]] = {
    "diabetic_foot_ulcer": (
        "ulcer . open wound . foot wound . sore . red wound . dark scab . necrotic wound .",
        "wound . lesion . injury . red skin wound . dark sore . skin ulcer .",
    ),
    "pressure_ulcer": (
        "pressure ulcer . bedsore . open wound . skin ulcer . sore . red wound . dark scab .",
        "wound . ulcer . lesion . sore . necrotic skin . dark wound . skin injury .",
    ),
    "venous_ulcer": (
        "venous ulcer . leg ulcer . open wound . skin ulcer . sore . red wound . scab .",
        "wound . ulcer . lesion . leg sore . red skin wound . skin injury .",
    ),
    "surgical_wound": (
        "surgical incision . stitches . sutures . surgical wound . surgical scar . open wound .",
        "wound . scar . cut . incision . stitches on skin . red wound .",
    ),
}

COLORES_RGB = {
    1: (230, 25, 75),    # rojo - diabetic_foot_ulcer
    2: (245, 130, 48),   # naranja - pressure_ulcer
    3: (67, 99, 216),    # azul - venous_ulcer
    4: (60, 180, 75),    # verde - surgical_wound
}
SHORT_TAG = {1: "DFU", 2: "PU", 3: "VU", 4: "SW"}


def _box_xyxy(bbox: List[float]) -> Tuple[float, float, float, float]:
    x, y, w, h = bbox
    return x, y, x + w, y + h


def _box_inter(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def is_medetec_watermark(x: float, y: float, w: float, h: float, W: int, H: int) -> bool:
    return (y / H >= 0.87) and (h / H <= 0.09) and (w / max(h, 1.0) >= 2.8)


def mascara_a_poligonos_coco(mask_bin: np.ndarray, min_area: float = 25.0) -> Tuple[List[List[float]], np.ndarray]:
    k = np.ones((3, 3), np.uint8)
    clean = cv2.morphologyEx(mask_bin.astype(np.uint8), cv2.MORPH_CLOSE, k)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, k)
    if clean.sum() < min_area:
        clean = mask_bin.astype(np.uint8)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: List[List[float]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, max(1.0, 0.0035 * peri), True)
        if len(approx) < 3:
            approx = cnt
        if len(approx) >= 3:
            flat = approx.reshape(-1).astype(float).tolist()
            if len(flat) >= 6:
                polys.append([round(v, 1) for v in flat])
    return polys, clean


def mask_components_to_anns(
    mask_bin: np.ndarray,
    cat_id: int,
    W: int,
    H: int,
    score: float = 1.0,
    min_comp_area: int = 35,
) -> List[dict]:
    """Convierte una máscara binaria (p. ej. GT FUSeg) en instancias COCO por componente conectada."""
    k = np.ones((3, 3), np.uint8)
    clean = cv2.morphologyEx(mask_bin.astype(np.uint8), cv2.MORPH_CLOSE, k)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, k)
    if clean.sum() < min_comp_area:
        clean = mask_bin.astype(np.uint8)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    anns: List[dict] = []
    for cc in range(1, n_cc):
        area_cc = int(stats[cc, cv2.CC_STAT_AREA])
        if area_cc < min_comp_area:
            continue
        comp = (labels == cc).astype(np.uint8)
        polys, comp_clean = mascara_a_poligonos_coco(comp, min_area=20.0)
        if not polys:
            continue
        ys, xs = np.where(comp_clean > 0)
        if len(xs) == 0:
            continue
        x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        anns.append({
            "category_id": cat_id,
            "segmentation": polys,
            "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
            "area": float(int(comp_clean.sum())),
            "iscrowd": 0,
            "score": round(float(score), 4),
        })

    if not anns and mask_bin.sum() > 0:
        ys, xs = np.where(mask_bin > 0)
        x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        polys, _ = mascara_a_poligonos_coco(mask_bin, min_area=4.0)
        if not polys:
            polys = [[round(x1, 1), round(y1, 1), round(x2, 1), round(y1, 1),
                      round(x2, 1), round(y2, 1), round(x1, 1), round(y2, 1)]]
        anns.append({
            "category_id": cat_id,
            "segmentation": polys,
            "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
            "area": float(int(mask_bin.sum())),
            "iscrowd": 0,
            "score": round(float(score), 4),
        })
    return anns


def filtrar_anotaciones_imagen(anns: List[dict], W: int, H: int) -> List[dict]:
    """Elimina marca de agua Medetec, cajas de extremidad envolventes (IoA>=0.72) y micro-ruido."""
    if not anns:
        return []
    img_area = float(W * H)

    # 1) Marca de agua inferior Medetec
    step1 = [a for a in anns if not is_medetec_watermark(*a["bbox"], W, H)]
    if not step1:
        step1 = anns[:1]

    # 2) Filtro de contención (IoA >= 0.72): evita caja de pie/pierna entera envolviendo la lesión
    drop_idx = set()
    n = len(step1)
    for i in range(n):
        for j in range(n):
            if i == j or i in drop_idx or j in drop_idx:
                continue
            bi, bj = _box_xyxy(step1[i]["bbox"]), _box_xyxy(step1[j]["bbox"])
            ai = max(1.0, (bi[2] - bi[0]) * (bi[3] - bi[1]))
            aj = max(1.0, (bj[2] - bj[0]) * (bj[3] - bj[1]))
            if ai <= aj * 1.35:
                continue
            if (_box_inter(bi, bj) / aj) >= 0.72:
                if (ai / img_area >= 0.25) or (step1[j]["area"] / img_area >= 0.0045) or (aj / ai >= 0.14):
                    drop_idx.add(i)
                else:
                    drop_idx.add(j)
    step2 = [a for k, a in enumerate(step1) if k not in drop_idx]

    # 3) Micro-manchas aisladas (<0.35% imagen y <15% de la lesión principal)
    if len(step2) >= 2:
        max_area = max(a["area"] for a in step2)
        step3 = [
            a for a in step2
            if not ((a["area"] / img_area < 0.0035) and (a["area"] < 0.15 * max_area))
        ]
        if step3:
            step2 = step3
    return step2


def fuseg_uid_from_row(row: Dict[str, str]) -> str:
    p = Path(row["orig_entry"])
    sp = p.parent.parent.name
    sp_key = "val" if sp == "validation" else sp
    return f"fuseg_{sp_key}_{p.stem}"


def load_lab_v2_annotations() -> Dict[str, Tuple[int, int, List[dict]]]:
    """Carga las anotaciones auditadas v2 del laboratorio (remap de category_id a 4 clases)."""
    out: Dict[str, Tuple[int, int, List[dict]]] = {}
    for sub in ["dataset", "validacion"]:
        jp = LAB_DIR / sub / "anotaciones.json"
        if not jp.exists():
            continue
        coco = json.loads(jp.read_text(encoding="utf-8"))
        id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
        by_img: Dict[int, List[dict]] = {}
        for a in coco["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            uid = Path(im["file_name"]).stem
            remapped = []
            for a in by_img.get(im["id"], []):
                cname = id_to_name[a["category_id"]]
                if cname not in NAME_TO_CAT_ID:
                    continue
                remapped.append({
                    "category_id": NAME_TO_CAT_ID[cname],
                    "segmentation": a["segmentation"],
                    "bbox": [round(float(v), 1) for v in a["bbox"]],
                    "area": float(a["area"]),
                    "iscrowd": 0,
                    "score": 1.0,
                })
            if remapped:
                out[uid] = (int(im["width"]), int(im["height"]), remapped)
    return out


def resolve_image_path(row: Dict[str, str]) -> Path:
    # `rel_path` en manifest_balanced suele ser `dataset_unified/train/<class>/<uid>.jpg`
    p = PROJECT_ROOT / row["rel_path"]
    if p.exists():
        return p
    # Fallback por split/class
    cand = UNIFIED_DIR / row["split"] / row["class"] / Path(row["rel_path"]).name
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Imagen no encontrada: {p} ni {cand}")


def run_pass1_grounding_dino(
    targets: List[Tuple[dict, Path, int, int]],
    cache_path: Path,
    device: torch.device,
) -> Dict[str, dict]:
    """Pasada 1 (solo Grounding DINO en FP16): detecta cajas candidatas para cada imagen Tier 3."""
    cached: Dict[str, dict] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"[Pass 1] Cache existente cargada: {len(cached)} imágenes ya procesadas.")

    pending = [t for t in targets if t[0]["uid"] not in cached]
    if not pending:
        print("[Pass 1] Todas las imágenes Tier 3 ya estaban en caché.")
        return cached

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    model_id = "IDEA-Research/grounding-dino-base"
    print(f"[Pass 1] Cargando {model_id} en {device} ({len(pending)} imágenes pendientes)...")
    processor = AutoProcessor.from_pretrained(model_id)
    gdino = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()

    sig = inspect.signature(processor.post_process_grounded_object_detection)
    use_threshold = "threshold" in sig.parameters
    has_text_th = "text_threshold" in sig.parameters

    def postprocess(outputs, input_ids, target_sizes, box_th, text_th):
        kw = {"target_sizes": target_sizes}
        if use_threshold:
            kw["threshold"] = box_th
        else:
            kw["box_threshold"] = box_th
        if has_text_th:
            kw["text_threshold"] = text_th
        return processor.post_process_grounded_object_detection(outputs, input_ids, **kw)[0]

    def detect_one(pil_img: Image.Image, clase: str, W: int, H: int):
        img_area = float(W * H)
        prim_prompt, fall_prompt = PROMPTS[clase]

        def run_once(prompt: str, box_th: float, text_th: float):
            inputs = processor(images=pil_img, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                if device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        outputs = gdino(**inputs)
                else:
                    outputs = gdino(**inputs)
            res = postprocess(outputs, inputs.input_ids, [(H, W)], box_th, text_th)
            boxes = res["boxes"].float().cpu()
            scores = res["scores"].float().cpu()
            if len(boxes) == 0:
                return [], []
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0, W - 1)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0, H - 1)
            ws = boxes[:, 2] - boxes[:, 0]
            hs = boxes[:, 3] - boxes[:, 1]
            areas = (ws * hs) / img_area
            # Filtrar degeneradas, marco completo y tiras de marca de agua Medetec
            wm_mask = torch.tensor(
                [not is_medetec_watermark(float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1]), W, H) for b in boxes],
                dtype=torch.bool,
            )
            keep = (ws >= 12) & (hs >= 12) & (areas >= 0.002) & (areas <= 0.85) & wm_mask
            boxes, scores = boxes[keep], scores[keep]
            if len(boxes) == 0:
                return [], []
            keep_idx = nms(boxes, scores, iou_threshold=0.45)
            boxes, scores = boxes[keep_idx], scores[keep_idx]
            best_s = float(scores[0])
            sel_b, sel_s = [boxes[0].tolist()], [best_s]
            for b, s in zip(boxes[1:4], scores[1:4]):
                if float(s) >= max(0.28, 0.65 * best_s):
                    sel_b.append(b.tolist())
                    sel_s.append(float(s))
            return sel_b, sel_s

        boxes, scores = run_once(prim_prompt, box_th=0.22, text_th=0.20)
        fallback = False
        if not boxes:
            boxes, scores = run_once(fall_prompt, box_th=0.14, text_th=0.14)
            fallback = True
        if not boxes:
            boxes = [[0.20 * W, 0.20 * H, 0.80 * W, 0.80 * H]]
            scores = [0.0]
            fallback = True
        return boxes, scores, fallback

    t0 = time.time()
    for idx, (row, img_p, W, H) in enumerate(pending, start=1):
        with Image.open(img_p) as im:
            pil_img = im.convert("RGB")
        boxes, scores, fallback = detect_one(pil_img, row["class"], W, H)
        cached[row["uid"]] = {
            "boxes": [[round(float(v), 1) for v in b] for b in boxes],
            "scores": [round(float(s), 4) for s in scores],
            "fallback": fallback,
        }
        if idx % 100 == 0 or idx == len(pending):
            cache_path.write_text(json.dumps(cached), encoding="utf-8")
            elapsed = time.time() - t0
            rate = idx / max(elapsed, 1e-3)
            eta = (len(pending) - idx) / max(rate, 1e-3)
            vram = torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
            print(f"[Pass 1] {idx:4d}/{len(pending)} ({rate:.1f} img/s | ETA {eta:.0f}s | peak VRAM {vram:.0f} MB)", flush=True)

    # Liberar completamente Grounding DINO de la VRAM antes de cargar SAM 2.1
    del gdino, processor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return cached


def run_pass2_sam2(
    targets: List[Tuple[dict, Path, int, int]],
    pass1_boxes: Dict[str, dict],
    cache_path: Path,
    device: torch.device,
) -> Dict[str, dict]:
    """Pasada 2 (solo SAM 2.1 Hiera Base-Plus en FP16): segmenta cada caja y extrae polígonos COCO."""
    cached: Dict[str, dict] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"[Pass 2] Cache existente cargada: {len(cached)} imágenes ya segmentadas.")

    pending = [t for t in targets if t[0]["uid"] not in cached]
    if not pending:
        print("[Pass 2] Todas las imágenes Tier 3 ya estaban segmentadas en caché.")
        return cached

    from transformers import Sam2Model, Sam2Processor

    sam_id = "facebook/sam2.1-hiera-base-plus"
    print(f"[Pass 2] Cargando {sam_id} en {device} ({len(pending)} imágenes pendientes)...", flush=True)
    sam_proc = Sam2Processor.from_pretrained(sam_id)
    sam_model = Sam2Model.from_pretrained(sam_id).to(device).eval()

    t0 = time.time()
    for idx, (row, img_p, W, H) in enumerate(pending, start=1):
        uid = row["uid"]
        cat_id = NAME_TO_CAT_ID[row["class"]]
        p1 = pass1_boxes[uid]
        boxes = p1["boxes"]
        scores = p1["scores"]
        img_area = float(W * H)
        flagged_reason: Optional[str] = "fallback_box" if p1["fallback"] else None

        with Image.open(img_p) as im:
            pil_img = im.convert("RGB")

        inputs = sam_proc(images=pil_img, input_boxes=[boxes], return_tensors="pt").to(device)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = sam_model(**inputs, multimask_output=False)
            else:
                outputs = sam_model(**inputs, multimask_output=False)

        masks_post = sam_proc.post_process_masks(outputs.pred_masks.float().cpu(), inputs["original_sizes"])[0]
        # masks_post tiene forma (N_boxes, 1, H, W)
        img_anns: List[dict] = []
        if masks_post is not None and masks_post.shape[0] > 0:
            masks_np = masks_post[:, 0].numpy()
            for m_idx, m_raw in enumerate(masks_np):
                if m_raw.shape != (H, W):
                    m_raw = cv2.resize(m_raw.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                m_bin = (m_raw > 0.5).astype(np.uint8) if m_raw.dtype != np.bool_ else m_raw.astype(np.uint8)
                # Guardia contra máscara invertida (>78% de toda la foto): restringir al bbox de GDINO
                if (m_bin.sum() / img_area) > 0.78:
                    bx1, by1, bx2, by2 = [int(round(v)) for v in boxes[min(m_idx, len(boxes) - 1)]]
                    roi = np.zeros_like(m_bin)
                    roi[max(0, by1):min(H, by2), max(0, bx1):min(W, bx2)] = 1
                    m_bin = (m_bin & roi).astype(np.uint8)
                    flagged_reason = flagged_reason or "clipped_huge_mask"

                polys, clean = mascara_a_poligonos_coco(m_bin, min_area=25.0)
                if not polys:
                    bx1, by1, bx2, by2 = [round(float(v), 1) for v in boxes[min(m_idx, len(boxes) - 1)]]
                    polys = [[bx1, by1, bx2, by1, bx2, by2, bx1, by2]]
                    clean = np.zeros((H, W), np.uint8)
                    cv2.rectangle(clean, (int(bx1), int(by1)), (int(bx2), int(by2)), 1, -1)
                    flagged_reason = flagged_reason or "rect_fallback"

                ys, xs = np.where(clean > 0)
                if len(xs) == 0:
                    continue
                x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
                bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                sc = scores[min(m_idx, len(scores) - 1)] if scores else 0.0
                img_anns.append({
                    "category_id": cat_id,
                    "segmentation": polys,
                    "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
                    "area": float(int(clean.sum())),
                    "iscrowd": 0,
                    "score": round(float(sc), 4),
                })

        # Último resguardo si SAM no produjo nada
        if not img_anns:
            bx1, by1, bx2, by2 = [round(float(v), 1) for v in boxes[0]]
            bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
            img_anns.append({
                "category_id": cat_id,
                "segmentation": [[bx1, by1, bx2, by1, bx2, by2, bx1, by2]],
                "bbox": [bx1, by1, round(bw, 1), round(bh, 1)],
                "area": float(round(bw * bh, 1)),
                "iscrowd": 0,
                "score": round(float(scores[0]) if scores else 0.0, 4),
            })
            flagged_reason = "sam_empty_fallback"

        filtered = filtrar_anotaciones_imagen(img_anns, W, H)
        best_sc = max((a["score"] for a in filtered), default=0.0)
        tot_area_pct = sum(a["area"] for a in filtered) / img_area
        if flagged_reason is None:
            if best_sc < 0.25:
                flagged_reason = f"low_score_{best_sc:.2f}"
            elif tot_area_pct < 0.0025:
                flagged_reason = f"tiny_mask_{tot_area_pct:.4f}"
            elif tot_area_pct > 0.72:
                flagged_reason = f"large_mask_{tot_area_pct:.2f}"

        cached[uid] = {
            "annotations": filtered,
            "best_score": round(float(best_sc), 4),
            "area_pct": round(float(tot_area_pct * 100.0), 2),
            "flag": flagged_reason,
        }

        if idx % 150 == 0 or idx == len(pending):
            cache_path.write_text(json.dumps(cached), encoding="utf-8")
            elapsed = time.time() - t0
            rate = idx / max(elapsed, 1e-3)
            eta = (len(pending) - idx) / max(rate, 1e-3)
            vram = torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
            print(f"[Pass 2] {idx:4d}/{len(pending)} ({rate:.1f} img/s | ETA {eta:.0f}s | peak VRAM {vram:.0f} MB)", flush=True)

    del sam_model, sam_proc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cached


def render_contact_sheet(
    items: List[Tuple[Path, dict, List[dict], str]],
    out_path: Path,
    title: str,
    cols: int = 5,
) -> None:
    if not items:
        return
    filas = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(filas, cols, figsize=(4.0 * cols, 3.8 * filas))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")

    for i, (img_p, im_info, anns, badge) in enumerate(items):
        ax = axes[i // cols, i % cols]
        im = np.array(Image.open(img_p).convert("RGB"))
        overlay = im.copy()
        for a in anns:
            col = COLORES_RGB[a["category_id"]]
            for poly in a["segmentation"]:
                pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(overlay, [pts], col)
                cv2.polylines(im, [pts], True, col, 2)
            x, y, w, h = [int(round(v)) for v in a["bbox"]]
            cv2.rectangle(im, (x, y), (x + w, y + h), col, 2)
        vis = cv2.addWeighted(overlay, 0.35, im, 0.65, 0)
        ax.imshow(vis)
        tag = SHORT_TAG[anns[0]["category_id"]] if anns else "NORM"
        ax.set_title(f"{im_info['uid'][:26]}\n[{tag} | n={len(anns)} | {badge}]", fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.005)
    plt.tight_layout()
    fig.savefig(out_path, dpi=125, bbox_inches="tight")
    plt.close(fig)


def validate_coco_split(split_name: str, coco: dict) -> dict:
    """Valida compatibilidad 100% con PyTorch (masks_to_boxes, dimensiones, cero cajas degeneradas)."""
    split_dir = UNIFIED_DIR / split_name
    anns_by_img: Dict[int, List[dict]] = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    dim_err, box_deg, wound_empty, normal_fp = 0, 0, 0, 0
    objs_per_cls = Counter()
    imgs_per_cls = Counter()
    tiers = Counter()

    for im in coco["images"]:
        tiers[im["annotation_tier"]] += 1
        p = split_dir / im["file_name"]
        assert p.exists(), f"Falta imagen: {p}"
        with Image.open(p) as pil:
            w, h = pil.size
        if (w, h) != (im["width"], im["height"]):
            dim_err += 1
        anns = anns_by_img.get(im["id"], [])
        if im["class_name"] == "normal_skin":
            imgs_per_cls["normal_skin"] += 1
            if anns:
                normal_fp += 1
            continue
        imgs_per_cls[im["class_name"]] += 1
        if not anns:
            wound_empty += 1
            continue
        masks = []
        for a in anns:
            objs_per_cls[CAT_ID_TO_NAME[a["category_id"]]] += 1
            lienzo = Image.new("L", (w, h), 0)
            dib = ImageDraw.Draw(lienzo)
            for poly in a["segmentation"]:
                if len(poly) >= 6:
                    dib.polygon(poly, fill=1)
            masks.append(torch.from_numpy(np.array(lienzo)))
        boxes = masks_to_boxes(torch.stack(masks).to(torch.uint8))
        if not ((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])).all():
            box_deg += 1

    assert dim_err == 0 and box_deg == 0 and wound_empty == 0 and normal_fp == 0, (
        f"[{split_name}] ERROR validación: dim_err={dim_err}, box_deg={box_deg}, "
        f"wound_empty={wound_empty}, normal_fp={normal_fp}"
    )
    return {
        "images_total": len(coco["images"]),
        "wound_images": sum(v for k, v in imgs_per_cls.items() if k != "normal_skin"),
        "normal_skin_images": imgs_per_cls["normal_skin"],
        "annotations_total": len(coco["annotations"]),
        "images_per_class": dict(imgs_per_cls),
        "objects_per_class": dict(objs_per_cls),
        "tiers": dict(tiers),
    }


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Pre-anotación COCO 4 clases (skin-wound-tracker) | Device: {device} ===")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB)")

    with open(MANIFEST_BALANCED, "r", encoding="utf-8") as f:
        bal_rows = list(csv.DictReader(f))
    with open(MANIFEST_SEG, "r", encoding="utf-8") as f:
        seg_map = {r["uid"]: r for r in csv.DictReader(f)}
    lab_v2_map = load_lab_v2_annotations()

    # Pass 0: clasificar todas las imágenes en Tier 1 (FUSeg GT), Tier 2 (Lab v2), Tier 3 (GDINO+SAM2) o normal_skin
    tier1_anns: Dict[str, List[dict]] = {}
    tier2_anns: Dict[str, List[dict]] = {}
    tier3_targets: List[Tuple[dict, Path, int, int]] = []
    img_meta: Dict[str, Tuple[Path, int, int, str]] = {}

    for row in bal_rows:
        uid = row["uid"]
        cls = row["class"]
        img_p = resolve_image_path(row)
        with Image.open(img_p) as im:
            W, H = im.size

        if cls == "normal_skin":
            img_meta[uid] = (img_p, W, H, "normal_skin_negative")
            continue

        # Tier 1: máscara clínica real FUSeg
        if row["source"] == "FUSeg_UWM":
            suid = fuseg_uid_from_row(row)
            if suid in seg_map:
                msk_p = PROJECT_ROOT / seg_map[suid]["mask_rel_path"]
                if msk_p.exists():
                    with Image.open(msk_p) as mk:
                        mk_arr = (np.array(mk.convert("L")) > 127).astype(np.uint8)
                    if mk_arr.shape == (H, W) and mk_arr.sum() > 0:
                        anns = mask_components_to_anns(mk_arr, NAME_TO_CAT_ID[cls], W, H, score=1.0)
                        if anns:
                            tier1_anns[uid] = anns
                            img_meta[uid] = (img_p, W, H, "ground_truth_fuseg")
                            continue

        # Tier 2: polígonos auditados v2 del laboratorio con dimensiones idénticas
        if uid in lab_v2_map:
            lw, lh, lanns = lab_v2_map[uid]
            if (lw, lh) == (W, H) and lanns:
                tier2_anns[uid] = lanns
                img_meta[uid] = (img_p, W, H, "audited_lab_v2")
                continue

        # Tier 3: Grounding DINO + SAM 2.1
        tier3_targets.append((row, img_p, W, H))
        img_meta[uid] = (img_p, W, H, "gdino_sam2")

    print(
        f"[Pass 0] Total={len(bal_rows)} | Tier1(FUSeg GT)={len(tier1_anns)} | "
        f"Tier2(Lab v2)={len(tier2_anns)} | Tier3(GDINO+SAM2)={len(tier3_targets)} | "
        f"normal_skin={sum(1 for r in bal_rows if r['class'] == 'normal_skin')}"
    )

    # Pass 1: Grounding DINO
    pass1_cache = OUT_DIR / "_cache_pass1_boxes.json"
    pass1_boxes = run_pass1_grounding_dino(tier3_targets, pass1_cache, device)

    # Pass 2: SAM 2.1
    pass2_cache = OUT_DIR / "_cache_pass2_sam2.json"
    pass2_results = run_pass2_sam2(tier3_targets, pass1_boxes, pass2_cache, device)

    # Ensamblar COCO JSON por split (train, val, test)
    splits_coco: Dict[str, dict] = {
        sp: {"images": [], "categories": CATEGORIES, "annotations": []}
        for sp in ["train", "val", "test"]
    }
    img_id_counter = {sp: 1 for sp in ["train", "val", "test"]}
    ann_id_counter = {sp: 1 for sp in ["train", "val", "test"]}
    priority_items: List[Tuple[str, str, str, float, Path, dict, List[dict]]] = []
    by_class_pool: Dict[str, List[Tuple[Path, dict, List[dict], str]]] = {c["name"]: [] for c in CATEGORIES}
    by_split_pool: Dict[str, List[Tuple[Path, dict, List[dict], str]]] = {"val": [], "test": []}

    for row in bal_rows:
        uid = row["uid"]
        sp = row["split"]
        cls = row["class"]
        img_p, W, H, tier = img_meta[uid]
        rel_in_split = f"{cls}/{img_p.name}"
        img_id = img_id_counter[sp]
        img_id_counter[sp] += 1

        im_entry = {
            "id": img_id,
            "file_name": rel_in_split,
            "uid": uid,
            "group_id": row["group_id"],
            "source": row["source"],
            "class_name": cls,
            "split": sp,
            "width": W,
            "height": H,
            "annotation_tier": tier,
        }
        splits_coco[sp]["images"].append(im_entry)

        if tier == "normal_skin_negative":
            continue
        elif tier == "ground_truth_fuseg":
            anns = tier1_anns[uid]
            badge = "GT-FUSeg"
        elif tier == "audited_lab_v2":
            anns = tier2_anns[uid]
            badge = "Lab-v2"
        else:
            p2 = pass2_results[uid]
            anns = p2["annotations"]
            badge = f"SAM2 {p2['best_score']:.2f}"
            if p2["flag"] is not None:
                priority_items.append((sp, uid, p2["flag"], p2["best_score"], img_p, im_entry, anns))

        saved_anns = []
        for a in anns:
            a_copy = dict(a)
            a_copy["id"] = ann_id_counter[sp]
            a_copy["image_id"] = img_id
            ann_id_counter[sp] += 1
            splits_coco[sp]["annotations"].append(a_copy)
            saved_anns.append(a_copy)

        by_class_pool[cls].append((img_p, im_entry, saved_anns, badge))
        if sp in by_split_pool:
            by_split_pool[sp].append((img_p, im_entry, saved_anns, badge))

    # Guardar y validar los 3 COCO JSON
    summary: Dict[str, object] = {"categories": CATEGORIES, "splits": {}, "priority_review_count": len(priority_items)}
    for sp in ["train", "val", "test"]:
        out_json = OUT_DIR / f"{sp}_anotaciones.json"
        out_json.write_text(json.dumps(splits_coco[sp], indent=2), encoding="utf-8")
        stats = validate_coco_split(sp, splits_coco[sp])
        summary["splits"][sp] = stats
        print(
            f"[OK] {out_json.name}: imgs={stats['images_total']} (heridas={stats['wound_images']}, "
            f"normal={stats['normal_skin_images']}) | anns={stats['annotations_total']} | tiers={stats['tiers']}"
        )

    # Guardar lista prioritaria de revisión
    priority_items.sort(key=lambda x: (x[3], x[1]))
    prio_txt = OUT_DIR / "revisar_prioridad.txt"
    with open(prio_txt, "w", encoding="utf-8") as f:
        f.write(f"Total casos marcados para revisión prioritaria: {len(priority_items)}\n")
        for sp, uid, flag, sc, _, _, _ in priority_items:
            f.write(f"  [{sp:5s}] {uid:30s} | flag={flag:20s} | score={sc:.3f}\n")

    # Renderizar hojas de auditoría visual
    rng = random.Random(SEED)
    for cls_name, pool in by_class_pool.items():
        sample = rng.sample(pool, min(20, len(pool)))
        render_contact_sheet(
            sample,
            AUDIT_DIR / f"auditoria_clase_{cls_name}.jpg",
            f"Auditoría visual — {cls_name} (muestra de {len(sample)} de {len(pool)} imágenes)",
            cols=5,
        )

    for sp in ["val", "test"]:
        pool = by_split_pool[sp]
        # Muestra estratificada: 5 por cada clase de herida = 20 imágenes
        sample = []
        for c in CATEGORIES:
            sub = [x for x in pool if x[1]["class_name"] == c["name"]]
            sample.extend(rng.sample(sub, min(5, len(sub))))
        render_contact_sheet(
            sample,
            AUDIT_DIR / f"auditoria_split_{sp}.jpg",
            f"Auditoría visual estratificada — split {sp} ({len(sample)} imágenes, 5/clase)",
            cols=5,
        )

    if priority_items:
        prio_sheet_items = [
            (img_p, im_entry, anns, f"{flag[:14]}")
            for _, _, flag, _, img_p, im_entry, anns in priority_items[:25]
        ]
        render_contact_sheet(
            prio_sheet_items,
            AUDIT_DIR / "auditoria_prioridad_top25.jpg",
            f"Casos prioritarios para revisión (Top {len(prio_sheet_items)} de {len(priority_items)})",
            cols=5,
        )

    summary["elapsed_sec"] = round(time.time() - t_start, 1)
    (OUT_DIR / "annotation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[COMPLETADO] Todo validado en {summary['elapsed_sec']}s. Resumen en {OUT_DIR / 'annotation_summary.json'}")
    print(f"Hojas de auditoría en {AUDIT_DIR} | Casos prioritarios: {len(priority_items)}")


if __name__ == "__main__":
    main()
