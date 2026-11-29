import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import datetime
import sqlite3
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image, ImageOps
from torchvision import transforms
from ultralytics import YOLO

from preprocess import (
    SEASON_NAMES,
    get_exif_date_and_season,
    letterbox,
    detect_all_horses,
    crop_bbox,
    extract_clean_horse,
)


def _parse_ru_date(date_str: str):
    if not date_str:
        return None
    try:
        return datetime.datetime.strptime(date_str.strip()[:10], "%d.%m.%Y").date()
    except ValueError:
        return None


class DINOv2ReID(nn.Module):
    def __init__(self, backbone_name: str, proj_dim: int = 512, use_patch_mean: bool = True):
        super().__init__()
        self.use_patch_mean = use_patch_mean
        self.backbone = timm.create_model(
            backbone_name, pretrained=False, num_classes=0, dynamic_img_size=True
        )
        in_dim = self.backbone.num_features * (2 if use_patch_mean else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.25 if use_patch_mean else 0.2),
            nn.Linear(in_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_patch_mean:
            feats = self.backbone.forward_features(x)
            cls_tok = feats[:, 0]
            n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
            patch_mean = feats[:, n_prefix:].mean(dim=1)
            feat = torch.cat([cls_tok, patch_mean], dim=-1)
        else:
            feat = self.backbone(x)
        return self.head(feat)


class HorseEmbeddingPipeline:
    SEASON_NAMES = SEASON_NAMES

    def __init__(self, weights_dir: str = "weights", db_path: str = "horses.db"):
        self.device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        self.weights_dir = weights_dir
        self.db_path = db_path
        self.gallery_path = os.path.join(weights_dir, "gallery_v2.pt")
        self.encoder_path = os.path.join(weights_dir, "encoder_v2.pt")

        g_data = torch.load(self.gallery_path, map_location="cpu", weights_only=False)
        enc_ckpt = torch.load(self.encoder_path, map_location="cpu", weights_only=False)

        self.model_name = enc_ckpt["backbone_name"]
        self.img_size = int(enc_ckpt.get("img_size", 336))
        self.proj_dim = int(enc_ckpt.get("proj_dim", 512))
        self.use_patch_mean = bool(enc_ckpt.get("use_patch_mean", True))
        self.mean = list(enc_ckpt["mean"])
        self.std = list(enc_ckpt["std"])
        self.records = list(g_data["records"])

        self.det_model = YOLO("yolo11n.pt")
        self.seg_model = YOLO("yolo11m-seg.pt")

        self.encoder = DINOv2ReID(
            self.model_name, proj_dim=self.proj_dim, use_patch_mean=self.use_patch_mean
        )
        self.encoder.load_state_dict(enc_ckpt["state_dict"])
        self.encoder.to(self.device).eval()

        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])

        self._rebuild_index()

    def _rebuild_index(self):
        """Предрасчитывает центрированную матрицу галереи и прототипы всех особей."""
        embs = np.stack([r["embs"]["full"].numpy().astype(np.float64) for r in self.records], axis=0)
        self.mean_vec = embs.mean(axis=0, keepdims=True)

        centered = embs - self.mean_vec
        self.gallery_mat = centered / (np.linalg.norm(centered, axis=1, keepdims=True) + 1e-8)

        self.by_horse = {}
        for idx, rec in enumerate(self.records):
            self.by_horse.setdefault(rec["name"], []).append(idx)

        self.horse_names = sorted(self.by_horse.keys())
        protos = np.stack([self.gallery_mat[self.by_horse[n]].mean(axis=0) for n in self.horse_names], axis=0)
        self.protos = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8)

    def get_passport(self, horse_name: str) -> dict:
        if not os.path.exists(self.db_path):
            return {}
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM passports WHERE lower(name) = lower(?)", (horse_name,)).fetchone()
        conn.close()
        return dict(row) if row else {}

    def get_all_known_horses(self) -> list[str]:
        names = set(self.horse_names)
        if os.path.exists(self.db_path):
            conn = sqlite3.connect(self.db_path)
            names.update(r[0] for r in conn.execute("SELECT name FROM passports").fetchall() if r[0])
            conn.close()
        return sorted(names)

    def get_import_groups(self) -> list[str]:
        if not os.path.exists(self.db_path):
            return []
        conn = sqlite3.connect(self.db_path)
        groups = [
            r[0] for r in conn.execute("SELECT DISTINCT import_group FROM passports WHERE import_group != ''").fetchall()
        ]
        conn.close()
        return sorted(groups)

    def detect_horses(self, raw_pil: Image.Image) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
        rgb_pil = ImageOps.exif_transpose(raw_pil).convert("RGB")
        boxes = detect_all_horses(rgb_pil, self.det_model)
        return rgb_pil, boxes

    @torch.no_grad()
    def _embed_images(self, pil_images: list[Image.Image]) -> np.ndarray:
        batch = torch.stack([self.to_tensor(letterbox(im, self.img_size)) for im in pil_images]).to(self.device)
        vecs = F.normalize(self.encoder(batch), dim=-1).cpu().numpy().astype(np.float64)
        return vecs

    def extract_query(
        self,
        raw_pil: Image.Image,
        box_idx: int = 0,
        precomputed: tuple[Image.Image, list[tuple[int, int, int, int]]] | None = None,
    ) -> dict:
        shoot_date, season_idx = get_exif_date_and_season(raw_pil)
        season_label = (
            f"{self.SEASON_NAMES[season_idx]} (EXIF: {shoot_date.strftime('%d.%m.%Y')})"
            if shoot_date is not None
            else "Не определён (нет EXIF)"
        )

        if precomputed is not None:
            rgb_pil, boxes = precomputed
        else:
            rgb_pil, boxes = self.detect_horses(raw_pil)

        n_boxes = len(boxes)
        if n_boxes == 0:
            bbox_crop = rgb_pil
            gray_crop = extract_clean_horse(rgb_pil, self.seg_model)
            vecs = self._embed_images([bbox_crop, gray_crop])
            emb = vecs[0] + vecs[1]
            mode_label = "Одиночное фото (dual-view: bbox + маска)"
        elif n_boxes == 1:
            bbox_crop = crop_bbox(rgb_pil, boxes[0])
            gray_crop = extract_clean_horse(rgb_pil, self.seg_model)
            vecs = self._embed_images([bbox_crop, gray_crop])
            emb = vecs[0] + vecs[1]
            mode_label = "Одиночное фото (dual-view: bbox + маска)"
        else:
            safe_idx = min(max(0, box_idx), n_boxes - 1)
            bbox_crop = crop_bbox(rgb_pil, boxes[safe_idx])
            gray_crop = None
            emb = self._embed_images([bbox_crop])[0]
            mode_label = f"Табунное фото (выбрана лошадь #{safe_idx + 1} из {n_boxes})"

        emb = emb / (np.linalg.norm(emb) + 1e-8)

        return {
            "shoot_date": shoot_date,
            "season_idx": season_idx,
            "season_label": season_label,
            "n_boxes": n_boxes,
            "selected_box_idx": min(box_idx, max(0, n_boxes - 1)),
            "mode_label": mode_label,
            "crop": bbox_crop,
            "gray_crop": gray_crop,
            "emb": emb,
        }

    def search_and_rerank(
        self,
        query: dict,
        top_k: int = 3,
        unknown_threshold: float = 0.38,
        season_override: str = "Авто",
        location_filter: str = "Оренбург",
        gender_filter: str = "Любой",
        brand_filter: str = "Неизвестно",
        age_filter: str = "Любой",
        import_group_filter: str = "Любая",
    ) -> dict:
        q_raw = query["emb"].reshape(1, -1)
        q_c = q_raw - self.mean_vec
        q_c = (q_c / (np.linalg.norm(q_c, axis=1, keepdims=True) + 1e-8))[0]

        q_t = torch.from_numpy(q_c)
        sims_all = (torch.from_numpy(self.gallery_mat) @ q_t).numpy()
        sims_proto = (torch.from_numpy(self.protos) @ q_t).numpy()

        shoot_date = query["shoot_date"]
        ref_date = shoot_date or datetime.date.today()

        ranked = []
        for j, name in enumerate(self.horse_names):
            idxs = self.by_horse[name]
            k_top = min(3, len(idxs))
            top3_sim = float(np.sort(sims_all[idxs])[-k_top:].mean())
            proto_sim = float(sims_proto[j])
            base_sim = 0.5 * top3_sim + 0.5 * proto_sim

            p = self.get_passport(name)
            adjusted_sim = base_sim

            if p:
                b_date = _parse_ru_date(p.get("birth_date"))
                d_date = _parse_ru_date(p.get("death_date"))

                if shoot_date:
                    if b_date and shoot_date < b_date:
                        continue
                    if d_date and shoot_date > d_date:
                        continue

                if location_filter != "Любая" and p.get("location"):
                    if p["location"] != location_filter and ref_date >= datetime.date(2025, 10, 28):
                        continue

                if gender_filter != "Любой" and p.get("gender") != gender_filter:
                    continue
                if import_group_filter != "Любая" and p.get("import_group") != import_group_filter:
                    continue

                if brand_filter == "Есть тавро (Венгрия)":
                    if not p.get("has_brand"):
                        continue
                    adjusted_sim += 0.04
                elif brand_filter == "Точно нет тавро" and p.get("has_brand"):
                    adjusted_sim -= 0.08

                if age_filter != "Любой" and b_date:
                    age_y = (ref_date - b_date).days / 365.25
                    if age_filter == "Жеребёнок (<2)" and age_y >= 2.0:
                        continue
                    elif age_filter == "Молодая (2–4)" and not (2.0 <= age_y < 4.5):
                        continue
                    elif age_filter == "Взрослая (4+)" and age_y < 3.5:
                        continue

            ranked.append({
                "name": name,
                "raw_sim": adjusted_sim,
                "top3_sim": top3_sim,
                "proto_sim": proto_sim,
                "confidence": round(max(0.0, min(1.0, adjusted_sim)) * 100, 1),
                "passport": p,
            })

        ranked.sort(key=lambda x: x["raw_sim"], reverse=True)
        top_candidates = ranked[:top_k]
        is_new = (not top_candidates) or (top_candidates[0]["raw_sim"] < unknown_threshold)

        return {
            "is_possibly_new": is_new,
            "total_after_filters": len(ranked),
            "candidates": top_candidates,
        }

    def add_to_gallery(self, query: dict, horse_name: str, season_override: str = "Авто"):
        save_dir = os.path.join("confirmed_data", horse_name)
        os.makedirs(save_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        query["crop"].save(os.path.join(save_dir, f"{ts}.jpg"), quality=95)

        final_season = (
            self.SEASON_NAMES.index(season_override)
            if season_override in self.SEASON_NAMES
            else int(query["season_idx"])
        )
        self.records.append({
            "name": horse_name,
            "season": final_season,
            "view": "other",
            "embs": {"full": torch.tensor(query["emb"], dtype=torch.float32)},
        })
        self._rebuild_index()

        torch.save({
            "model_name": self.model_name,
            "img_size": self.img_size,
            "proj_dim": self.proj_dim,
            "use_patch_mean": self.use_patch_mean,
            "mean": self.mean,
            "std": self.std,
            "mean_vec": torch.tensor(self.mean_vec, dtype=torch.float32),
            "records": self.records,
        }, self.gallery_path)