import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image, ImageOps, ImageFile
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from ultralytics import YOLO

ImageFile.LOAD_TRUNCATED_IMAGES = True

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

BACKBONE_NAME = "vit_large_patch14_reg4_dinov2.lvd142m"
IMG_SIZE = 336
PROJ_DIM = 512
EPOCHS = 14
UNFREEZE_LAST = 6
STEPS_PER_EPOCH = 55
WEIGHTS_DIR = "weights"
MATCHED_DIR = os.path.join("crops", "train_matched")
META_CSV = "dataset_v2.csv"


def letterbox(img: Image.Image, size: int = IMG_SIZE, fill=(114, 114, 114)) -> Image.Image:
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


class LetterboxResize:
    def __init__(self, size: int = IMG_SIZE):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        return letterbox(img, self.size)


class DINOv2ReID(nn.Module):
    def __init__(self, backbone_name: str = BACKBONE_NAME, proj_dim: int = PROJ_DIM, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=0, dynamic_img_size=True
        )
        in_dim = self.backbone.num_features * 2
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.25),
            nn.Linear(in_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
        )

    def freeze_early_blocks(self, unfreeze_last: int = UNFREEZE_LAST):
        for p in self.backbone.parameters():
            p.requires_grad = False
        for blk in self.backbone.blocks[-unfreeze_last:]:
            for p in blk.parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

    def extract_backbone(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        cls_tok = feats[:, 0]
        n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        patch_mean = feats[:, n_prefix:].mean(dim=1)
        return torch.cat([cls_tok, patch_mean], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_backbone(x))


class SubCenterArcFaceHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, k: int = 4, s: float = 24.0, m: float = 0.25):
        super().__init__()
        self.num_classes = num_classes
        self.k = k
        self.weight = nn.Parameter(torch.FloatTensor(num_classes * k, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s, self.m = s, m

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cos_all = F.linear(F.normalize(emb, dim=-1), F.normalize(self.weight, dim=-1))
        cos = cos_all.view(-1, self.num_classes, self.k).max(dim=2).values.clamp(-1.0 + 1e-5, 1.0 - 1e-5)
        theta = torch.acos(cos)
        target_cos = torch.cos(theta + self.m)
        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        return (cos * (1.0 - one_hot) + target_cos * one_hot) * self.s


def supcon_loss(embs: torch.Tensor, labels: torch.Tensor, temp: float = 0.08) -> torch.Tensor:
    embs = F.normalize(embs, dim=-1)
    sim = (embs @ embs.T) / temp
    n = labels.size(0)
    eye = torch.eye(n, dtype=torch.bool, device=embs.device)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos_mask.sum(dim=1)
    valid = pos_cnt > 0
    if not valid.any():
        return torch.tensor(0.0, device=embs.device)
    loss = -(log_prob * pos_mask).sum(dim=1)[valid] / pos_cnt[valid]
    return loss.mean()


@torch.no_grad()
def embed_pil_list(backbone, pil_list: list[Image.Image], tf, batch_size: int = 32) -> np.ndarray:
    backbone.eval()
    out = []
    for start in range(0, len(pil_list), batch_size):
        x = torch.stack([tf(im) for im in pil_list[start:start + batch_size]]).to(DEVICE)
        v = F.normalize(backbone(x), dim=-1).cpu().numpy()
        out.append(v)
    return np.concatenate(out, axis=0)


@torch.no_grad()
def embed_paths(model_fn, paths: list[str], tf, batch_size: int = 32, desc: str = "Эмбеддинги") -> np.ndarray:
    out = []
    for start in tqdm(range(0, len(paths), batch_size), desc=desc, leave=False):
        imgs = [tf(Image.open(p).convert("RGB")) for p in paths[start:start + batch_size]]
        x = torch.stack(imgs).to(DEVICE)
        v = F.normalize(model_fn(x), dim=-1).cpu().numpy()
        out.append(v)
    return np.concatenate(out, axis=0)


def build_dual_embeddings(model_fn, sub_df: pd.DataFrame, bbox_col: str, val_tf, desc: str) -> np.ndarray:
    e_bbox = embed_paths(model_fn, sub_df[bbox_col].tolist(), val_tf, desc=f"{desc}-bbox")
    e_gray = embed_paths(model_fn, sub_df["full_path"].tolist(), val_tf, desc=f"{desc}-gray")
    single = (sub_df["n_boxes"] <= 1).values
    X = e_bbox.copy()
    X[single] = e_bbox[single] + e_gray[single]
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    return X


def prepare_metadata_and_clean_train(df: pd.DataFrame, backbone, val_tf) -> pd.DataFrame:
    if os.path.exists(META_CSV):
        cached = pd.read_csv(META_CSV)
        if len(cached) == len(df) and list(cached["image_path"]) == list(df["image_path"]):
            print(f"Загружен кэш {META_CSV} (очистка табунных фото пропущена).")
            return cached

    os.makedirs(MATCHED_DIR, exist_ok=True)
    det = YOLO("yolo11n.pt")

    df = df.copy()
    df["bbox_path"] = [os.path.join("crops", "bbox_clean", f"{i}.jpg") for i in range(len(df))]
    df["matched_path"] = df["bbox_path"]
    df["n_boxes"] = 0
    all_boxes = {}

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Детекция числа лошадей в кадре"):
        with Image.open(row["image_path"]) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
        res = det(rgb, classes=[17], conf=0.25, device=DEVICE, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if (res.boxes is not None and len(res.boxes) > 0) else np.empty((0, 4))
        df.at[idx, "n_boxes"] = len(boxes)

        if row["split"] == "train" and len(boxes) >= 2:
            w, h = rgb.size
            img_area = float(w * h)
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            keep = [i for i in np.argsort(-areas) if areas[i] >= 0.025 * img_area][:5]
            if len(keep) >= 2:
                all_boxes[idx] = boxes[keep]

    del det

    train_single = df[(df["split"] == "train") & (df["n_boxes"] <= 1)]
    single_embs = embed_paths(backbone, train_single["bbox_path"].tolist(), val_tf, desc="Одиночные прототипы train")
    protos = {}
    for horse_name in df["horse_name"].unique():
        mask = (train_single["horse_name"] == horse_name).values
        if mask.sum() > 0:
            p = single_embs[mask].mean(axis=0)
        else:
            sub = df[(df["split"] == "train") & (df["horse_name"] == horse_name)]
            p = embed_paths(backbone, sub["bbox_path"].tolist(), val_tf, desc=f"Фолбэк {horse_name}").mean(axis=0)
        protos[horse_name] = p / (np.linalg.norm(p) + 1e-8)

    reassigned = 0
    for idx, boxes in tqdm(all_boxes.items(), desc="Очистка табунных фото в train"):
        row = df.loc[idx]
        proto = protos[row["horse_name"]]
        with Image.open(row["image_path"]) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = rgb.size
        crops = []
        for x1, y1, x2, y2 in boxes:
            dx, dy = (x2 - x1) * 0.05, (y2 - y1) * 0.05
            crops.append(rgb.crop((max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                                   min(w, int(x2 + dx)), min(h, int(y2 + dy)))))
        embs = embed_pil_list(backbone, crops, val_tf, batch_size=len(crops))
        best_i = int(np.argmax(embs @ proto))
        if best_i > 0:
            reassigned += 1
        out_p = os.path.join(MATCHED_DIR, f"{idx}.jpg")
        crops[best_i].save(out_p, quality=92)
        df.at[idx, "matched_path"] = out_p

    print(f"Табунных фото в train обработано: {len(all_boxes)} | Выбран другой (не самый крупный) бокс: {reassigned}")
    df.to_csv(META_CSV, index=False)
    return df


class PKDateBatchSampler:
    def __init__(self, sub_df: pd.DataFrame, p: int = 8, k: int = 3, steps: int = STEPS_PER_EPOCH):
        self.p, self.k, self.steps = p, k, steps
        self.by_label_date = {}
        for idx, r in sub_df.iterrows():
            self.by_label_date.setdefault(int(r["label"]), {}).setdefault(str(r["shoot_date"]), []).append(idx)
        self.labels = sorted(self.by_label_date.keys())

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng()
        for _ in range(self.steps):
            chosen_labels = rng.choice(self.labels, size=min(self.p, len(self.labels)), replace=False)
            batch = []
            for lbl in chosen_labels:
                date_map = self.by_label_date[lbl]
                dates = list(date_map.keys())
                if len(dates) >= self.k:
                    chosen_dates = rng.choice(dates, size=self.k, replace=False)
                    for d in chosen_dates:
                        batch.append(int(rng.choice(date_map[d])))
                else:
                    all_idxs = [i for idxs in date_map.values() for i in idxs]
                    batch.extend(rng.choice(all_idxs, size=self.k, replace=len(all_idxs) < self.k).tolist())
            yield batch


class HorseReIDTrainDataset(Dataset):
    def __init__(self, sub_df: pd.DataFrame, tf):
        self.df = sub_df.reset_index(drop=True)
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        if int(r["n_boxes"]) >= 2:
            path = r["matched_path"]
        else:
            use_gray = (np.random.rand() < 0.5) and os.path.exists(str(r["full_path"]))
            path = r["full_path"] if use_gray else r["matched_path"]
        img = Image.open(path).convert("RGB")
        return self.tf(img), torch.tensor(int(r["label"]), dtype=torch.long)


def evaluate_retrieval(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, val_mask=None):
    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c = (X_tr - mu) / (np.linalg.norm(X_tr - mu, axis=1, keepdims=True) + 1e-8)
    X_va_c = (X_va - mu) / (np.linalg.norm(X_va - mu, axis=1, keepdims=True) + 1e-8)

    if val_mask is not None:
        X_va_c = X_va_c[val_mask]
        y_va = y_va[val_mask]

    by_h = {}
    for i, n in enumerate(y_tr):
        by_h.setdefault(n, []).append(i)
    names = sorted(by_h.keys())

    protos = np.stack([X_tr_c[by_h[n]].mean(axis=0) for n in names])
    protos /= np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8

    sims_all = X_va_c @ X_tr_c.T
    sims_proto = X_va_c @ protos.T

    t1 = t3 = 0
    for i, true_n in enumerate(y_va):
        scores = {}
        for j, n in enumerate(names):
            idxs = by_h[n]
            top3_sim = float(np.sort(sims_all[i, idxs])[-min(3, len(idxs)):].mean())
            proto_sim = float(sims_proto[i, j])
            scores[n] = 0.5 * top3_sim + 0.5 * proto_sim
        ranked = sorted(scores, key=scores.get, reverse=True)
        t1 += (ranked[0] == true_n)
        t3 += (true_n in ranked[:3])
    n = max(1, len(y_va))
    return t1 / n, t3 / n, mu


def eval_dual_view(model_fn, train_df, val_df, val_tf, title: str):
    X_tr = build_dual_embeddings(model_fn, train_df, "matched_path", val_tf, f"{title} tr")
    X_va = build_dual_embeddings(model_fn, val_df, "bbox_path", val_tf, f"{title} va")

    va_single = (val_df["n_boxes"] <= 1).values
    va_herd = (val_df["n_boxes"] >= 2).values
    y_tr, y_va = train_df["horse_name"].values, val_df["horse_name"].values

    all_t1, all_t3, mu = evaluate_retrieval(X_tr, y_tr, X_va, y_va)
    s_t1, s_t3, _ = evaluate_retrieval(X_tr, y_tr, X_va, y_va, val_mask=va_single)
    h_t1, h_t3, _ = evaluate_retrieval(X_tr, y_tr, X_va, y_va, val_mask=va_herd)

    print(
        f"{title:<24} | ALL Val: {all_t1:.3f}/{all_t3:.3f} "
        f"| Одиночные ({va_single.sum()}): {s_t1:.3f}/{s_t3:.3f} "
        f"| Табунные ({va_herd.sum()}): {h_t1:.3f}/{h_t3:.3f}"
    )
    return all_t1, all_t3, s_t1, mu


def main():
    print(f"Устройство: {DEVICE} | Бэкбон: {BACKBONE_NAME} ({IMG_SIZE}px, CLS+PatchMean, unfreeze={UNFREEZE_LAST})")
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    df = pd.read_csv("dataset_crops.csv")

    model = DINOv2ReID(BACKBONE_NAME, PROJ_DIM, pretrained=True).to(DEVICE)
    cfg = timm.data.resolve_model_data_config(model.backbone)
    mean, std = list(cfg["mean"]), list(cfg["std"])

    val_tf = transforms.Compose([
        LetterboxResize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_tf = transforms.Compose([
        LetterboxResize(IMG_SIZE),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.88, 1.12), fill=(114, 114, 114)),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.05),
        transforms.RandomGrayscale(p=0.20),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])

    df = prepare_metadata_and_clean_train(df, model.backbone, val_tf)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    num_classes = int(df["label"].nunique())

    print("\n--- Оценка (Top-1 / Top-3) ---")
    model.eval()
    eval_dual_view(lambda x: model.extract_backbone(x), train_df, val_df, val_tf, "Zero-Shot DINOv2-L+")

    model.freeze_early_blocks(unfreeze_last=UNFREEZE_LAST)
    arc_head = SubCenterArcFaceHead(PROJ_DIM, num_classes=num_classes, k=4, s=24.0, m=0.25).to(DEVICE)

    sampler = PKDateBatchSampler(train_df, p=8, k=3, steps=STEPS_PER_EPOCH)
    loader = DataLoader(HorseReIDTrainDataset(train_df, train_tf), batch_sampler=sampler, num_workers=0)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 1.5e-5},
        {"params": model.head.parameters(), "lr": 4e-4},
        {"params": arc_head.parameters(), "lr": 4e-4},
    ], weight_decay=2e-2)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, total_iters=2)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - 2, eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[2])
    ce_crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1.0
    best_mu = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        arc_head.train()
        for blk in model.backbone.blocks[:-UNFREEZE_LAST]:
            blk.eval()

        running_loss = 0.0
        for x, y in tqdm(loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            embs = model(x)
            loss_arc = ce_crit(arc_head(embs, y), y)
            loss_sup = supcon_loss(embs, y, temp=0.08)
            loss = loss_arc + 0.75 * loss_sup
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += float(loss.item())

        scheduler.step()
        model.eval()
        all_t1, all_t3, s_t1, mu = eval_dual_view(
            lambda x: model(x), train_df, val_df, val_tf, f"Epoch {epoch:2d} (loss={running_loss/len(loader):.2f})"
        )

        if all_t1 > best_score:
            best_score = all_t1
            best_mu = mu
            torch.save({
                "backbone_name": BACKBONE_NAME,
                "img_size": IMG_SIZE,
                "proj_dim": PROJ_DIM,
                "use_patch_mean": True,
                "mean": mean,
                "std": std,
                "state_dict": model.state_dict(),
                "mean_vec": torch.tensor(best_mu, dtype=torch.float32),
            }, os.path.join(WEIGHTS_DIR, "encoder_v2.pt"))

    # Разбивка ошибок лучшей модели по особям
    ckpt = torch.load(os.path.join(WEIGHTS_DIR, "encoder_v2.pt"), map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    X_tr = build_dual_embeddings(lambda x: model(x), train_df, "matched_path", val_tf, "Финал tr")
    X_va = build_dual_embeddings(lambda x: model(x), val_df, "bbox_path", val_tf, "Финал va")
    va_single = (val_df["n_boxes"] <= 1).values

    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c = (X_tr - mu) / (np.linalg.norm(X_tr - mu, axis=1, keepdims=True) + 1e-8)
    X_va_c = (X_va - mu) / (np.linalg.norm(X_va - mu, axis=1, keepdims=True) + 1e-8)

    by_h = {}
    for i, n in enumerate(train_df["horse_name"].values):
        by_h.setdefault(n, []).append(i)
    names = sorted(by_h.keys())
    protos = np.stack([X_tr_c[by_h[n]].mean(axis=0) for n in names])
    protos /= np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8
    sims_all = X_va_c @ X_tr_c.T
    sims_proto = X_va_c @ protos.T

    stats = {n: [0, 0, 0, 0] for n in names}
    for i, true_n in enumerate(val_df["horse_name"].values):
        sc = {
            n: 0.5 * float(np.sort(sims_all[i, by_h[n]])[-min(3, len(by_h[n])):].mean()) + 0.5 * float(sims_proto[i, j])
            for j, n in enumerate(names)
        }
        pred = max(sc, key=sc.get)
        stats[true_n][1] += 1
        stats[true_n][0] += int(pred == true_n)
        if va_single[i]:
            stats[true_n][3] += 1
            stats[true_n][2] += int(pred == true_n)

    print("\nЛучшая модель v2.1 по особям (ALL | Одиночные):")
    print(f"{'Особь':<16} | {'Все фото':<15} | {'Одиночные фото':<15}")
    print("-" * 52)
    for n in names:
        oa, ta, osg, tsg = stats[n]
        pa = f"{oa}/{ta} ({oa/max(1,ta)*100:4.1f}%)"
        ps = f"{osg}/{tsg} ({osg/max(1,tsg)*100:4.1f}%)" if tsg > 0 else "нет в val"
        print(f"{n:<16} | {pa:<15} | {ps:<15}")

    # Финальная галерея v2.1 по всему датасету (с dual-view для одиночных)
    df_all = df.copy()
    df_all["final_path"] = np.where(df_all["split"] == "train", df_all["matched_path"], df_all["bbox_path"])
    all_embs = build_dual_embeddings(lambda x: model(x), df_all, "final_path", val_tf, "Сборка gallery_v2.pt")
    all_mu = all_embs.mean(axis=0, keepdims=True)

    records = [
        {
            "name": r["horse_name"],
            "season": int(r["season"]),
            "view": "other",
            "embs": {"full": torch.tensor(all_embs[i], dtype=torch.float32)},
        }
        for i, (_, r) in enumerate(df_all.iterrows())
    ]
    torch.save({
        "model_name": BACKBONE_NAME,
        "img_size": IMG_SIZE,
        "proj_dim": PROJ_DIM,
        "use_patch_mean": True,
        "mean": mean,
        "std": std,
        "mean_vec": torch.tensor(all_mu, dtype=torch.float32),
        "records": records,
    }, os.path.join(WEIGHTS_DIR, "gallery_v2.pt"))
    print(f"\nГотово! Лучший ALL Val Top-1 = {best_score:.3f}. Сохранено в weights/encoder_v2.pt и weights/gallery_v2.pt.")


if __name__ == "__main__":
    main()