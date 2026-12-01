"""Reproducible image-F1 selection: CNN and head -> last-stage tuning only.

Run from the project root with the CUDA project environment. Never opens test PNGs.
The stored reader requires no CUDA; training requires CUDA and cached ImageNet weights.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys, json, time, random, hashlib, io, zipfile, argparse
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch, torchvision
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import convnext_tiny, swin_t
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent
OUT = None


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8"
    )


def seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [3, 32, 64, 128, 256]
        self.blocks = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Conv2d(a, b, 3, padding=1, bias=False),
                    nn.BatchNorm2d(b),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
                for a, b in zip(ch, ch[1:])
            ]
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.25)
        self.linear = nn.Linear(256, 2)

    def forward(self, x):
        return self.linear(self.dropout(self.gap(self.blocks(x)).flatten(1)))


class Images(Dataset):
    def __init__(self, table, cache, s):
        self.table = table
        self.cache = cache
        self.rng = np.random.default_rng(s) if s is not None else None

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        rgb = self.cache[row.archive_path]
        rng = self.rng
        if rng is not None:
            if rng.random() < 0.5:
                rgb = rgb[:, ::-1, :]
            if rng.random() < 0.5:
                rgb = rgb[::-1, :, :]
        rgb = rgb.astype(np.float32) / 255
        if rng is not None:
            rgb = (rgb - 0.5) * rng.uniform(0.9, 1.1) + 0.5
            rgb = np.clip(rgb * rng.uniform(0.9, 1.1), 0, 1)
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )
        return (
            torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
            int(row.label == "malignant"),
            i,
        )


def metrics(frame, prefix):
    y = frame.target.to_numpy()
    pred = (frame.p_malignant.to_numpy() >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        prefix + "_" + k: float(v)
        for k, v in dict(
            f1=f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
            acc=(y == pred).mean(),
            sensitivity=tp / (tp + fn),
            specificity=tn / (tn + fp),
        ).items()
    }


def evaluate(model, loader, table):
    model.eval()
    probs = []
    loss_sum = 0
    with torch.inference_mode():
        for x, y, i in loader:
            x = x.to("cuda", memory_format=torch.channels_last)
            y = y.to("cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z = model(x)
                loss = nn.functional.cross_entropy(z, y)
            loss_sum += loss.item() * len(y)
            probs.extend(z.float().softmax(1)[:, 1].cpu().tolist())
    im = table[["archive_path", "group_id"]].copy()
    im["target"] = table.label.eq("malignant").astype(int)
    im["p_malignant"] = probs
    gr = (
        im.groupby("group_id", sort=True)
        .agg(
            target=("target", "first"),
            p_malignant=("p_malignant", "mean"),
            n_images=("target", "size"),
        )
        .reset_index()
    )
    return (
        loss_sum / len(table),
        {**metrics(im, "image"), **metrics(gr, "group")},
        im,
        gr,
    )


def model_init(family, s):
    seed(s)
    if family == "CNN":
        m = CNN()
    else:
        m = (
            convnext_tiny(weights=None)
            if family == "ConvNeXt"
            else swin_t(weights=None)
        )
        filename = (
            "convnext_tiny-983f1562.pth"
            if family == "ConvNeXt"
            else "swin_t-704ceda3.pth"
        )
        m.load_state_dict(
            torch.load(
                ASSETS / "pretrained" / filename, weights_only=True, map_location="cpu"
            )
        )
        if family == "ConvNeXt":
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
        else:
            m.head = nn.Linear(m.head.in_features, 2)
    return m.to("cuda", memory_format=torch.channels_last)


def setup(m, family, phase):
    if family == "CNN":
        return list(m.parameters()), []
    head = m.classifier if family == "ConvNeXt" else m.head
    m.requires_grad_(False)
    head.requires_grad_(True)
    frozen = list(m.features.children())
    if family == "Swin":
        frozen.append(m.norm)
    if phase == "partial":
        m.features[-1].requires_grad_(True)
        frozen = list(m.features.children())[:-1]
        if family == "Swin":
            frozen.append(m.norm)
    return [p for p in m.parameters() if p.requires_grad], frozen


HISTORY = []
SCORES = []


def fit(m, family, fold, s, phase, epochs, lr, train, val, cache, recipe, parent=None):
    seed(s)
    ds = Images(train, cache, s)
    loader = DataLoader(
        ds,
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(s),
        num_workers=0,
        pin_memory=True,
    )
    vl = DataLoader(
        Images(val, cache, None), batch_size=32, num_workers=0, pin_memory=True
    )
    params, frozen = setup(m, family, phase)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    best_key = (-1, 0)
    best = None
    state = None
    elapsed = 0
    for ep in range(1, epochs + 1):
        torch.cuda.synchronize()
        t = time.perf_counter()
        m.train()
        for block in frozen:
            block.eval()
        trainloss = 0
        for x, y, i in loader:
            x = x.to("cuda", memory_format=torch.channels_last)
            y = y.to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z = m(x)
                loss = nn.functional.cross_entropy(z, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            trainloss += loss.item() * len(y)
        vlss, met, im, gr = evaluate(m, vl, val)
        row = dict(
            family=family,
            fold=fold,
            seed=s,
            recipe=recipe,
            phase=phase,
            epoch=ep,
            train_loss=trainloss / len(train),
            val_loss=vlss,
            **met,
            learning_rates=[g["lr"] for g in opt.param_groups],
        )
        key = (met["image_f1"], -ep)
        if key > best_key:
            best_key = key
            best = dict(row)
            state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            bestim = im
            bestgr = gr
        torch.cuda.synchronize()
        row["seconds"] = time.perf_counter() - t
        elapsed += row["seconds"]
        HISTORY.append(row)
        pd.DataFrame(HISTORY).to_csv(OUT / "history.csv", index=False)
        print(
            f'{family} {fold} seed{s} {recipe}/{phase} {ep}/{epochs} imageF1={met["image_f1"]:.4f} groupF1={met["group_f1"]:.4f} loss={vlss:.4f} {row["seconds"]:.2f}s',
            flush=True,
        )
    m.load_state_dict(state)
    name = f"{family}_{fold}_s{s}_{recipe}_{phase}"
    ckpt = OUT / (name + ".pt")
    torch.save(
        dict(
            model_state=state,
            metrics=best,
            recipe=recipe,
            phase=phase,
            seed=s,
            parent=parent,
        ),
        ckpt,
    )
    best.update(
        seconds=elapsed,
        epochs_run=ep,
        checkpoint=ckpt.name,
        checkpoint_sha256=sha(ckpt),
        parent=parent,
    )
    bestim.to_csv(OUT / (name + "_validation_images.csv"), index=False)
    bestgr.to_csv(OUT / (name + "_validation_groups.csv"), index=False)
    SCORES.append(best)
    pd.DataFrame(SCORES).to_csv(OUT / "selected_scores.csv", index=False)
    return best


def run_family(family, fold, s, cache, manifest):
    train = manifest.loc[manifest[fold].eq("train")].reset_index(drop=True)
    val = manifest.loc[manifest[fold].eq("val")].reset_index(drop=True)
    m = model_init(family, s)
    if family == "CNN":
        fit(m, family, fold, s, "cnn", 10, 1e-3, train, val, cache, "CNN")
    else:
        a = fit(m, family, fold, s, "head", 5, 1e-3, train, val, cache, "shared")
        fit(
            m,
            family,
            fold,
            s,
            "partial",
            8,
            1e-4,
            train,
            val,
            cache,
            "partial",
            a["checkpoint_sha256"],
        )
    del m
    torch.cuda.empty_cache()


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--folds",
        nargs="+",
        choices=["fold_1", "fold_2", "fold_3"],
        default=["fold_1", "fold_2", "fold_3"],
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=[42, 43, 44], default=[42, 43, 44]
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=["CNN", "ConvNeXt", "Swin"],
        default=["CNN", "ConvNeXt", "Swin"],
    )
    args = parser.parse_args()
    OUT = args.output or ASSETS / "reruns" / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    OUT.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.is_available(), "Training requires CUDA"
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    manifest = pd.read_csv(ASSETS / "manifest.csv")
    assert len(manifest) == 1670
    expected = json.loads((ASSETS / "provenance.json").read_text(encoding="utf8"))
    assert sha(ROOT / "data/raw/breakhis-400x.zip") == expected["archive_sha256"]
    assert sha(ASSETS / "manifest.csv") == expected["manifest_sha256"]
    for filename, digest in expected["pretrained_sha256"].items():
        assert sha(ASSETS / "pretrained" / filename) == digest
    dump(
        "config.json",
        dict(
            side=160,
            batch_size=32,
            selection="max image macro-F1, earliest epoch tie",
            folds=args.folds,
            seeds=args.seeds,
            families=args.families,
            script_sha256=sha(Path(__file__)),
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            cuda=torch.version.cuda,
        ),
    )
    audits = []
    for fold in args.folds:
        parts = {
            role: manifest.loc[manifest[fold].eq(role)]
            for role in ("train", "val", "test")
        }
        for key in ("archive_path", "group_id", "file_sha256", "pixel_sha256"):
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                assert set(parts[a][key]).isdisjoint(parts[b][key])
        allowed = set(parts["train"].archive_path) | set(parts["val"].archive_path)
        forbidden = set(parts["test"].archive_path)
        cache = {}
        with zipfile.ZipFile(ROOT / "data/raw/breakhis-400x.zip") as archive:

            def load(path):
                assert path in allowed and path not in forbidden
                with Image.open(io.BytesIO(archive.read(path))) as image:
                    small = ImageOps.contain(
                        image.convert("RGB"), (160, 160), Image.Resampling.BILINEAR
                    )
                    canvas = Image.new("RGB", (160, 160), (128, 128, 128))
                    canvas.paste(
                        small, ((160 - small.width) // 2, (160 - small.height) // 2)
                    )
                    return path, np.array(canvas, dtype=np.uint8)

            with ThreadPoolExecutor(8) as pool:
                for path, image in pool.map(load, sorted(allowed)):
                    cache[path] = image
        assert set(cache) == allowed and not (set(cache) & forbidden)
        audits.append(
            dict(
                fold=fold,
                train=len(parts["train"]),
                val=len(parts["val"]),
                train_groups=parts["train"].group_id.nunique(),
                val_groups=parts["val"].group_id.nunique(),
                opened=len(cache),
                test_reads=0,
            )
        )
        pd.DataFrame(audits).to_csv(OUT / "role_audit.csv", index=False)
        for seed_value in args.seeds:
            if seed_value != 42 and fold != "fold_1":
                continue
            for family in args.families:
                if seed_value != 42 and family == "Swin":
                    continue
                run_family(family, fold, seed_value, cache, manifest)
    dump("completion.json", dict(status="complete", test_predictions=0))
    print("Saved:", OUT, flush=True)


if __name__ == "__main__":
    main()
