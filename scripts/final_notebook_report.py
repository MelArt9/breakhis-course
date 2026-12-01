"""CPU-only audit, independent scoring and figures for the final notebook.

Training stays in final_image_protocol.py; this reader never evaluates a network
on CUDA and never writes experimental artifacts.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/final_image_protocol/20261201T133054245928Z"
ANALYSIS = ROOT / "artifacts/final_image_analysis"
ZIP = ROOT / "data/raw/breakhis-400x.zip"
FOLDS = [f"fold_{i}" for i in range(1, 6)]
VARIANTS = ["CNN", "ConvNeXt_A", "ConvNeXt_B", "Swin_A", "Swin_B"]
MAIN = ["CNN", "ConvNeXt_B", "Swin_B"]
METRICS = ["f1", "acc", "sensitivity", "specificity"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def verify_artifacts(run=RUN, analysis=ANALYSIS):
    """Verify metadata for 25 selections and bytes of the 3 released checkpoints.

    The other 22 archived checkpoint byte streams are not bundled or validated.
    All prediction/metric/analysis bytes in this reduced inventory remain required.
    """
    run, analysis = Path(run), Path(analysis)
    assert load_json(run / "completion.json")["status"] == "complete"
    selected = load_json(ROOT / "selected_models.json")
    bundled = {row["checkpoint"]: row["checkpoint_sha256"] for row in selected.values()}
    assert len(bundled) == 3
    records = []
    for directory in [run, analysis]:
        hashes = load_json(directory / "artifact_hashes.json")
        verified = 0
        archived = 0
        for name, expected in hashes.items():
            path = directory / name
            if directory == run and name.endswith(".pt") and name not in bundled:
                archived += 1
                continue
            assert path.is_file(), f"Missing {path}; run python scripts/download_assets.py --data --models"
            assert sha(path) == expected, str(path)
            verified += 1
        records.append(
            {
                "directory": str(directory.relative_to(ROOT)),
                "verified_files": verified,
                "archived_checkpoint_bytes_NOT_validated": archived,
            }
        )
    cfg = load_json(run / "config_locked.json")
    lock = load_json(run / "frozen_selections.json")
    assert lock["count"] == 25 and lock["history_rows"] == 180
    for key, name in [
        ("config_sha256", "config_locked.json"),
        ("winner_sha256", "validation_family_winner.json"),
        ("selected_scores_sha256", "selected_scores.csv"),
        ("history_sha256", "history.csv"),
    ]:
        assert sha(run / name) == lock[key]
    inventory = load_json(run / "artifact_hashes.json")
    scores = pd.read_csv(run / "selected_scores.csv")
    assert len(lock["selections"]) == 25 and len(scores) == 25
    assert len({row["checkpoint"] for row in lock["selections"]}) == 25
    for row in lock["selections"]:
        name, digest = row["checkpoint"], row["checkpoint_sha256"]
        assert inventory[name] == digest  # frozen metadata comparison for ALL 25
        matched = scores[scores.checkpoint.eq(name)]
        assert len(matched) == 1 and matched.iloc[0].checkpoint_sha256 == digest
        if name in bundled:
            assert bundled[name] == digest and sha(run / name) == digest
    assert set(bundled) <= {row["checkpoint"] for row in lock["selections"]}
    print("Frozen metadata: 25/25; checkpoint bytes: 3/3 selected Release models. "
          "Other 22 archived checkpoints are NOT bundled and their bytes are NOT validated. "
          "Metrics below are recomputed from verified saved predictions, not fresh inference of all 25 models.")
    assert sha(run / "manifest.csv") == cfg["manifest_sha256"]
    assert sha(ZIP) == cfg["archive_sha256"]
    assert cfg["normalization"] == {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    provenance = load_json(analysis / "provenance.json")
    assert (ROOT / provenance["run"].replace("\\", "/")).resolve() == run.resolve()
    for name, expected in provenance["source_files"].items():
        assert sha(run / name) == expected
    assert sha(ROOT / "scripts/final_image_analysis.py") == provenance["script_sha256"]
    winner = load_json(run / "validation_family_winner.json")
    assert winner["family"] == "Swin" and winner["test_reads"] == 0
    assert load_json(analysis / "config.json")["winner"] == winner
    return pd.DataFrame(records)


def source_audit(run=RUN):
    """Recompute PNG decoding/deduplication with the real preparation module."""
    from scripts import prepare_splits as prep

    rows, duplicates, counts = prep.scan_archive(ZIP)
    prep.assign_folds(rows)
    prep.validate(rows)
    source = pd.DataFrame(rows)
    manifest = pd.read_csv(
        Path(run) / "manifest.csv", dtype={"group_id": str, "image_index": str}
    )
    columns = [*prep.IMAGE_FIELDS, *FOLDS]
    for col in columns:
        assert (
            source[col].astype(str).tolist() == manifest[col].astype(str).tolist()
        ), col
    assert sum(counts.values()) == 1693 and len(duplicates) == 23
    assert len(manifest) == 1670 and manifest.group_id.nunique() == 70
    duplicate_table = pd.DataFrame(duplicates)
    originals = pd.concat(
        [
            manifest,
            duplicate_table[manifest.columns.intersection(duplicate_table.columns)],
        ],
        ignore_index=True,
    )
    properties = []
    with ZipFile(ZIP) as archive:
        for row in originals.itertuples():
            with Image.open(io.BytesIO(archive.read(row.archive_path))) as image:
                properties.append(
                    dict(
                        mode=image.mode,
                        width=image.width,
                        height=image.height,
                        channels=len(image.getbands()),
                    )
                )
    properties = pd.DataFrame(properties).value_counts().rename("images").reset_index()
    return manifest, duplicate_table, originals, properties


def class_counts(table):
    return table.groupby("label").agg(
        images=("archive_path", "size"), groups=("group_id", "nunique")
    )


def split_audit(manifest):
    rows = []
    for fold in FOLDS:
        parts = {r: manifest[manifest[fold].eq(r)] for r in ["train", "val", "test"]}
        for key in ["group_id", "file_sha256", "pixel_sha256", "archive_path"]:
            for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
                assert set(parts[a][key]).isdisjoint(parts[b][key])
        for role, part in parts.items():
            for label, group in part.groupby("label"):
                rows.append(
                    dict(
                        fold=fold,
                        role=role,
                        label=label,
                        images=len(group),
                        groups=group.group_id.nunique(),
                    )
                )
    assert manifest[FOLDS].eq("test").sum(axis=1).eq(1).all()
    return pd.DataFrame(rows)


def read_rgb(path):
    with ZipFile(ZIP) as archive:
        with Image.open(io.BytesIO(archive.read(path))) as image:
            return image.convert("RGB").copy()


def letterbox(image):
    small = ImageOps.contain(image, (160, 160), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (160, 160), (128, 128, 128))
    canvas.paste(small, ((160 - small.width) // 2, (160 - small.height) // 2))
    return np.asarray(canvas)


def example_grid(manifest):
    examples = (
        manifest[manifest.fold_1.eq("train")].groupby("subtype", sort=True).head(1)
    )
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    for ax, row in zip(axes.flat, examples.itertuples()):
        rgb = read_rgb(row.archive_path)
        ax.imshow(rgb)
        ax.set_title(f"{row.subtype} · {row.label}\n{rgb.width}×{rgb.height}")
        ax.axis("off")
    fig.suptitle("Восемь подтипов: только train fold 1")
    return fig


def augmentation_batch(manifest):
    import torch
    from scripts.final_image_protocol import Images

    table = (
        manifest[manifest.fold_1.eq("train")]
        .groupby("subtype", sort=True)
        .head(1)
        .reset_index(drop=True)
    )
    cache = {p: letterbox(read_rgb(p)) for p in table.archive_path}
    dataset = Images(table, cache, 42)
    batch = next(
        iter(
            torch.utils.data.DataLoader(
                dataset, batch_size=8, shuffle=False, num_workers=0
            )
        )
    )
    assert tuple(batch[0].shape) == (8, 3, 160, 160)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    fig, axes = plt.subplots(3, 8, figsize=(16, 6), layout="constrained")
    for j, row in enumerate(table.itertuples()):
        for i, rgb in enumerate(
            [
                read_rgb(row.archive_path),
                cache[row.archive_path],
                np.clip(batch[0][j].numpy().transpose(1, 2, 0) * std + mean, 0, 1),
            ]
        ):
            axes[i, j].imshow(rgb)
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(row.subtype)
    for i, title in enumerate(["Исходный RGB", "Letterbox 160", "Train augmentation"]):
        axes[i, 0].set_ylabel(title)
        axes[i, 0].axis("on")
        axes[i, 0].set_xticks([])
        axes[i, 0].set_yticks([])
    return fig, batch


def architectures():
    import torch
    from torch import nn
    from torchvision.models import convnext_tiny, swin_t
    from scripts.final_image_protocol import CNN, setup

    torch.set_num_threads(4)
    rows, masks, shapes = [], [], []
    for family in ["CNN", "ConvNeXt", "Swin"]:
        if family == "CNN":
            model = CNN()
        elif family == "ConvNeXt":
            model = convnext_tiny(weights=None)
            model.classifier[-1] = nn.Linear(768, 2)
        else:
            model = swin_t(weights=None)
            model.head = nn.Linear(768, 2)
        model.eval()
        modules = (
            list(model.blocks.named_children())
            if family == "CNN"
            else list(model.features.named_children())
        )
        handles = []

        def hook(name):
            def capture(module, args, output):
                shapes.append(
                    dict(
                        family=family,
                        block=name,
                        output=str(tuple(output.shape)),
                        parameters=sum(p.numel() for p in module.parameters()),
                    )
                )

            return capture

        for name, module in modules:
            handles.append(module.register_forward_hook(hook(name)))
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, 160, 160))
        for handle in handles:
            handle.remove()
        for phase in (["cnn"] if family == "CNN" else ["head", "partial"]):
            params, frozen = setup(model, family, phase)
            rows.append(
                dict(
                    family=family,
                    phase=phase,
                    input="1×3×160×160",
                    output=str(tuple(output.shape)),
                    total_parameters=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(p.numel() for p in params),
                    frozen_eval_blocks=len(frozen),
                )
            )
            for name, param in model.named_parameters():
                if param.requires_grad:
                    masks.append(
                        dict(
                            family=family,
                            phase=phase,
                            parameter=name,
                            elements=param.numel(),
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(shapes), pd.DataFrame(masks)


def score(table):
    y = table.target.to_numpy(int)
    p = table.p_malignant.to_numpy(float)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        f1=f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0),
        acc=float((pred == y).mean()),
        sensitivity=tp / (tp + fn),
        specificity=tn / (tn + fp),
    ), np.array([[tn, fp], [fn, tp]])


def recompute(run=RUN):
    """Recompute all 8 metrics from image predictions; derive groups independently."""
    run = Path(run)
    manifest = pd.read_csv(run / "manifest.csv", dtype={"group_id": str})
    rows, pooled, matrices, images = [], [], {}, {}
    for variant in VARIANTS:
        folds = []
        for fold in FOLDS:
            frame = pd.read_csv(
                run / f"{variant}_{fold}_test_images.csv", dtype={"group_id": str}
            )
            ref = manifest[manifest[fold].eq("test")]
            joined = ref.merge(
                frame, on=["archive_path", "group_id"], validate="one_to_one"
            )
            assert len(joined) == len(ref) == len(frame)
            assert joined.target.eq(joined.label.eq("malignant").astype(int)).all()
            assert frame.fold.eq(fold).all()
            groups = frame.groupby("group_id", as_index=False).agg(
                target=("target", "first"),
                p_malignant=("p_malignant", "mean"),
                n_images=("target", "size"),
            )
            saved_groups = (
                pd.read_csv(
                    run / f"{variant}_{fold}_test_groups.csv", dtype={"group_id": str}
                )
                .sort_values("group_id")
                .reset_index(drop=True)
            )
            np.testing.assert_allclose(
                groups.p_malignant, saved_groups.p_malignant, atol=1e-14, rtol=0
            )
            row = dict(variant=variant, fold=fold)
            for level, table in [("image", frame), ("group", groups)]:
                met, matrix = score(table)
                row.update({f"{level}_{k}": v for k, v in met.items()})
                matrices[variant, fold, level] = matrix
            rows.append(row)
            folds.append(frame)
        oof = pd.concat(folds, ignore_index=True)
        assert len(oof) == 1670 and oof.archive_path.is_unique
        assert oof.group_id.nunique() == 70
        images[variant] = oof
        groups = oof.groupby("group_id", as_index=False).agg(
            target=("target", "first"), p_malignant=("p_malignant", "mean")
        )
        row = dict(variant=variant)
        for level, table in [("image", oof), ("group", groups)]:
            met, matrix = score(table)
            row.update({f"{level}_{k}": v for k, v in met.items()})
            matrices[variant, "OOF", level] = matrix
        pooled.append(row)
    per_fold, pooled = pd.DataFrame(rows), pd.DataFrame(pooled)
    keys = [f"{level}_{metric}" for level in ["image", "group"] for metric in METRICS]
    summary = per_fold.groupby("variant")[keys].agg(["mean", "std"])
    for name, actual in [("test_per_fold.csv", per_fold), ("test_pooled.csv", pooled)]:
        saved = pd.read_csv(run / name).set_index(
            ["variant", "fold"] if "fold" in actual else ["variant"]
        )
        computed = actual.set_index(saved.index.names)
        np.testing.assert_allclose(
            computed[keys].sort_index(), saved[keys].sort_index(), atol=1e-12, rtol=0
        )
    saved = pd.read_csv(run / "test_mean_sd.csv").set_index("variant")
    for key in keys:
        for stat, suffix in [("mean", "mean"), ("std", "sd")]:
            np.testing.assert_allclose(
                summary[(key, stat)].sort_index(),
                saved[key + "_" + suffix].sort_index(),
                atol=1e-12,
                rtol=0,
            )
    return per_fold, summary, pooled, matrices, images


def check_selection(run=RUN):
    run = Path(run)
    history = pd.read_csv(run / "history.csv")
    selected = pd.read_csv(run / "selected_scores.csv")
    assert len(history) == 180 and len(selected) == 25
    for row in selected.itertuples():
        part = history[
            history.family.eq(row.family)
            & history.fold.eq(row.fold)
            & history.phase.eq(row.phase)
        ]
        best = part.sort_values(["image_f1", "epoch"], ascending=[False, True]).iloc[0]
        assert best.epoch == row.epoch and abs(best.image_f1 - row.image_f1) < 1e-12
        assert len(part) == {"cnn": 10, "head": 5, "partial": 8}[row.phase]
    lock = load_json(run / "frozen_selections.json")
    refs = {(r["family"], r["fold"], r["phase"]): r for r in lock["selections"]}
    for row in lock["selections"]:
        if row["phase"] == "partial":
            assert (
                row["parent"]
                == refs[row["family"], row["fold"], "head"]["checkpoint_sha256"]
            )
    events = [
        json.loads(line)
        for line in (run / "data_access.jsonl").read_text().splitlines()
    ]
    freeze = next(
        i for i, e in enumerate(events) if e["kind"] == "all_selections_frozen"
    )
    assert all(
        i > freeze
        for i, e in enumerate(events)
        if e["kind"] == "decode_begin" and e["role"] == "test"
    )
    return history, selected


def phase_table(selected, per_fold):
    rows = []
    for family in ["ConvNeXt", "Swin"]:
        for phase, suffix in [("head", "A"), ("partial", "B")]:
            val = selected[selected.family.eq(family) & selected.phase.eq(phase)]
            test = per_fold[per_fold.variant.eq(family + "_" + suffix)]
            rows.append(
                dict(
                    family=family,
                    phase=suffix,
                    selected_epochs=", ".join(
                        val.sort_values("fold").epoch.astype(str)
                    ),
                    validation_image_f1_mean=val.image_f1.mean(),
                    validation_image_f1_sd=val.image_f1.std(),
                    validation_group_f1_mean=val.group_f1.mean(),
                    test_image_f1_mean=test.image_f1.mean(),
                    test_image_f1_sd=test.image_f1.std(),
                    test_group_f1_mean=test.group_f1.mean(),
                )
            )
    return pd.DataFrame(rows)


def learning_curves(history):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    for i, family in enumerate(["CNN", "ConvNeXt", "Swin"]):
        for fold_index, fold in enumerate(FOLDS):
            part = history[history.family.eq(family) & history.fold.eq(fold)].copy()
            part["step"] = part.epoch + np.where(part.phase.eq("partial"), 5, 0)
            axes[i, 0].plot(part.step, part.image_f1, marker=".", label=fold)
            axes[i, 1].plot(
                part.step,
                part.train_loss,
                color=f"C{fold_index}",
                label=fold + " train",
            )
            axes[i, 1].plot(
                part.step,
                part.val_loss,
                color=f"C{fold_index}",
                ls="--",
                label=fold + " val",
            )
        axes[i, 0].set_title(family + " · validation image macro-F1")
        axes[i, 0].set_ylim(0, 1)
        axes[i, 1].set_title(family + " · cross-entropy")
        for ax in axes[i]:
            ax.set_xlabel("Эпоха CNN / A → B")
            if family != "CNN":
                ax.axvline(5.5, color="black", ls=":", label="A → B")
        axes[i, 0].legend(ncol=3, fontsize=8)
    return fig


def quality_plot(per_fold, pooled):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, level in zip(axes, ["image", "group"]):
        for j, variant in enumerate(MAIN):
            values = per_fold[per_fold.variant.eq(variant)][level + "_f1"]
            ax.scatter(
                np.full(5, j), values, marker="o", facecolors="none", edgecolors="gray"
            )
            ax.errorbar(
                j, values.mean(), yerr=values.std(), fmt="s", color="#28658c", capsize=6
            )
            value = pooled.set_index("variant").loc[variant, level + "_f1"]
            ax.scatter(j + 0.14, value, marker="D", color="#a24b19")
        ax.set_xticks(range(3), MAIN)
        ax.set_ylim(0, 1)
        ax.set_ylabel("macro-F1")
        ax.set_title(level + ": круги=фолды, квадрат=mean±SD, ромб=pooled")
    return fig


def confusion_plot(matrices):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    for i, level in enumerate(["image", "group"]):
        for j, variant in enumerate(MAIN):
            matrix = matrices[variant, "OOF", level]
            ax = axes[i, j]
            ax.imshow(matrix, cmap="Blues")
            for (y, x), value in np.ndenumerate(matrix):
                ax.text(
                    x,
                    y,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > matrix.max() / 2 else "black",
                )
            ax.set_xticks([0, 1], ["benign", "malignant"])
            ax.set_yticks([0, 1], ["benign", "malignant"])
            ax.set_xlabel("Прогноз")
            ax.set_ylabel("Истина")
            ax.set_title(variant + " · " + level)
    return fig


def efficiency(history, run=RUN):
    rows = []
    for family, part in history.groupby("family", sort=False):
        times = part.groupby("fold")["train_seconds"].sum()
        vals = part.groupby("fold")["val_seconds"].sum()
        rows.append(
            dict(
                family=family,
                epochs_per_fold=len(part) // 5,
                train_s_per_fold_mean=times.mean(),
                train_s_per_fold_sd=times.std(),
                val_s_per_fold_mean=vals.mean(),
                train_peak_allocated_MiB=part.train_peak_allocated_bytes.max() / 2**20,
                train_peak_reserved_MiB=part.train_peak_reserved_bytes.max() / 2**20,
            )
        )
    return (
        pd.DataFrame(rows),
        pd.read_csv(Path(run) / "latency.csv"),
        load_json(Path(run) / "latency_semantics.json"),
    )


def analysis_tables(analysis=ANALYSIS):
    analysis = Path(analysis)
    replay = pd.read_csv(analysis / "clean_replay_audit.csv")
    assert (
        replay.prediction_mismatches.eq(0).all()
        and replay.max_abs_probability_error.le(1e-6).all()
    )
    images = pd.read_csv(analysis / "robustness_images.csv", dtype={"group_id": str})
    groups = pd.read_csv(analysis / "robustness_groups.csv", dtype={"group_id": str})
    saved = pd.read_csv(analysis / "robustness_metrics.csv")
    for unit, table, expected in [("images", images, 1670), ("groups", groups, 70)]:
        assert table.groupby("scenario").size().eq(expected).all()
        for scenario, part in table.groupby("scenario"):
            met, matrix = score(part)
            ref = saved[
                saved.unit.eq(unit) & saved.scenario.eq(scenario) & saved.fold.eq("all")
            ].iloc[0]
            for key, column in [
                ("f1", "macro_f1"),
                ("acc", "accuracy"),
                ("sensitivity", "sensitivity"),
                ("specificity", "specificity"),
            ]:
                assert abs(met[key] - ref[column]) < 1e-12
    diag = pd.read_csv(analysis / "ig_diagnostics.csv")
    assert len(diag) == 15 and np.isfinite(diag.select_dtypes("number")).all().all()
    assert diag.p_cpu.sub(diag.p_oof).abs().le(0.01).all()
    maps = np.load(analysis / "ig_maps.npz", allow_pickle=False)
    assert (
        maps["signed_maps"].shape == (15, 160, 160)
        and np.isfinite(maps["signed_maps"]).all()
    )
    return replay, saved, diag, maps


def robustness_plot(scores):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    for ax, unit, title in zip(
        axes, ["images", "groups"], ["Кадры (1670)", "Группы (70)"]
    ):
        part = scores[scores.unit.eq(unit) & scores.fold.eq("all")]
        ax.barh(part.scenario, part.macro_f1, color="#28658c")
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("OOF macro-F1")
        ax.set_title("Swin B · " + title)
        for j, row in enumerate(part.itertuples()):
            ax.text(
                min(row.macro_f1 + 0.01, 0.89),
                j,
                f"{row.macro_f1:.3f} ({row.delta_macro_f1_pp:+.1f} п.п.)",
                va="center",
                fontsize=8,
            )
    return fig


def ig_figure(maps, diag, case):
    fig, axes = plt.subplots(1, 5, figsize=(14, 4), layout="constrained")
    k = np.flatnonzero(maps["input_cases"] == case)[0]
    mask = maps["image_mask"][k]
    for ax, name, title in zip(
        axes[:2], ["rgb", "baseline"], ["Вход", "Размытая опора"]
    ):
        ax.imshow(maps[name][k])
        ax.set_title(title)
        ax.axis("off")
    for ax, family in zip(axes[2:], ["CNN", "ConvNeXt", "Swin"]):
        j = np.flatnonzero(
            (maps["map_cases"] == case) & (maps["map_families"] == family)
        )[0]
        heat = maps["signed_maps"][j]
        scale = np.percentile(abs(heat[mask]), 99)
        row = diag[diag.case.eq(case) & diag.family.eq(family)].iloc[0]
        ax.imshow(
            np.ma.masked_where(~mask, heat), cmap="RdBu_r", vmin=-scale, vmax=scale
        )
        ax.set_title(
            f"{family}: {row.outcome}\np={row.p_oof:.4f}"
            + (" *" if not row.converged else "")
        )
        ax.set_xlabel(f"Шкала ±{scale:.2e}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"{case} · синий уменьшает z₁−z₀, красный увеличивает; шкалы индивидуальны"
    )
    return fig


def extended_metrics(run=RUN):
    """Derive classification and ranking metrics from the same frozen predictions."""
    from sklearn.metrics import precision_score, balanced_accuracy_score

    rows = []
    for variant in MAIN:
        images = pd.read_csv(
            Path(run) / f"{variant}_oof_images.csv", dtype={"group_id": str}
        )
        for fold, frame in [("OOF", images)] + list(images.groupby("fold")):
            groups = frame.groupby("group_id", as_index=False).agg(
                target=("target", "first"), p_malignant=("p_malignant", "mean")
            )
            for level, table in [("images", frame), ("groups", groups)]:
                y = table.target.to_numpy(int)
                p = table.p_malignant.to_numpy(float)
                pred = p >= 0.5
                basic, _ = score(table)
                rows.append(
                    dict(
                        variant=variant,
                        fold=fold,
                        unit=level,
                        n=len(table),
                        macro_f1=basic["f1"],
                        accuracy=basic["acc"],
                        recall=basic["sensitivity"],
                        specificity=basic["specificity"],
                        precision=precision_score(y, pred, zero_division=0),
                        balanced_accuracy=balanced_accuracy_score(y, pred),
                        roc_auc=roc_auc_score(y, p),
                        average_precision=average_precision_score(y, p),
                    )
                )
    all_scores = pd.DataFrame(rows)
    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "macro_f1",
        "balanced_accuracy",
        "roc_auc",
        "average_precision",
    ]
    pooled = all_scores.loc[all_scores.fold.eq("OOF")].set_index(["unit", "variant"])
    spread = (
        all_scores.loc[all_scores.fold.ne("OOF")]
        .groupby(["unit", "variant"])[metric_columns]
        .agg(["mean", "std"])
    )
    return pooled[["n"] + metric_columns], spread
