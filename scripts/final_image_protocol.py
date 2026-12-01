"""Reproducible image-F1 selection: CNN and head -> last-stage tuning only.

Standalone final protocol. All 25 checkpoints freeze before fold-role test decoding.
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

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "artifacts/partial_image_selection"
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
        correct = 0
        torch.cuda.reset_peak_memory_stats()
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
            correct += (z.detach().argmax(1) == y).sum().item()
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - t
        train_peak_allocated = torch.cuda.max_memory_allocated()
        train_peak_reserved = torch.cuda.max_memory_reserved()
        vt = time.perf_counter()
        vlss, met, im, gr = evaluate(m, vl, val)
        torch.cuda.synchronize()
        val_seconds = time.perf_counter() - vt
        row = dict(
            family=family,
            fold=fold,
            seed=s,
            recipe=recipe,
            phase=phase,
            epoch=ep,
            train_loss=trainloss / len(train),
            train_acc=correct / len(train),
            train_seconds=train_seconds,
            val_seconds=val_seconds,
            train_peak_allocated_bytes=train_peak_allocated,
            train_peak_reserved_bytes=train_peak_reserved,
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



FOLDS = [f'fold_{i}' for i in range(1,6)]

def utc():
    return datetime.now(timezone.utc).isoformat()

def event(kind, **kw):
    with (OUT/'data_access.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(dict(time=utc(),kind=kind,**kw))+'\n')

def reports():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'report').rglob('*')) if p.is_file() and p.suffix.lower() in ('.docx','.pdf')}

def decode(table,fold,role,frozen_digest=None):
    if role=='test':
        assert len(SCORES)==25
        assert frozen_digest==sha(OUT/'frozen_selections.json')
        assert all(sha(OUT/r['checkpoint'])==r['checkpoint_sha256'] for r in SCORES)
        assert (OUT/'validation_family_winner.json').exists()
        assert table[fold].eq('test').all()
    else:
        assert role=='train_val' and table[fold].isin(['train','val']).all()
    event('decode_begin',fold=fold,role=role,n=len(table),frozen_sha256=frozen_digest)
    expected=table.set_index('archive_path').file_sha256.to_dict()
    cache={}
    with zipfile.ZipFile(ROOT/'data/raw/breakhis-400x.zip') as archive:
        def load(path):
            raw=archive.read(path)
            assert hashlib.sha256(raw).hexdigest()==expected[path]
            with Image.open(io.BytesIO(raw)) as image:
                small=ImageOps.contain(image.convert('RGB'),(160,160),Image.Resampling.BILINEAR)
                canvas=Image.new('RGB',(160,160),(128,128,128))
                canvas.paste(small,((160-small.width)//2,(160-small.height)//2))
                return path,np.array(canvas,dtype=np.uint8)
        with ThreadPoolExecutor(8) as pool:
            for path,image in pool.map(load,sorted(expected)):
                cache[path]=image
    with (OUT/'decoded_paths.jsonl').open('a',encoding='utf8') as f:
        for path in sorted(cache):
            f.write(json.dumps(dict(time=utc(),fold=fold,role=role,archive_path=path))+'\n')
    event('decode_complete',fold=fold,role=role,n=len(cache))
    return cache

def latency():
    rows=[]
    for family in ('CNN','ConvNeXt','Swin'):
        m=model_init(family,42)
        row=next(r for r in SCORES if r['family']==family and r['phase'] in ('cnn','partial'))
        m.load_state_dict(torch.load(OUT/row['checkpoint'],weights_only=False,map_location='cpu')['model_state'])
        m.eval()
        for batch in (1,32):
            x=torch.zeros(batch,3,160,160,device='cuda').contiguous(memory_format=torch.channels_last)
            values=[]
            with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.float16):
                for _ in range(20): m(x)
                torch.cuda.synchronize()
                for _ in range(100):
                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    a.record(); m(x); b.record(); torch.cuda.synchronize()
                    values.append(a.elapsed_time(b))
            rows.append(dict(family=family,batch=batch,median_batch_ms=float(np.median(values)),median_per_image_ms=float(np.median(values))/batch,warmup=20,repeats=100,checkpoint=row['checkpoint'],parameters=sum(p.numel() for p in m.parameters())))
        del m
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(OUT/'latency.csv',index=False)
    dump('latency_semantics.json',dict(gpu=torch.cuda.get_device_name(),dtype='autocast float16',layout='channels_last',input='resident synthetic zeros; no preprocessing/transfer/softmax',timing='CUDA events forward only; synchronize each repeat; median100 after20 warmup',weights='selected fold1 CNN/B; A/B identical architecture'))

def summarize(scores):
    scores=pd.DataFrame(scores)
    scores.to_csv(OUT/'test_per_fold.csv',index=False)
    keys=[f'{level}_{metric}' for level in ('image','group') for metric in ('f1','acc','sensitivity','specificity')]
    rows=[]
    pooled=[]
    for variant in scores.variant.unique():
        sub=scores[scores.variant.eq(variant)]
        result=dict(variant=variant)
        for key in keys:
            result[key+'_mean']=float(sub[key].mean())
            result[key+'_sd']=float(sub[key].std(ddof=1))
        rows.append(result)
        met={}
        for level in ('image','group'):
            table=pd.concat([pd.read_csv(OUT/f'{variant}_{fold}_test_{level}s.csv') for fold in FOLDS],ignore_index=True)
            key='archive_path' if level=='image' else 'group_id'
            assert not table[key].duplicated().any()
            assert len(table)==(1670 if level=='image' else 70)
            table.to_csv(OUT/f'{variant}_oof_{level}s.csv',index=False)
            met.update(metrics(table,level))
        pooled.append(dict(variant=variant,**met))
    pd.DataFrame(rows).to_csv(OUT/'test_mean_sd.csv',index=False)
    pd.DataFrame(pooled).to_csv(OUT/'test_pooled.csv',index=False)
    base=scores[scores.variant.eq('CNN')].set_index('fold')
    differences=[]
    for variant in ('ConvNeXt_B','Swin_B'):
        sub=scores[scores.variant.eq(variant)].set_index('fold')
        for fold in FOLDS:
            differences.append(dict(variant=variant,baseline='CNN',fold=fold,**{key:float(sub.loc[fold,key]-base.loc[fold,key]) for key in keys}))
    diffs=pd.DataFrame(differences)
    diffs.to_csv(OUT/'paired_differences.csv',index=False)
    diffs.groupby('variant')[keys].agg(['mean','std']).to_csv(OUT/'paired_differences_mean_sd.csv')

def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--max-hours',type=float,default=2.0)
    args=parser.parse_args()
    OUT=(args.output or ROOT/'artifacts/final_image_protocol'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')).resolve()
    assert OUT.parent==(ROOT/'artifacts/final_image_protocol').resolve()
    OUT.mkdir(parents=True,exist_ok=False)
    deadline=time.monotonic()+args.max_hours*3600
    before=reports()
    dump('report_hashes_before.json',before)
    try:
        assert torch.cuda.is_available()
        torch.set_num_threads(6)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        mp=ASSETS/'manifest.csv'
        expected=json.loads((ASSETS/'provenance.json').read_text(encoding='utf8'))
        assert sha(mp)==expected['manifest_sha256']
        assert sha(ROOT/'data/raw/breakhis-400x.zip')==expected['archive_sha256']
        for name,digest in expected['pretrained_sha256'].items(): assert sha(ASSETS/'pretrained'/name)==digest
        manifest=pd.read_csv(mp)
        assert len(manifest)==1670 and manifest.group_id.nunique()==70
        assert manifest.groupby('group_id').label.nunique().max()==1
        assert manifest[FOLDS].eq('test').sum(axis=1).eq(1).all()
        (OUT/'manifest.csv').write_bytes(mp.read_bytes())
        (OUT/'runner.py').write_bytes(Path(__file__).read_bytes())
        config=dict(locked_at=utc(),folds=FOLDS,seed=42,fresh_all_folds=True,side=160,batch_size=32,workers=0,
            resize='RGB PIL ImageOps.contain bilinear; centered gray128 letterbox',
            normalization=dict(mean=[.485,.456,.406],std=[.229,.224,.225]),
            augmentation='independent horizontal/vertical flips p=.5; contrast U(.9,1.1) about .5; brightness U(.9,1.1), clip0..1',
            optimizer='AdamW',weight_decay=1e-4,cnn=dict(epochs=10,lr=1e-3),A=dict(epochs=5,lr=1e-3,trainable='head'),
            B=dict(epochs=8,lr=1e-4,trainable='last features stage and head; Swin norm frozen',initialization='selected A'),
            selection='EACH phase max validation IMAGE macro-F1; exact tie earliest epoch',threshold=.5,group_probability='arithmetic mean over group images',
            family_winner_rule='max mean selected validation image F1 over5 folds among CNN/ConvNeXt B/Swin B; exact tie alphabetic family',
            expected_checkpoints=25,expected_history_rows=180,max_hours=args.max_hours,
            source_recipe_sha256=sha(ASSETS/'experiment.py'),script_sha256=sha(Path(__file__)),manifest_sha256=sha(mp),
            archive_sha256=expected['archive_sha256'],pretrained_sha256=expected['pretrained_sha256'],torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.version.cuda,python=sys.version,gpu=torch.cuda.get_device_name(),deterministic=True,amp='float16',layout='channels_last')
        dump('config_locked.json',config)
        (OUT/'README.md').write_text('''# Final image-first partial protocol

Fresh five-fold seed42 rerun. EACH phase selects validation image macro-F1, earliest epoch ties. Main comparison CNN vs B; A retained for teaching. Robustness family selected before test from mean validation image F1 across5 folds. Group scores use arithmetic mean probability and threshold .5.

Limitations: prior test exposure occurred during earlier project experiments. This auditable rerun is not a pristine prospective holdout or external validation. Single seed,70 groups,400x only. Fold SD is descriptive; folds are related. Pooled image metrics weight images equally; pooled group metrics weight groups equally.

Train accuracy is augmented online minibatch accuracy; validation accuracy is epoch-end. Train/validation times are separate synchronized wall times. Memory is PyTorch training allocation/reservation peak, excluding other GPU processes. Latency uses same GPU,AMP float16,channels-last,resident synthetic tensors,20 warmup/100 repeats,CUDA forward events synchronized each repeat; excludes preprocessing/transfers/softmax. A/B share architecture.

All25 checkpoint selections freeze before any fold-role test image decode. Ordinary cross-validation permits a fold-test image to be another fold training/validation image. Archive provenance hashing reads compressed bytes before training but does not decode test images. Per-fold split and per-image decode logs are saved. Reports/notebook and old artifacts are never written. All source weights come from preserved local cache.
''',encoding='utf8')
        event('protocol_locked',config_sha256=sha(OUT/'config_locked.json'),checkpoint_count=0)
        audits=[]
        for fold in FOLDS:
            if time.monotonic()>deadline: raise TimeoutError('Predeclared training time bound exceeded; test prohibited')
            parts={role:manifest[manifest[fold].eq(role)].reset_index(drop=True) for role in ('train','val','test')}
            for key in ('archive_path','group_id','file_sha256','pixel_sha256'):
                for a,b in (('train','val'),('train','test'),('val','test')): assert set(parts[a][key]).isdisjoint(parts[b][key])
            audits.append(dict(fold=fold,**{f'{role}_{unit}':len(table) if unit=='images' else table.group_id.nunique() for role,table in parts.items() for unit in ('images','groups')}))
            pd.DataFrame(audits).to_csv(OUT/'split_audit.csv',index=False)
            cache=decode(manifest[manifest[fold].isin(['train','val'])],fold,'train_val')
            for family in ('CNN','ConvNeXt','Swin'):
                if time.monotonic()>deadline: raise TimeoutError('Predeclared training time bound exceeded')
                run_family(family,fold,42,cache,manifest)
            del cache
        assert len(SCORES)==25 and len(HISTORY)==180
        assert all(sha(OUT/r['checkpoint'])==r['checkpoint_sha256'] for r in SCORES)
        eligible=[r for r in SCORES if r['phase'] in ('cnn','partial')]
        means={family:float(np.mean([r['image_f1'] for r in eligible if r['family']==family])) for family in ('CNN','ConvNeXt','Swin')}
        winner=sorted(means,key=lambda name:(-means[name],name))[0]
        dump('validation_family_winner.json',dict(frozen_at=utc(),rule=config['family_winner_rule'],family=winner,means=means,test_reads=0))
        dump('frozen_selections.json',dict(frozen_at=utc(),selections=SCORES,count=25,history_rows=len(HISTORY),config_sha256=sha(OUT/'config_locked.json'),winner_sha256=sha(OUT/'validation_family_winner.json'),selected_scores_sha256=sha(OUT/'selected_scores.csv'),history_sha256=sha(OUT/'history.csv')))
        frozen_digest=sha(OUT/'frozen_selections.json')
        event('all_selections_frozen',count=25,frozen_sha256=frozen_digest,winner=winner)
        print('FROZEN',OUT,'winner',winner,means,flush=True)
        test_scores=[]
        for fold in FOLDS:
            table=manifest[manifest[fold].eq('test')].reset_index(drop=True)
            cache=decode(table,fold,'test',frozen_digest)
            loader=DataLoader(Images(table,cache,None),batch_size=32,num_workers=0,pin_memory=True)
            for row in [r for r in SCORES if r['fold']==fold]:
                family=row['family']
                variant=family if family=='CNN' else family+('_A' if row['phase']=='head' else '_B')
                m=model_init(family,42)
                m.load_state_dict(torch.load(OUT/row['checkpoint'],weights_only=False,map_location='cpu')['model_state'])
                t=time.perf_counter()
                loss,met,im,gr=evaluate(m,loader,table)
                torch.cuda.synchronize()
                for level,frame in (('image',im),('group',gr)):
                    frame.insert(0,'fold',fold)
                    frame.to_csv(OUT/f'{variant}_{fold}_test_{level}s.csv',index=False)
                test_scores.append(dict(variant=variant,fold=fold,loss=loss,seconds=time.perf_counter()-t,checkpoint=row['checkpoint'],**met))
                event('test_scored',fold=fold,variant=variant,checkpoint_sha256=row['checkpoint_sha256'])
                del m
                torch.cuda.empty_cache()
            del cache
        summarize(test_scores)
        latency()
        dump('completion.json',dict(status='complete',completed_at=utc(),frozen_sha256=frozen_digest,selected_checkpoints=25,history_rows=len(HISTORY),test_rows=len(test_scores),validation_family_winner=winner))
        print(pd.read_csv(OUT/'test_pooled.csv').to_string(index=False),flush=True)
    except BaseException as exc:
        dump('failure.json',dict(time=utc(),error=repr(exc),checkpoints=len(SCORES),history_rows=len(HISTORY)))
        raise
    finally:
        after=reports()
        dump('report_hashes_after.json',after)
        dump('report_preservation.json',dict(unchanged=before==after,files=len(before)))
        assert before==after,'Report bytes changed concurrently'
        dump('artifact_hashes.json',{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='artifact_hashes.json'})
        print('RUN_DIRECTORY',OUT,flush=True)

if __name__=='__main__':
    main()
