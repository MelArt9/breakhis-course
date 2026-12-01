"""Final locked image-first analysis. No training; CPU IG and authorized CUDA replay.

Numeric/image routines copied and adapted from scripts/final_robustness.py and
.install-temp/build_final_explanations.py; old sources are never modified.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, json, sys, hashlib, platform, shutil
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter, __version__ as pillow_version
import torch, torchvision
from torch import nn
from torchvision.models import convnext_tiny, swin_t
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/final_image_analysis'
ZIP = ROOT / 'data/raw/breakhis-400x.zip'
FOLDS = tuple(f'fold_{i}' for i in range(1,6))
FAMILIES = ('CNN','ConvNeXt','Swin')
VARIANTS = {'CNN':'CNN','ConvNeXt':'ConvNeXt_B','Swin':'Swin_B'}
SIDE, BATCH, NOISE_SEED, ATOL = 160, 32, 42, 1e-6
SCENARIOS = [('clean', None, 'Clean'), ('noise',15,'Шум σ=15'), ('noise',35,'Шум σ=35'),
 ('bright',1.2,'Ярче ×1,20'), ('bright',1.45,'Ярче ×1,45'), ('dark',.8,'Темнее ×0,80'),
 ('dark',.55,'Темнее ×0,55'), ('contrast',.8,'Контраст ×0,80'), ('contrast',.5,'Контраст ×0,50'),
 ('jpeg',50,'JPEG Q=50'), ('jpeg',20,'JPEG Q=20')]
MEAN=np.array([.485,.456,.406],np.float32)
STD=np.array([.229,.224,.225],np.float32)
OUTCOME={(0,0):'TN',(0,1):'FP',(1,0):'FN',(1,1):'TP'}

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def read_json(path): return json.loads(Path(path).read_text(encoding='utf8'))
def dump(path,obj): Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def variant(family): return VARIANTS[family]

class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        channels=[3,32,64,128,256]
        self.blocks=nn.Sequential(*[nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True),nn.MaxPool2d(2)) for a,b in zip(channels,channels[1:])])
        self.gap,self.dropout,self.linear=nn.AdaptiveAvgPool2d(1),nn.Dropout(.25),nn.Linear(256,2)
    def forward(self,x): return self.linear(self.dropout(self.gap(self.blocks(x)).flatten(1)))

def locked(run):
    run=Path(run).resolve()
    assert run.parent==(ROOT/'artifacts/final_image_protocol').resolve()
    cfg=read_json(run/'config_locked.json'); lock=read_json(run/'frozen_selections.json')
    assert cfg['folds']==list(FOLDS) and cfg['side']==SIDE and cfg['batch_size']==BATCH and cfg['threshold']==.5
    np.testing.assert_array_equal(np.array(cfg['normalization']['mean'],np.float32),MEAN)
    np.testing.assert_array_equal(np.array(cfg['normalization']['std'],np.float32),STD)
    for key,name in [('config_sha256','config_locked.json'),('winner_sha256','validation_family_winner.json'),('selected_scores_sha256','selected_scores.csv'),('history_sha256','history.csv')]:
        assert digest(run/name)==lock[key],name
    winner=read_json(run/'validation_family_winner.json')
    assert winner['test_reads']==0 and winner['family'] in FAMILIES
    assert digest(run/'manifest.csv')==cfg['manifest_sha256']
    assert digest(ZIP)==cfg['archive_sha256']
    manifest=pd.read_csv(run/'manifest.csv',dtype={'group_id':str})
    assert len(manifest)==1670 and manifest.group_id.nunique()==70 and manifest.archive_path.is_unique
    assert manifest[list(FOLDS)].eq('test').sum(axis=1).eq(1).all()
    assert manifest.groupby('group_id').label.nunique().eq(1).all()
    refs={(r['fold'],r['family']):r for r in lock['selections'] if r['phase'] in ('cnn','partial')}
    assert len(refs)==15 and lock['count']==25
    for ref in lock['selections']: assert digest(run/ref['checkpoint'])==ref['checkpoint_sha256']
    means={family:float(np.mean([refs[fold,family]['image_f1'] for fold in FOLDS])) for family in FAMILIES}
    assert sorted(means,key=lambda n:(-means[n],n))[0]==winner['family']
    for family in FAMILIES: assert abs(means[family]-winner['means'][family])<1e-12
    frames=[]
    for family in FAMILIES:
        t=pd.read_csv(run/f'{variant(family)}_oof_images.csv',dtype={'group_id':str})
        assert len(t)==1670 and t.archive_path.is_unique
        t['family']=family; t['prediction']=t.p_malignant.ge(.5).astype(int)
        expected=manifest[['archive_path','group_id','label',*FOLDS]].merge(t,on=['archive_path','group_id'],validate='one_to_one')
        assert expected.target.eq(expected.label.eq('malignant').astype(int)).all()
        assert all(expected.loc[expected.fold.eq(f),f].eq('test').all() for f in FOLDS)
        frames.append(t)
    return run,cfg,lock,winner,manifest,refs,pd.concat(frames,ignore_index=True)

def load_model(run,refs,fold,family,device):
    ref=refs[fold,family]
    assert digest(run/ref['checkpoint'])==ref['checkpoint_sha256']
    with torch.random.fork_rng(devices=[]):
        if family=='CNN': model=BaselineCNN()
        elif family=='ConvNeXt':
            model=convnext_tiny(weights=None); model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
        else:
            model=swin_t(weights=None); model.head=nn.Linear(model.head.in_features,2)
    saved=torch.load(run/ref['checkpoint'],map_location='cpu',weights_only=True)
    assert saved['metrics']['epoch']==ref['epoch'] and saved['metrics']['fold']==fold and saved['metrics']['family']==family
    model.load_state_dict(saved['model_state'],strict=True)
    return model.to(device=device,memory_format=torch.channels_last).eval().requires_grad_(False)

def corruptions(rgb,member,scenarios=SCENARIOS):
    noise=None
    for kind,amount,label in scenarios:
        if kind=='clean': image=rgb
        elif kind=='jpeg':
            with BytesIO() as encoded:
                rgb.save(encoded,format='JPEG',quality=amount,subsampling=2); encoded.seek(0)
                with Image.open(encoded,formats=['JPEG']) as decoded: image=decoded.convert('RGB')
        elif kind=='noise':
            if noise is None:
                seed=int.from_bytes(hashlib.sha256(f'{NOISE_SEED}:{member}'.encode()).digest()[:8],'little')
                noise=np.random.Generator(np.random.PCG64(seed)).standard_normal((rgb.height,rgb.width,3),dtype=np.float32)
            image=Image.fromarray(np.rint(np.clip(np.asarray(rgb)+amount*noise,0,255)).astype(np.uint8))
        else:
            assert kind in ('bright','dark','contrast')
            levels=np.arange(256,dtype=np.float32); center=127.5 if kind=='contrast' else 0
            lookup=np.rint(np.clip(center+amount*(levels-center),0,255)).astype(np.uint8).tolist()
            image=rgb.point(lookup*3)
        yield label,image

def prepare_image(raw,member,scenarios):
    with Image.open(BytesIO(raw),formats=['PNG']) as src: rgb=src.convert('RGB')
    images=[]
    for _,image in corruptions(rgb,member,scenarios):
        smaller=ImageOps.contain(image,(SIDE,SIDE),Image.Resampling.BILINEAR)
        canvas=Image.new('RGB',(SIDE,SIDE),(128,128,128))
        canvas.paste(smaller,((SIDE-smaller.width)//2,(SIDE-smaller.height)//2))
        images.append(np.asarray(canvas,dtype=np.uint8))
    return np.stack(images)

def aggregate_groups(images):
    grouped=images.groupby(['scenario','fold','group_id'],sort=False)
    assert grouped.target.nunique().eq(1).all()
    t=grouped.agg(target=('target','first'),p_malignant=('p_malignant','mean'),n_images=('target','size')).reset_index()
    t['prediction']=t.p_malignant.ge(.5).astype(int)
    assert t.n_images.sum()==len(images)
    return t

@contextmanager
def cuda_protocol():
    assert torch.cuda.is_available()
    previous=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),torch.backends.cudnn.benchmark)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    try: yield
    finally:
        torch.use_deterministic_algorithms(previous[0],warn_only=previous[1]); torch.backends.cudnn.benchmark=previous[2]

def infer_conditions(run,refs,family,tables,scenarios,expected_hashes):
    results=[]
    with cuda_protocol(),torch.no_grad(),ZipFile(ZIP) as archive,ThreadPoolExecutor(max_workers=6) as pool:
        for fold,table in tables.items():
            model=load_model(run,refs,fold,family,'cuda'); probs=[]
            for offset in range(0,len(table),BATCH):
                paths=table.archive_path.iloc[offset:offset+BATCH].tolist(); raw=[archive.read(p) for p in paths]
                assert all(hashlib.sha256(b).hexdigest()==expected_hashes[p] for p,b in zip(paths,raw))
                pixels=np.stack(list(pool.map(prepare_image,raw,paths,[scenarios]*len(paths))))
                by_scenario=[]
                for j in range(len(scenarios)):
                    norm=(pixels[:,j].astype(np.float32)/255-MEAN)/STD
                    x=torch.from_numpy(np.ascontiguousarray(norm.transpose(0,3,1,2))).to('cuda',memory_format=torch.channels_last)
                    with torch.amp.autocast('cuda',dtype=torch.float16): logits=model(x)
                    by_scenario.append(logits.float().softmax(1)[:,1].cpu().numpy())
                probs.append(np.stack(by_scenario,axis=1))
            del model
            probs=np.concatenate(probs)
            for j,(_,_,label) in enumerate(scenarios): results.append(table.assign(scenario=label,p_malignant=probs[:,j],prediction=(probs[:,j]>=.5).astype(int)))
            print(f'Robustness {family} {fold}: {len(table)} images / {len(scenarios)} conditions',flush=True)
    return pd.concat(results,ignore_index=True)

def metric_table(images,groups):
    rows=[]
    for unit,table in [('images',images),('groups',groups)]:
        for scope,by in [('OOF',['scenario']),('fold',['scenario','fold'])]:
            for key,t in table.groupby(by,sort=False):
                name,fold=key if scope=='fold' else (key[0],'all')
                y,pred,p=t.target,t.prediction,t.p_malignant
                tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
                rows.append(dict(unit=unit,scenario=name,fold=fold,n=len(t),macro_f1=f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),accuracy=(tn+tp)/len(t),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),roc_auc=roc_auc_score(y,p),tn=tn,fp=fp,fn=fn,tp=tp))
    result=pd.DataFrame(rows); clean=result[result.scenario.eq('Clean')].set_index(['unit','fold']).macro_f1
    result['delta_macro_f1_pp']=100*(result.macro_f1-result.set_index(['unit','fold']).index.map(clean))
    return result

def robustness(data):
    run,cfg,lock,winner,manifest,refs,oof=data; family=winner['family']
    tables={f:manifest.loc[manifest[f].eq('test'),['archive_path','group_id','label']].reset_index(drop=True).assign(fold=f,target=lambda t:t.label.eq('malignant').astype(int)).drop(columns='label') for f in FOLDS}
    hashes=manifest.set_index('archive_path').file_sha256.to_dict()
    clean=infer_conditions(run,refs,family,tables,SCENARIOS[:1],hashes); cg=aggregate_groups(clean); audits=[]
    for t,level,key in [(clean,'images','archive_path'),(cg,'groups','group_id')]:
        ref=pd.read_csv(run/f'{variant(family)}_oof_{level}.csv',dtype={'group_id':str}).set_index([key,'fold']).sort_index()
        actual=t.set_index([key,'fold']).sort_index(); assert actual.index.equals(ref.index)
        ref['prediction']=ref.p_malignant.ge(.5).astype(int)
        cols=['target','prediction']+(['group_id'] if level=='images' else ['n_images'])
        np.testing.assert_array_equal(actual[cols],ref[cols]); np.testing.assert_allclose(actual.p_malignant,ref.p_malignant,atol=ATOL,rtol=0)
        audits.append(dict(unit=level,n=len(actual),max_abs_probability_error=float(abs(actual.p_malignant-ref.p_malignant).max()),atol=ATOL,prediction_mismatches=0))
    pd.DataFrame(audits).to_csv(OUT/'clean_replay_audit.csv',index=False)
    images=pd.concat([clean,infer_conditions(run,refs,family,tables,SCENARIOS[1:],hashes)],ignore_index=True); groups=aggregate_groups(images)
    for frame,key,n in [(images,'archive_path',len(manifest)),(groups,'group_id',manifest.group_id.nunique())]:
        assert len(frame)==n*len(SCENARIOS) and frame.groupby('scenario')[key].nunique().eq(n).all()
        assert frame.p_malignant.between(0,1).all()
    images.to_csv(OUT/'robustness_images.csv',index=False); groups.to_csv(OUT/'robustness_groups.csv',index=False)
    np.savez_compressed(OUT/'robustness_predictions.npz',archive_path=images.archive_path.to_numpy(str),fold=images.fold.to_numpy(str),group_id=images.group_id.to_numpy(str),scenario=images.scenario.to_numpy(str),target=images.target.to_numpy(np.int64),prediction=images.prediction.to_numpy(np.int64),p_malignant=images.p_malignant.to_numpy(np.float64))
    scores=metric_table(images,groups); scores.to_csv(OUT/'robustness_metrics.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    for ax,unit,title in zip(axes,['images','groups'],['Кадры','Группы']):
        s=scores[scores.unit.eq(unit)&scores.fold.eq('all')].set_index('scenario').loc[[s[2] for s in SCENARIOS]]
        ax.barh(range(len(s)),s.macro_f1,color='#28658c'); ax.invert_yaxis(); ax.set_yticks(range(len(s)),s.index)
        ax.set_xlim(0,1); ax.set_xlabel('OOF macro-F1'); ax.set_title(f'{family}: {title} (n={int(s.n.iloc[0])})')
        for i,r in enumerate(s.itertuples()): ax.text(min(r.macro_f1+.012,.9),i,f'{r.macro_f1:.3f} ({r.delta_macro_f1_pp:+.1f} п.п.)',va='center',fontsize=8)
    fig.savefig(OUT/'robustness.png',dpi=160); plt.close(fig)
    dump(OUT/'robustness_complete.json',dict(winner=family,n_images=len(manifest),n_groups=int(manifest.group_id.nunique()),scenarios=len(SCENARIOS),gpu=torch.cuda.get_device_name()))

# Adaptive trapezoidal IG copied from the earlier audited explanation fragment.
def ig_score(model,points):
    z=model(points.contiguous(memory_format=torch.channels_last)); return z[:,1]-z[:,0]
def ig_gradient_sum(score,x0,dx,alphas):
    total=torch.zeros_like(x0,dtype=torch.float64); maximum=0.
    for chunk in alphas.split(8):
        points=(x0+chunk[:,None,None,None]*dx).requires_grad_()
        grad,=torch.autograd.grad(score(points).sum(),points)
        assert torch.isfinite(grad).all(); maximum=max(maximum,float(grad.abs().max()))
        total+=grad.sum(dim=0,dtype=torch.float64)
    return total,maximum

def ig_integrate(score,x,x0,delta):
    dx=x-x0; n=32
    endpoints,g_end=ig_gradient_sum(score,x0,dx,torch.tensor([0.,1.]))
    interior,g_int=ig_gradient_sum(score,x0,dx,torch.arange(1,n)/n)
    integral=(.5*endpoints+interior)/n; maximum=max(g_end,g_int)
    while True:
        coarse=(dx*integral).sum(dim=0).numpy()
        odd,g_odd=ig_gradient_sum(score,x0,dx,torch.arange(1,2*n,2)/(2*n)); n*=2
        integral=integral/2+odd/n; maximum=max(maximum,g_odd)
        fine=(dx*integral).sum(dim=0).numpy(); residual=float(fine.sum()-delta)
        change=float(np.abs(fine-coarse).sum()/max(np.abs(fine).sum(),1e-12))
        stable=abs(residual)<=.03*max(1.,abs(delta)) and change<=.10
        if stable or n>=1024:
            assert maximum>0 and np.isfinite(fine).all() and np.abs(fine).sum()>0
            return fine,n,residual,change,maximum,stable

def select_cases(oof,manifest):
    pool=oof.pivot(index=['archive_path','fold','group_id','target'],columns='family',values='p_malignant').reset_index()
    pool['votes']=pool[list(FAMILIES)].ge(.5).sum(axis=1); pool['spread']=pool[list(FAMILIES)].max(axis=1)-pool[list(FAMILIES)].min(axis=1)
    pool['mean_p']=pool[list(FAMILIES)].mean(axis=1); cases=[]; used=set()
    # First choose stable true negatives/positives by median consensus probability.
    for target,case in [(0,'TN'),(1,'TP')]:
        options=pool[pool.target.eq(target)&pool.votes.eq(3*target)].sort_values(['mean_p','archive_path'])
        exception=''
        if options.empty:
            options=pool[pool.target.eq(target)].sort_values(['mean_p','archive_path']); exception='Нет общего правильного класса: метка относится к доступным моделям, см. outcome.'
        r=options.iloc[(len(options)-1)//2].to_dict(); r.update(case=case,eligible=len(options),selection_exception=exception)
        cases.append(r); used.add(r['archive_path'])
    # FP/FN prefer broad error coverage across models; ties use path only, never tune model/test settings.
    covered=set()
    for target,case in [(0,'FP'),(1,'FN')]:
        options=pool[pool.target.eq(target)&~pool.archive_path.isin(used)].copy()
        counts=options[list(FAMILIES)].ge(.5).sum(axis=1); options['errors']=counts if target==0 else 3-counts
        options=options[options.errors.gt(0)]
        if options.empty:
            options=pool[pool.target.eq(target)&~pool.archive_path.isin(used)].copy(); options['errors']=0
        options['new_errors']=[sum((f,case) not in covered and (r[f]>=.5)!=(target==1) for f in FAMILIES) for _,r in options.iterrows()]
        options=options.sort_values(['new_errors','errors','archive_path'],ascending=[False,False,True])
        r=options.iloc[0].to_dict(); n=int(r['errors']); r.update(case=case,eligible=len(options),selection_exception='' if n==3 else f'Общего {case} нет/не выбран: {n}/3 моделей имеют {case}; индивидуальные исходы подписаны.')
        cases.append(r); used.add(r['archive_path'])
        covered.update((f,case) for f in FAMILIES if (r[f]>=.5)!=(target==1))
    options=pool[~pool.archive_path.isin(used)&pool.votes.between(1,2)].copy()
    exception=''
    if options.empty:
        options=pool[~pool.archive_path.isin(used)].copy(); exception='Нет расхождения классов; показан максимальный разброс вероятностей.'
    options['new_errors']=[sum((f,OUTCOME[int(r.target),int(r[f]>=.5)]) not in covered and (r[f]>=.5)!=(r.target==1) for f in FAMILIES) for _,r in options.iterrows()]
    options=options.sort_values(['new_errors','spread','archive_path'],ascending=[False,False,True]); r=options.iloc[0].to_dict()
    r.update(case='D',eligible=len(options),selection_exception=exception); cases.append(r)
    selected=pd.DataFrame(cases); assert len(selected)==5 and selected.archive_path.is_unique
    selected=selected.merge(manifest[['archive_path','subtype']],on='archive_path',validate='one_to_one')
    selected.to_csv(OUT/'ig_cases.csv',index=False)
    coverage=[]
    for family in FAMILIES:
        for outcome in ['FP','FN']:
            y=0 if outcome=='FP' else 1
            avail=oof[oof.family.eq(family)&oof.target.eq(y)&oof.prediction.ne(y)]
            shown=selected[(selected.target.eq(y))&(selected[family].ge(.5).astype(int).ne(y))]
            coverage.append(dict(family=family,outcome=outcome,available=len(avail),selected=len(shown),exception='' if len(shown) else ('Нет ошибок этого типа в OOF' if avail.empty else 'Не покрыто лимитом пяти общих кадров; не скрытая ошибка, см. OOF')))
    pd.DataFrame(coverage).to_csv(OUT/'ig_error_coverage.csv',index=False)
    return selected

def ig_prepare(raw):
    with Image.open(BytesIO(raw),formats=['PNG']) as src: small=ImageOps.contain(src.convert('RGB'),(SIDE,SIDE),Image.Resampling.BILINEAR)
    left,top=(SIDE-small.width)//2,(SIDE-small.height)//2
    rgb=Image.new('RGB',(SIDE,SIDE),(128,128,128)); baseline=rgb.copy()
    rgb.paste(small,(left,top)); baseline.paste(small.filter(ImageFilter.GaussianBlur(10)),(left,top))
    mask=np.zeros((SIDE,SIDE),bool); mask[top:top+small.height,left:left+small.width]=True
    return np.array(rgb),np.array(baseline),mask

def tensor(rgb): return torch.from_numpy(np.ascontiguousarray(((rgb.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1)))

def explanations(data):
    run,cfg,lock,winner,manifest,refs,oof=data
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    test=torch.arange(12,dtype=torch.float32).reshape(3,2,2)/4; exact=(3*test).sum(0).numpy()
    linear=ig_integrate(lambda z:3*z.flatten(1).sum(1),test,torch.zeros_like(test),float(exact.sum()))
    np.testing.assert_allclose(linear[0],exact,rtol=0,atol=1e-12); assert linear[-1]
    cases=select_cases(oof,manifest); inputs={}; maps=[]; records=[]
    with ZipFile(ZIP) as archive:
        for r in cases.itertuples():
            raw=archive.read(r.archive_path); assert hashlib.sha256(raw).hexdigest()==manifest.set_index('archive_path').loc[r.archive_path,'file_sha256']
            inputs[r.case]=ig_prepare(raw)
    for fold,part in cases.groupby('fold',sort=True):
        for family in FAMILIES:
            model=load_model(run,refs,fold,family,'cpu')
            for r in part.itertuples():
                rgb,baseline,mask=inputs[r.case]; x,x0=tensor(rgb),tensor(baseline)
                with torch.no_grad(): s0,s1=ig_score(model,torch.stack([x0,x])).tolist()
                p_cpu=float(torch.sigmoid(torch.tensor(s1))); p_oof=float(getattr(r,family)); pred=int(p_oof>=.5)
                assert abs(p_cpu-p_oof)<=.01,(r.case,family,p_cpu,p_oof)
                heat,n,residual,change,g_max,stable=ig_integrate(lambda z:ig_score(model,z),x,x0,s1-s0)
                assert np.count_nonzero(heat[~mask])==0
                maps.append(heat); ref=refs[fold,family]
                records.append(dict(case=r.case,family=family,archive_path=r.archive_path,fold=fold,group_id=r.group_id,target=int(r.target),prediction=pred,outcome=OUTCOME[int(r.target),pred],p_oof=p_oof,p_cpu=p_cpu,class_replay_match=(p_cpu>=.5)==bool(pred),s_image=s1,s_baseline=s0,score_delta=s1-s0,ig_sum=float(heat.sum()),completeness_residual=residual,relative_map_l1=change,n_intervals=n,max_abs_input_gradient=g_max,converged=stable,map_p99_abs=float(np.percentile(abs(heat[mask]),99)),checkpoint=ref['checkpoint'],checkpoint_sha256=ref['checkpoint_sha256']))
                pd.DataFrame(records).to_csv(OUT/'ig_diagnostics.csv',index=False)
                print(f'IG {r.case} {family} {fold}: n={n}, stable={stable}, residual={residual:.5g}, L1={change:.4g}',flush=True)
            del model
    diag=pd.DataFrame(records); assert len(diag)==15
    np.savez_compressed(OUT/'ig_maps.npz',signed_maps=np.stack(maps),map_cases=diag.case.to_numpy(str),map_families=diag.family.to_numpy(str),input_cases=cases.case.to_numpy(str),rgb=np.stack([inputs[c][0] for c in cases.case]),baseline=np.stack([inputs[c][1] for c in cases.case]),image_mask=np.stack([inputs[c][2] for c in cases.case]))
    for index,r in enumerate(cases.itertuples(),1):
        rgb,baseline,mask=inputs[r.case]; fig,axes=plt.subplots(1,5,figsize=(14,4),layout='constrained')
        for ax,img,title in zip(axes[:2],[rgb,baseline],['Кадр','Размытая опора']): ax.imshow(img); ax.set_title(title); ax.axis('off')
        for ax,family in zip(axes[2:],FAMILIES):
            i=diag.index[(diag.case.eq(r.case))&diag.family.eq(family)][0]; d=diag.loc[i]; scale=d.map_p99_abs
            ax.imshow(np.ma.masked_where(~mask,maps[i]),cmap='RdBu_r',vmin=-scale,vmax=scale)
            ax.set_title(f'{family}: {d.outcome}\np(злок.)={d.p_oof:.4f}'+(' *' if not d.converged else ''),fontsize=10)
            ax.set_xlabel(f'Шкала ±{scale:.2e}'); ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f'{r.case} · истина={int(r.target)} · {r.fold}\nСиний: уменьшает z₁−z₀; красный: увеличивает. Шкала каждой карты своя.',fontsize=12)
        fig.savefig(OUT/f'ig_{index:02d}_{r.case}.png',dpi=155); plt.close(fig)
    dump(OUT/'ig_complete.json',dict(maps=15,cases=5,converged=int(diag.converged.sum()),class_matches=int(diag.class_replay_match.sum()),max_cpu_oof_probability_difference=float(abs(diag.p_cpu-diag.p_oof).max())))

def provenance(data):
    run,cfg,lock,winner,manifest,refs,oof=data
    OUT.mkdir(parents=True,exist_ok=True)
    names=['config_locked.json','frozen_selections.json','validation_family_winner.json','manifest.csv']+[f'{variant(f)}_oof_{level}.csv' for f in FAMILIES for level in ['images','groups']]
    dump(OUT/'provenance.json',dict(run=str(run.relative_to(ROOT)),source_files={name:digest(run/name) for name in names},checkpoints=list(refs.values()),script_sha256=digest(Path(__file__)),adapted_sources={name:digest(ROOT/name) for name in ['scripts/final_robustness.py','.install-temp/build_final_explanations.py']},torch=str(torch.__version__),torchvision=str(torchvision.__version__),numpy=np.__version__,pillow=pillow_version,python=platform.python_version(),archive_sha256=digest(ZIP)))
    dump(OUT/'config.json',dict(run=str(run.relative_to(ROOT)),winner=winner,expected_images=len(manifest),expected_groups=int(manifest.group_id.nunique()),scenarios=SCENARIOS,noise_seed=NOISE_SEED,noise_rng='PCG64 seeded per archive path by SHA256; same draw for both levels',corruption_stage='native RGB uint8 before resize',jpeg_subsampling='4:2:0',contrast_pivot=127.5,clip=[0,255],rounding='nearest ties to even',resize='PIL bilinear contain160 + gray128',normalization_mean=MEAN.tolist(),normalization_std=STD.tolist(),threshold=.5,group_score='mean image probability',gpu_protocol='FP32 parameters/inputs; AMP float16; channels_last; deterministic; batch32',clean_atol=ATOL,clean_rtol=0,ig=dict(device='CPU',dtype='float32',target='malignant_logit - benign_logit',baseline='Gaussian radius10px on resized content; unchanged padding',quadrature='adaptive nested trapezoids32->64->...->1024',relative_map_l1_tolerance=.10,completeness_tolerance='.03 * max(1,abs(score_delta))',selection='OOF-only deterministic median consensus TN/TP; maximize uncovered model FP/FN coverage then error count/path; disagreement new errors/spread/path; explicit exceptions',visual_scale='individual symmetric99th percentile absolute signed pixel map',causal_claim=False)))
    shutil.copyfile(Path(__file__),OUT/'analysis_script.py')

def notebook_and_method(data):
    import nbformat as n
    from nbclient import NotebookClient
    run,cfg,lock,winner,manifest,refs,oof=data
    images=pd.read_csv(OUT/'robustness_images.csv',dtype={'group_id':str})
    np.savez_compressed(OUT/'robustness_predictions.npz',archive_path=images.archive_path.to_numpy(str),fold=images.fold.to_numpy(str),group_id=images.group_id.to_numpy(str),scenario=images.scenario.to_numpy(str),target=images.target.to_numpy(np.int64),prediction=images.prediction.to_numpy(np.int64),p_malignant=images.p_malignant.to_numpy(np.float64))
    method=f'''# Финальный разбор замороженного image-first запуска

Источник: `{run.relative_to(ROOT).as_posix()}`. В замороженном manifest {len(manifest)} кадров и {manifest.group_id.nunique()} групп. Семейство для устойчивости: {winner['family']}, выбрано по среднему validation image macro-F1 пяти фолдов до первого test-декодирования. Все веса проверены SHA-256, обучение и настройка по результатам этого разбора отсутствуют. Основное сравнение использует CNN и финальные B каждой семьи; выбор одного checkpoint каждой семьи для submission выполняется отдельно по validation и не меняет OOF.

Устойчивость: каждый кадр оценивается только весами своего test-фолда. Чистый CUDA AMP float16/channels-last replay проверяется против сохранённых image/group OOF с абсолютным допуском 1e-6, без относительного допуска; классы должны совпасть. Групповой score — среднее вероятностей кадров, порог 0,5. На исходном RGB до resize применяются шум σ15/35, яркость ×1,2/1,45, затемнение ×0,8/0,55, контраст ×0,8/0,5 вокруг127,5 и JPEG Q50/20 (4:2:0). Шум PCG64 детерминирован SHA256(seed42:path), одинаковые реализации для двух уровней. Значения ограничиваются0..255 и округляются ties-to-even. Все1670 кадров участвуют в каждом условии. Macro-F1, accuracy, sensitivity, specificity и AUC сохраняются для pooled OOF и каждого фолда. Δmacro-F1 выражена в процентных пунктах относительно clean.

IG: ровно пять общих кадров для трёх моделей; правильные TN/TP выбираются по медианной вероятности среди согласных моделей. FP/FN и расхождение выбираются детерминированно по сохранённым OOF с приоритетом покрытия доступных ошибок каждой модели. Индивидуальные FP/FN могут не совпадать у моделей: таблицы cases/error_coverage и подписи показывают исключения. Этот отбор иллюстративен и не оценивает частоту ошибок. Используются точные fold checkpoint CNN/B; CPU float32 eval без изменения параметров. Общая цель s=z_malignant−z_benign. Опора — Gaussian blur radius10 на уменьшенном содержимом; серые поля128 неизменны. Метод трапеций32→64→…→1024 проверяет полноту (остаток≤0,03max(1,|Δs|)) и L1 изменение карты≤10%; недостигнутые допуски явно помечены. Линейный аналитический тест, конечность/ненулевые градиенты и нулевой вклад полей проверены. Суммирование RGB сохраняет знак. Синий уменьшает цель, красный увеличивает; каждая карта имеет свою симметричную шкалу ±q99(|IG|), крайние значения насыщаются. Цвета разных карт не сравниваются по абсолютной силе. CPU/OOF вероятности сверяются с допуском0,01; несовпадение класса явно сохраняется.

Предыдущие эксперименты уже использовали test проекта: это повторный аудируемый запуск, а не проспективный holdout. Один seed, только400×; SD фолдов описателен, фолды зависимы. Corruption не моделирует доказанную клиническую смену домена. IG зависит от опоры, не доказывает причинность, локализацию опухоли или диагностическую пригодность.
'''
    (OUT/'method_ru.md').write_text(method,encoding='utf8')
    scores=pd.read_csv(OUT/'robustness_metrics.csv'); diag=pd.read_csv(OUT/'ig_diagnostics.csv')
    pooled=scores[scores.fold.eq('all')]
    clean=pooled[pooled.scenario.eq('Clean')].set_index('unit')
    worst=pooled[pooled.unit.eq('images')].sort_values('macro_f1').iloc[0]
    findings=f'''## Полученные результаты

Чистый pooled OOF macro-F1: кадры {clean.loc['images','macro_f1']:.4f}, группы {clean.loc['groups','macro_f1']:.4f}. Наибольшее снижение image macro-F1 в проверенном фиксированном наборе: {worst.scenario}, {worst.macro_f1:.4f} ({worst.delta_macro_f1_pp:+.2f} п.п.). Это сравнение описывает только заданные воздействия; улучшение отдельных метрик при JPEG не является основанием менять preprocessing после теста.

Все {int(diag.converged.sum())}/15 карт прошли численные допуски, {int(diag.class_replay_match.sum())}/15 классов CPU совпали с сохранёнными OOF; максимум |pCPU−pOOF|={abs(diag.p_cpu-diag.p_oof).max():.6f}. Ниже показаны исходы и исключения каждого кадра.''' 
    (OUT/'results_ru.md').write_text(findings,encoding='utf8')
    cells=[n.v4.new_markdown_cell(method+'\n'+findings),n.v4.new_code_cell("from pathlib import Path\nimport json, numpy as np, pandas as pd, matplotlib.pyplot as plt\nROOT=Path.cwd()\nassert (ROOT/'artifacts/final_image_analysis').is_dir()\nA=ROOT/'artifacts/final_image_analysis'\nconfig=json.loads((A/'config.json').read_text(encoding='utf8'))\nprint('Frozen run:',config['run']); print('Images/groups:',config['expected_images'],config['expected_groups'])"),n.v4.new_markdown_cell('## Чистый replay и устойчивость'),n.v4.new_code_cell("audit=pd.read_csv(A/'clean_replay_audit.csv')\nassert audit.prediction_mismatches.eq(0).all() and audit.max_abs_probability_error.le(1e-6).all()\ndisplay(audit)\nscores=pd.read_csv(A/'robustness_metrics.csv')\ndisplay(scores[scores.fold.eq('all')].round(4))\nfrom IPython.display import Image,display\ndisplay(Image(filename=str(A/'robustness.png')))"),n.v4.new_markdown_cell('## Пять кадров и знаковые IG'),n.v4.new_code_cell("cases=pd.read_csv(A/'ig_cases.csv').fillna('')\ndisplay(cases[['case','fold','group_id','target','selection_exception']])\ndisplay(pd.read_csv(A/'ig_error_coverage.csv').fillna(''))\nd=pd.read_csv(A/'ig_diagnostics.csv')\nassert len(d)==15 and d.p_cpu.sub(d.p_oof).abs().le(.01).all()\ndisplay(d[['case','family','outcome','p_oof','p_cpu','class_replay_match','n_intervals','completeness_residual','relative_map_l1','converged']].round(5))\nfor p in sorted(A.glob('ig_[0-9][0-9]_*.png')): display(Image(filename=str(p)))"),n.v4.new_markdown_cell('## Сохранённые проверки'),n.v4.new_code_cell("maps=np.load(A/'ig_maps.npz',allow_pickle=False)\nassert maps['signed_maps'].shape==(15,160,160)\nassert np.isfinite(maps['signed_maps']).all()\nprint('IG:',json.loads((A/'ig_complete.json').read_text()))\nprint('Robustness:',json.loads((A/'robustness_complete.json').read_text()))\nprint('Ограничения сходимости/классов приведены явно; эти карты не являются причинным объяснением.')")]
    cells.insert(4,n.v4.new_code_cell("# Перестроение графика из численных CSV, без скрытого состояния.\nfig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')\nfor ax,unit in zip(axes,['images','groups']):\n    s=scores[scores.unit.eq(unit)&scores.fold.eq('all')]\n    ax.barh(s.scenario,s.macro_f1,color='#28658c'); ax.invert_yaxis(); ax.set_xlim(0,1)\n    ax.set_xlabel('OOF macro-F1'); ax.set_title(unit+' · '+config['winner']['family'])\nplt.show()"))
    cells.insert(7,n.v4.new_code_cell("# Восстановление знаковых IG из NPZ; шкалы каждой карты индивидуальны.\nz=np.load(A/'ig_maps.npz',allow_pickle=False)\nfig,axes=plt.subplots(5,3,figsize=(10,15),layout='constrained')\nfor row,case in enumerate(z['input_cases']):\n    for col,family in enumerate(['CNN','ConvNeXt','Swin']):\n        j=np.flatnonzero((z['map_cases']==case)&(z['map_families']==family))[0]\n        k=np.flatnonzero(z['input_cases']==case)[0]\n        m=z['signed_maps'][j]; mask=z['image_mask'][k]; scale=np.percentile(abs(m[mask]),99)\n        ax=axes[row,col]; ax.imshow(np.ma.masked_where(~mask,m),cmap='RdBu_r',vmin=-scale,vmax=scale)\n        ax.set_title(str(case)+' / '+family+' ±'+format(scale,'.2e')); ax.axis('off')\nplt.show()"))
    nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'breakhis-cuda','display_name':'Python 3.13 (BreaKHis CUDA)','language':'python'}})
    n.validate(nb)
    NotebookClient(nb,kernel_name='breakhis-cuda',timeout=300,resources={'metadata':{'path':str(ROOT)}}).execute()
    n.validate(nb); target=ROOT/'.install-temp/final_image_analysis.ipynb'; n.write(nb,target)
    import base64
    rendered=[o['data']['image/png'] for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[]) if 'image/png' in o.get('data',{})]
    if rendered: (OUT/'notebook_last_plot.png').write_bytes(base64.b64decode(rendered[-1]))
    shutil.copyfile(target,OUT/'final_image_analysis.ipynb')
    print('Executed notebook:',target,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--mode',choices=['ig','robustness','finalize','all'],required=True)
    parser.add_argument('--gpu-released',action='store_true',help='Explicit signal from parent: final GPU training/evaluation ended')
    args=parser.parse_args(); data=locked(args.run); provenance(data)
    if args.mode in ('ig','all'): explanations(data)
    if args.mode in ('robustness','all'):
        assert args.gpu_released,'Parent GPU release required'
        assert (data[0]/'completion.json').exists(),'Final run completion required'
        robustness(data)
    if args.mode in ('finalize','all'):
        assert all((OUT/name).exists() for name in ['ig_complete.json','robustness_complete.json'])
        notebook_and_method(data)
    dump(OUT/'artifact_hashes.json',{p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='artifact_hashes.json'})

if __name__=='__main__': main()
