"""Strict offline loading and exact final image-first validation preprocessing."""
from pathlib import Path
import json, hashlib
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import convnext_tiny, swin_t

ROOT = Path(__file__).resolve().parent

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [3, 32, 64, 128, 256]
        self.blocks = nn.Sequential(*[nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True), nn.MaxPool2d(2)) for a,b in zip(ch,ch[1:])])
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(.25)
        self.linear = nn.Linear(256,2)
    def forward(self,x):
        return self.linear(self.dropout(self.gap(self.blocks(x)).flatten(1)))

def preprocess(image):
    small = ImageOps.contain(image.convert('RGB'), (160,160), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB',(160,160),(128,128,128))
    canvas.paste(small,((160-small.width)//2,(160-small.height)//2))
    rgb = np.array(canvas,dtype=np.uint8).astype(np.float32)/255
    rgb = (rgb-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1)))

def load_model(family, device='cpu', directory=ROOT):
    directory = Path(directory)
    rows = json.loads((directory/'selected_models.json').read_text(encoding='utf8'))
    row = rows[family]
    checkpoint = directory/row['packaged_path']
    with checkpoint.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == row['checkpoint_sha256'], checkpoint
    data = torch.load(checkpoint,map_location='cpu',weights_only=True)
    if family == 'CNN':
        model = CNN()
    elif family == 'ConvNeXt':
        model = convnext_tiny(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features,2)
    elif family == 'Swin':
        model = swin_t(weights=None)
        model.head = nn.Linear(model.head.in_features,2)
    else:
        raise ValueError(family)
    model.load_state_dict(data['model_state'],strict=True)
    return model.eval().to(device=device,memory_format=torch.channels_last)

def predict_image(family, image, device='cpu', directory=ROOT):
    model = load_model(family,device,directory)
    x = preprocess(image)[None].to(device=device,memory_format=torch.channels_last)
    with torch.inference_mode():
        p = model(x).float().softmax(1)[0,1].item()
    return {'p_malignant':p,'label':int(p>=.5)}

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--image',type=Path)
    a = p.parse_args()
    im = Image.open(a.image) if a.image else Image.new('RGB',(700,460),(183,129,163))
    torch.set_num_threads(2)
    for family in ['CNN','ConvNeXt','Swin']:
        print(family,predict_image(family,im,a.device))
