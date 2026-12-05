import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def manifest(path):
    path=Path(path).resolve();records=json.loads(path.read_text(encoding='utf8'))
    if not isinstance(records,list) or not records:raise ValueError('Manifest must be a nonempty list')
    for record in records:
        if not record.get('group'):raise ValueError('Each item requires a geographic group')
        for key in ('image','mask'):
            record[key]=str((path.parent/record[key]).resolve())
            if not Path(record[key]).is_file():raise FileNotFoundError(record[key])
    if len(set(r['image'] for r in records))!=len(records):raise ValueError('Duplicate image paths')
    return records


def disjoint(a,b):
    for key in ('image','mask','group'):
        if set(x[key] for x in a)&set(x[key] for x in b):raise ValueError('Overlapping split: '+key)


class SegData(Dataset):
    def __init__(self,records,size,classes):self.records=records;self.size=size;self.classes=classes
    def __len__(self):return len(self.records)
    def __getitem__(self,i):
        r=self.records[i]
        with Image.open(r['image']) as im:im=im.convert('RGB');shape=(im.height,im.width);im=im.resize((self.size,self.size),Image.BILINEAR);x=np.asarray(im,dtype='float32')/255
        with Image.open(r['mask']) as label:
            m=np.asarray(label)
            if m.ndim!=2 or m.shape!=shape:raise ValueError('Mask must be an aligned single-channel class-ID image')
            if not np.logical_or(m<self.classes,m==255).all():raise ValueError('Unknown class ID')
            m=np.asarray(label.resize((self.size,self.size),Image.NEAREST),dtype='int64')
        return torch.from_numpy(x.transpose(2,0,1).copy()),torch.from_numpy(m.copy())
