import argparse,json,random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from gpu_runtime import Precision, floats, require_device
from torch.utils.data import DataLoader
from model import RFGAN
from losses import losses
from data import manifest,disjoint,SegData
from metrics import Confusion


def checkpoint(path):
    try:return torch.load(path,map_location='cpu',weights_only=False)
    except TypeError:return torch.load(path,map_location='cpu')

@torch.no_grad()
def evaluate(net,records,size,classes,device):
    net.eval();scores=Confusion(classes)
    for x,y in DataLoader(SegData(records,size,classes),batch_size=1):
        pred=net(x.to(device))['logits'].argmax(1).cpu().numpy()
        scores.update(y.numpy(),pred)
    return scores.compute()


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='task',required=True)
    t=sub.add_parser('train')
    for arg in ('train','val','output'):t.add_argument('--'+arg,required=True)
    t.add_argument('--epochs',type=int,default=1000);t.add_argument('--batch-size',type=int,default=16)
    t.add_argument('--lr',type=float,default=.005);t.add_argument('--seed',type=int,default=42)
    t.add_argument('--resume')
    t.add_argument('--precision',choices=['fp32','fp16','bf16'],default='fp32')
    e=sub.add_parser('evaluate');e.add_argument('--manifest',required=True)
    q=sub.add_parser('predict');q.add_argument('--image',required=True)
    for command in (e,q):command.add_argument('--checkpoint',required=True);command.add_argument('--output',required=True)
    for command in (t,e,q):
        command.add_argument('--classes',type=int,required=True);command.add_argument('--size',type=int,default=256)
        command.add_argument('--channels',type=int,default=32);command.add_argument('--device',default='cpu')
    a=p.parse_args()
    if a.classes<2 or a.channels<4 or a.channels%4 or a.size<16:raise ValueError('classes>=2, channels multiple of 4, size>=16 required')
    torch.set_num_threads(min(torch.get_num_threads(),4))
    a.device=str(require_device(a.device))
    if a.task=='train':
        random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
    precision=Precision(a.device,getattr(a,'precision','fp32'))
    net=RFGAN(a.classes,a.channels).to(a.device)
    if a.task=='train':
        if min(a.epochs,a.batch_size,a.lr)<=0:raise ValueError('Invalid positive training argument')
        random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
        train,val=manifest(a.train),manifest(a.val);disjoint(train,val)
        out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
        opt=torch.optim.SGD(net.parameters(),lr=a.lr,momentum=.9,weight_decay=.0001)
        start=0;best=-1;config={'classes':a.classes,'size':a.size,'channels':a.channels,'lr':a.lr,'batch_size':a.batch_size,'seed':a.seed}
        if a.resume:
            saved=checkpoint(a.resume)
            if saved['config']!=config or saved['train']!=train or saved['val']!=val:raise ValueError('Resume data or config changed')
            net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);start=saved['epoch'];best=saved['best'];torch.set_rng_state(saved['rng'].cpu());precision.restore(saved)
            if torch.cuda.is_available() and saved.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng']])
        for epoch in range(start,a.epochs):
            net.train();total=0
            # Use a seeded generator so each epoch's order is reproducible on resume.
            loader=DataLoader(SegData(train,a.size,a.classes),batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed+epoch))
            for x,y in loader:
                x=x.to(a.device);y=y.to(a.device);opt.zero_grad()
                with precision.autocast():result=net(x)
                loss,parts=losses(floats(result),x,y)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                precision.backward_step(loss,opt,net.parameters(),5.);total+=float(loss.detach())
            # Poly LR; schedule length changes on resume if --epochs changes.
            metric=evaluate(net,val,a.size,a.classes,a.device)
            improved=metric['mIoU']>best;best=max(best,metric['mIoU'])
            report={'epoch':epoch+1,'train_loss_sum':total,'validation':metric}
            print(json.dumps(report));(out/'history.jsonl').open('a',encoding='utf8').write(json.dumps(report)+'\n')
            saved={'model':net.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'best':best,'config':config,'train':train,'val':val,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,**precision.state()}
            torch.save(saved,out/'last.pt')
            if improved:torch.save(saved,out/'best.pt')
    else:
        saved=checkpoint(a.checkpoint)
        if saved['config']['classes']!=a.classes or saved['config']['channels']!=a.channels or saved['config']['size']!=a.size:raise ValueError('Checkpoint architecture differs')
        net.load_state_dict(saved['model'])
        if a.task=='evaluate':
            records=manifest(a.manifest);disjoint(records,saved['train']);disjoint(records,saved['val'])
            score=evaluate(net,records,a.size,a.classes,a.device)
            out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(score,indent=2),encoding='utf8');print(json.dumps(score))
        else:
            with Image.open(a.image) as im:im=im.convert('RGB');shape=(im.height,im.width);x=np.asarray(im.resize((a.size,a.size),Image.BILINEAR),dtype=np.float32)/255
            net.eval()
            with torch.no_grad():
                result=net(torch.from_numpy(x.transpose(2,0,1).copy())[None].to(a.device));logits=torch.nn.functional.interpolate(result['logits'],size=shape,mode='bilinear',align_corners=False)
                pred=logits.argmax(1)[0].cpu().numpy().astype('uint8')
                clean=torch.nn.functional.interpolate(result['clean'],size=shape,mode='bilinear',align_corners=False)[0].permute(1,2,0).cpu().numpy()
            out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
            Image.fromarray(pred).save(out/'mask_ids.png');Image.fromarray(np.uint8(np.clip(clean*255,0,255))).save(out/'reconstruction.png')

if __name__=='__main__':main()
