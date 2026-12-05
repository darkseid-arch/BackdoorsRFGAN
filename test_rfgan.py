import torch
from model import RFGAN
from losses import losses,boundary,gradient_similarity
from metrics import Confusion

def test_forward_backward():
    torch.set_num_threads(2)
    net=RFGAN(3,channels=8,edge_size=8)
    x=torch.rand(2,3,32,32);y=torch.randint(0,3,(2,32,32))
    out=net(x);assert out['logits'].shape==(2,3,32,32)
    assert out['clean'].shape==x.shape and len(out['edges'])==4
    loss,_=losses(out,x,y);loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

def test_losses_metrics():
    x=torch.rand(1,3,16,16)
    assert gradient_similarity(x,x).abs()<1e-5
    labels=torch.zeros(1,4,4,dtype=torch.long);labels[:,2:]=1
    assert boundary(labels).sum()>0
    c=Confusion(2);c.update([0,0,1,1],[0,1,0,1]);v=c.compute()
    assert v['PA']==.5 and abs(v['mIoU']-1/3)<1e-6
