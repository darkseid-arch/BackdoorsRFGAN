import torch
from torch.nn import functional as F


def sobel(x):
    gray=x.mean(1,keepdim=True)
    k=torch.tensor([[-1.,0,1],[-2,0,2],[-1,0,1]],device=x.device,dtype=x.dtype).reshape(1,1,3,3)
    gx=F.conv2d(gray,k,padding=1);gy=F.conv2d(gray,k.transpose(2,3),padding=1)
    return torch.sqrt(gx.square()+gy.square()+1e-8)


def gradient_similarity(x,y,eps=1e-4):
    mu_x=x.mean((1,2,3));mu_y=y.mean((1,2,3))
    sx=x.flatten(1).std(1,unbiased=False);sy=y.flatten(1).std(1,unbiased=False)
    light=(2*mu_x*mu_y+eps)/(mu_x.square()+mu_y.square()+eps)
    contrast=(2*sx*sy+eps)/(sx.square()+sy.square()+eps)
    a=sobel(x).flatten(1);b=sobel(y).flatten(1)
    edge=(2*(a*b).sum(1)+eps)/(a.square().sum(1)+b.square().sum(1)+eps)
    return (1-light*contrast*edge).mean()


def boundary(labels,ignore_index=255):
    valid=labels!=ignore_index
    x=labels.masked_fill(~valid,0)
    out=torch.zeros_like(valid)
    out[:,1:,:] |= (x[:,1:,:]!=x[:,:-1,:]) & valid[:,1:,:] & valid[:,:-1,:]
    out[:,:,1:] |= (x[:,:,1:]!=x[:,:,:-1]) & valid[:,:,1:] & valid[:,:,:-1]
    return out.float()


def losses(out,image,labels,edge_weight=.1,ignore_index=255):
    clean=out['clean'];seg=F.cross_entropy(out['logits'],labels,ignore_index=ignore_index)
    l1=F.l1_loss(clean,image);grad=gradient_similarity(clean,image)
    target=boundary(labels,ignore_index).unsqueeze(1)
    edge=sum(F.binary_cross_entropy_with_logits(z,F.interpolate(target,size=z.shape[-2:],mode='nearest')) for z in out['edges'])/len(out['edges'])
    return seg+.4*l1+.6*grad+edge_weight*edge,{'seg':seg.detach(),'l1':l1.detach(),'gradient':grad.detach(),'edge':edge.detach()}

