import torch
from torch import nn
from torch.nn import functional as F


def conv(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(inplace=True))

class RobGF(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.channel=nn.Sequential(nn.Linear(c,c//4),nn.ReLU(),nn.Linear(c//4,c),nn.Sigmoid())
        self.spatial=nn.Conv2d(2,1,7,padding=3)
        self.fuse=nn.Conv2d(c*2,c,1)
        self.q=nn.Conv2d(c,c//4,1); self.k=nn.Conv2d(c,c//4,1)
        self.v=nn.Conv2d(c,c,1); self.gamma=nn.Parameter(torch.tensor(0.1))
        self.out=nn.Conv2d(c*2,c,1)
    def forward(self,x):
        b,c,h,w=x.shape
        # Second-order channel descriptor: covariance, eigenvalue power, average.
        z=x.flatten(2); z=z-z.mean(-1,keepdim=True)
        cov=z@z.transpose(1,2)/max(h*w-1,1)
        values,vectors=torch.linalg.eigh(cov.float()+torch.eye(c,device=x.device)[None]*1e-5)
        root=(vectors*values.clamp_min(0).sqrt().unsqueeze(1))@vectors.transpose(1,2)
        weights=self.channel(root.mean(-1)).to(x.dtype).reshape(b,c,1,1)
        s=torch.sigmoid(self.spatial(torch.cat([x.mean(1,keepdim=True),x.amax(1,keepdim=True)],1)))
        cs=self.fuse(torch.cat([x*weights,x*s],1))
        small=F.adaptive_avg_pool2d(x,(min(h,16),min(w,16)))
        q=self.q(small).flatten(2).transpose(1,2); k=self.k(small).flatten(2)
        attn=torch.softmax(q@k/(q.shape[-1]**.5),dim=-1)
        v=self.v(small).flatten(2)
        nl=x+self.gamma*F.interpolate((v@attn.transpose(1,2)).reshape(b,c,small.shape[-2],small.shape[-1]),size=(h,w),mode='bilinear',align_corners=False)
        return self.out(torch.cat([cs,nl],1))

class EdgeBlock(nn.Module):
    def __init__(self,c,heads):
        super().__init__()
        self.norm1=nn.LayerNorm(c);self.attn=nn.MultiheadAttention(c,heads,batch_first=True)
        self.norm2=nn.LayerNorm(c);self.mlp=nn.Sequential(nn.Linear(c,c*2),nn.GELU(),nn.Linear(c*2,c))
    def forward(self,x):
        z=self.norm1(x);x=x+self.attn(z,z,z,need_weights=False)[0]
        return x+self.mlp(self.norm2(x))

class RobEF(nn.Module):
    def __init__(self,c,heads=4):
        super().__init__()
        self.blocks=nn.ModuleList([EdgeBlock(c,heads) for _ in range(6)])
        self.fuse=nn.ModuleList([nn.Linear(c*2,c) for _ in range(3)])
        self.boundary=nn.ModuleList([nn.Conv2d(c,1,1) for _ in range(4)])
    def forward(self,x):
        # 3 encoder + 3 decoder blocks; spatial pooling bounds attention cost.
        h,w=x.shape[-2:]; sizes=[(h,w),(max(1,h//2),max(1,w//2)),(max(1,h//4),max(1,w//4))]
        y=x; enc=[]; aux=[]
        for i in range(3):
            y=F.adaptive_avg_pool2d(y,sizes[i]); b,c,hh,ww=y.shape
            y=self.blocks[i](y.flatten(2).transpose(1,2)).transpose(1,2).reshape(b,c,hh,ww)
            enc.append(y)
            if i==2:aux.append(self.boundary[0](y))
        for i in range(3):
            target=enc[2-i];y=F.interpolate(y,size=target.shape[-2:],mode='bilinear',align_corners=False)
            b,c,hh,ww=y.shape
            tokens=torch.cat([y,target],1).flatten(2).transpose(1,2)
            y=self.fuse[i](tokens);y=self.blocks[i+3](y).transpose(1,2).reshape(b,c,hh,ww)
            aux.append(self.boundary[i+1](y))
        return torch.sigmoid(y),aux

class Gate(nn.Module):
    def __init__(self,c):
        super().__init__();self.feature=nn.Conv2d(c,c,3,padding=1);self.gate=nn.Conv2d(c,c,3,padding=1)
    def forward(self,x):return F.relu(self.feature(x))*torch.sigmoid(self.gate(x))

class Generator(nn.Module):
    def __init__(self,c):
        super().__init__();self.enc=nn.ModuleList([conv(c*2,c),conv(c,c*2),conv(c*2,c*4)])
        self.bridge=nn.Sequential(Gate(c*4),conv(c*4,c*4),conv(c*4,c*4))
        self.dec=nn.ModuleList([conv(c*8,c*2),conv(c*4,c),conv(c*2,c)])
        self.out=nn.Conv2d(c,3,1)
    def forward(self,global_feature,edge_feature):
        x=torch.cat([global_feature,edge_feature],1);skips=[]
        for stage in self.enc:
            x=stage(x);skips.append(x);x=F.max_pool2d(x,2)
        x=self.bridge(x)
        for stage,skip in zip(self.dec,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
            x=stage(torch.cat([x,skip],1))
        return torch.sigmoid(self.out(x))

class ASPP(nn.Module):
    def __init__(self,c):
        super().__init__();self.branches=nn.ModuleList([nn.Conv2d(c,c,3,padding=r,dilation=r) for r in (12,24,36)])
        self.point=nn.Conv2d(c,c,1);self.global_conv=nn.Conv2d(c,c,1);self.out=conv(c*5,c)
    def forward(self,x):
        pooled=F.adaptive_avg_pool2d(x,1);pooled=F.interpolate(self.global_conv(pooled),size=x.shape[-2:],mode='nearest')
        return self.out(torch.cat([self.point(x),pooled]+[f(x) for f in self.branches],1))

class ECA(nn.Module):
    def __init__(self):super().__init__();self.conv=nn.Conv1d(1,1,3,padding=1,bias=False)
    def forward(self,x):
        a=self.conv(x.mean((2,3)).unsqueeze(1)).sigmoid().squeeze(1)
        return x*a[:,:,None,None]

class LFUNet(nn.Module):
    def __init__(self,c,classes):
        super().__init__();self.stem=conv(3,c);self.down1=conv(c,c*2);self.down2=conv(c*2,c*4)
        self.aspp1=ASPP(c*2);self.aspp2=ASPP(c*4)
        self.up1=conv(c*6,c*2);self.up2=conv(c*3,c)
        self.eca1=ECA();self.eca2=ECA();self.out=nn.Conv2d(c,classes,1)
    def forward(self,x):
        a=self.stem(x);b=self.aspp1(self.down1(F.max_pool2d(a,2)))
        z=self.aspp2(self.down2(F.max_pool2d(b,2)))
        z=self.eca1(self.up1(torch.cat([F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1)))
        z=self.eca2(self.up2(torch.cat([F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1)))
        return self.out(z)

class RFGAN(nn.Module):
    def __init__(self,classes,channels=32,edge_size=16):
        super().__init__();self.edge_size=edge_size;self.stem=conv(3,channels)
        self.global_features=RobGF(channels);self.edge_features=RobEF(channels)
        self.generator=Generator(channels);self.segmenter=LFUNet(channels,classes)
    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=3 or min(x.shape[-2:])<8:raise ValueError('Input must be Bx3xHxW, min side 8')
        f=self.stem(x);g=self.global_features(f)
        e,edges=self.edge_features(F.adaptive_avg_pool2d(f,(min(self.edge_size,x.shape[-2]),min(self.edge_size,x.shape[-1]))))
        e=F.interpolate(e,size=x.shape[-2:],mode='bilinear',align_corners=False)
        clean=self.generator(g,e)
        return {'clean':clean,'logits':self.segmenter(clean),'edges':edges}


