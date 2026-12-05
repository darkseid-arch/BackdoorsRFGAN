import numpy as np

class Confusion:
    def __init__(self,n):self.n=n;self.matrix=np.zeros((n,n),dtype=np.int64)
    def update(self,target,pred):
        a=np.asarray(target).reshape(-1);b=np.asarray(pred).reshape(-1)
        if a.shape!=b.shape:raise ValueError('Shape mismatch')
        valid=(a>=0)&(a<self.n)
        self.matrix+=np.bincount(self.n*a[valid].astype(int)+b[valid].astype(int),minlength=self.n*self.n).reshape(self.n,self.n)
    def compute(self):
        m=self.matrix
        if m.sum()==0:raise ValueError('Empty evaluation')
        tp=np.diag(m);gt=m.sum(1);union=gt+m.sum(0)-tp
        iou=np.divide(tp,union,out=np.full(self.n,np.nan),where=union>0)
        return {'PA':float(tp.sum()/m.sum()),'mIoU':float(np.nanmean(iou)),'per_class_IoU':[None if np.isnan(v) else float(v) for v in iou],'matrix':m.tolist()}
