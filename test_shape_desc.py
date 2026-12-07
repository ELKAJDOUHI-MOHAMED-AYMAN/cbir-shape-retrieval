import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, os
from core.preprocess import *
from core.shape_desc import *
fs=lister_images(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','Formes'))
cl=np.array([classe_de(f) for f in fs])
D={n:[] for n in NOMS}
for f in fs:
    d=descripteurs_forme(pretraiter(f))
    for n in NOMS: D[n].append(d[n])
D={n:np.array(v) for n,v in D.items()}
for n,v in D.items(): print(n,v.shape,"NaN:",np.isnan(v).sum(),"inf:",np.isinf(v).sum())
# invariance rotation / echelle sur 1 image
f=fs[10]; m=pretraiter(f)
M=cv2.getRotationMatrix2D((128,128),37,1.0); mr=cv2.warpAffine(m,M,(256,256)); mr=pretraiter((mr>127).astype(np.uint8)*255)
a,b=descripteurs_forme(m),descripteurs_forme(mr)
for n in NOMS: print("rot",n,"ecart relatif",np.linalg.norm(a[n]-b[n])/np.linalg.norm(a[n]))
# apercu: P@10 leave-one-out euclid z-score par descripteur et concat
def evalP(X,k=10):
    X=(X-X.mean(0))/(X.std(0)+1e-9)
    d=np.linalg.norm(X[:,None]-X[None],axis=2); np.fill_diagonal(d,np.inf)
    ok=[];
    for i in range(len(X)):
        if cl[i]=='car': continue
        idx=np.argsort(d[i])[:k]; ok.append((cl[idx]==cl[i]).mean())
    return np.mean(ok)
for n in NOMS: print(f"P@10 {n:10s} {evalP(D[n]):.3f}")
print("P@10 concat    %.3f"%evalP(np.hstack([D[n] for n in NOMS])))
