"""Alternative registration on scene landmarks visible in calibration and background."""
import cv2 as cv
import numpy as np

LANDMARKS={
  1: [(740,46),(735,72),(704,61),(755,29),(922,43),(1020,52),(1120,54),(70,165),(340,184)],
  3: [(335,37),(364,91),(367,106),(128,320),(95,631),(181,1021),(210,1138),
      (812,728),(875,752),(891,1031),(902,1077),(285,1051),(78,1093),(111,1186),
      (834,296),(892,249),(776,128),(605,76)],
  4: [(454,62),(433,75),(480,76),(313,85),(270,116),(145,117),
      (770,338),(851,310),(898,345),(887,508),(872,795),(837,1005),
      (803,1151),(642,1197),(519,1250),(485,1239),(392,1182),(358,1208),(696,1156)],
}

def channels(im):
 gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype(np.float32)
 broad=cv.GaussianBlur(gray,(0,0),2.4)
 fine=cv.GaussianBlur(gray,(0,0),.65)
 return np.stack([fine-0.7*broad,2.0*(fine-broad)],axis=-1)

def template_pairs(src,dst,c,offset=72,landmarks=None):
 a=channels(src);b=channels(dst);h,w=a.shape[:2]
 rows=[]
 for x,y in (landmarks or LANDMARKS[c]):
  radius=17
  p=a[y-radius:y+radius+1,x-radius:x+radius+1]
  l,r=max(0,x-offset-radius),min(w,x+offset+radius+1)
  t,bt=max(0,y-offset-radius),min(h,y+offset+radius+1)
  if p.shape[:2]!=(2*radius+1,2*radius+1):continue
  corr=cv.matchTemplate(b[t:bt,l:r],p,cv.TM_CCOEFF_NORMED)
  _,v,_,q=cv.minMaxLoc(corr)
  x1,y1=tuple(np.array(q)+[l+radius,t+radius])
  good=v
  local=corr.copy()
  qx,qy=q;local[max(0,qy-8):qy+9,max(0,qx-8):qx+9]=-1
  alt=float(local.max())
  rows.append((x,y,int(x1),int(y1),round(v,3),round(v-alt,3)))
 return rows

def estimate(rows):
 pts=np.array(rows,float)
 reliable=(pts[:,4]>.59)&(pts[:,5]>.04)
 v=pts[reliable]
 if len(v)<4:return None,None
 M,k=cv.estimateAffinePartial2D(v[:,:2].copy(),v[:,2:4].copy(),ransacReprojThreshold=3)
 if M is None or k.sum()<4:return None,None
 R=np.linalg.norm(cv.transform(v[:,:2,None].transpose(0,2,1),M)[:,0]-v[:,2:4],axis=1)
 I=k[:,0]>0
 return M,dict(residuals=np.round(R,2).tolist(),inliers=k.sum(), span=np.ptp(v[I,:2],axis=0).tolist(),
               used=v.tolist(),mean_error=np.sqrt(np.mean(R[I]**2)))

def checked_similarity(source, target, points, min_score, holdout_limit):
    rows=template_pairs(source,target,4,offset=50,landmarks=points)
    obs=np.array(rows,float)
    obs=obs[(obs[:,4]>=min_score)&(obs[:,5]>=.025)]
    if len(obs)<5: return None,dict(status='WITHHELD_PATCHES',matches=len(obs))
    a,b=obs[:,:2].copy(),obs[:,2:4].copy()
    src=np.c_[a,np.ones(len(a))]
    def similarity(from_points,to_points):
        x,y=from_points.T
        one,zero=np.ones(len(x)),np.zeros(len(x))
        design=np.stack([np.c_[x,-y,one,zero],np.c_[y,x,zero,one]],axis=1).reshape(-1,4)
        u,v,tx,ty=np.linalg.lstsq(design,to_points.ravel(),rcond=None)[0]
        return np.array([[u,-v,tx],[v,u,ty]])
    M=similarity(a,b)
    hold=[]
    for i in range(len(a)):
        keep=np.arange(len(a))!=i
        N=similarity(a[keep],b[keep])
        hold.append(float(np.linalg.norm(N@src[i]-b[i])))
    span=np.ptp(a,axis=0)
    stats=dict(matches=len(a),matches_within_2px=int((np.linalg.norm(src@M.T-b,axis=1)<2).sum()),
               inlier_span_px=span.tolist(),withheld_median_px=float(np.median(hold)),
               withheld_q90_px=float(np.quantile(hold,.9)),max_holdout_px=max(hold),pairs=obs.tolist())
    if min(span)<150 or max(hold)>holdout_limit or abs(np.linalg.norm(M[0,:2])-1)>.035:
        stats['status']='WITHHELD_HOLDOUT'
        return None,stats
    return np.vstack([M,[0,0,1]]),stats
