"""Representative-frame centerline lengths and side silhouette heights."""
import argparse,csv,json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw
from process_session import project, write_csv

G={
'22c47ee4':dict(head=[[495,177],[484,193],[478,220],[478,251],[473,279],[454,311],[454,336]],
 tail=[[464,567],[451,596],[412,622],[379,636],[338,633],[295,626],[257,617],[216,610],
       [183,620],[160,642],[151,670],[153,714],[168,749],[190,793],[208,805],[221,801]]),
'2f4ebdd1':dict(head=[[665,255],[648,265],[636,286],[637,314],[621,346],[610,379],[602,407]],
 tail=[[516,649],[500,676],[490,705],[491,733],[496,761],[510,797],[524,829],
       [543,861],[561,892],[584,922],[606,948],[633,971],[660,991],[681,1001],[704,1003]]),
'6f0b352f':dict(head=[[469,269],[474,287],[480,314],[473,348],[476,384],[484,416],[487,450]],
 tail=[[491,699],[493,740],[502,783],[510,828],[525,875],[536,921],[551,970],
       [561,1011],[568,1050],[579,1108],[592,1150],[627,1184],[650,1220],[657,1260]])}
# Endpoints are set on the independent side image after transferring each
# point from the abdomen/tail centerline into a physically vertical guide.
SIDE_Y={
 '22c47ee4': [(690,789),None],
 '2f4ebdd1': [(681,807),(703,756)],
 '6f0b352f': [(694,781),(714,762)],
}
FOCAL_SIDE_REFERENCE_PX=1450

def read(p):
 with p.open(encoding='utf-8-sig') as fh:return list(csv.DictReader(fh))

def hp(P, X):
 q=np.c_[X,np.ones(len(X))]@P.T
 return q[:,:2]/q[:,2,None]

def side_camera(H,width,height,f=FOCAL_SIDE_REFERENCE_PX):
 Y,Z,origin=np.linalg.inv(H).T
 K=np.array([[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1.]])
 q,r=np.linalg.solve(K,Y),np.linalg.solve(K,Z)
 n=np.cross(q,r);x=K@(n/np.linalg.norm(n)*np.sqrt(np.linalg.norm(q)*np.linalg.norm(r)))
 return np.column_stack([x,Y,Z,origin-89*x])

def line_at(points,u):
 lens=np.r_[0,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
 return np.array([np.interp(u*lens[-1],lens,points[:,k]) for k in [0,1]])

def length(points):return float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())

def at_y(P,xy,y):
 a=np.r_[xy,0,1]
 return float((P[1]@a-y*(P[2]@a))/(y*P[2,2]-P[1,2]))

def trace(path,points,colors,split):
 im=Image.open(path).convert('RGB')
 d=ImageDraw.Draw(im)
 d.line([tuple(x) for x in points[:split+1]],fill=colors[0],width=5)
 d.line([tuple(x) for x in points[split:]],fill=colors[1],width=5)
 x,y=points[split];d.ellipse((x-5,y-5,x+5,y+5),fill='white')
 bbox=tuple([*np.maximum(points.min(0)-70,[0,0]).astype(int),*np.minimum(points.max(0)+70,im.size).astype(int)])
 return im.crop(bbox)

def main(root):
 cal=json.loads((root/'calibration'/'parameters.json').read_text())
 camera=side_camera(np.array(cal['2']['plane_pixel_to_mm']),*cal['2']['image_size'])
 reg={(r['individual_id'],r['camera']):r for r in json.loads((root/'calibration'/'camera_registration.json').read_text())}
 frames=json.loads((root/'selected_landmarks.json').read_text())
 axes=read(root/'axis_and_boundaries.csv')
 out=root/'representative_morphometry';out.mkdir(exist_ok=True)
 rows=[]
 for cfg in [a for a in frames if a['representative']]:
  key,frame=cfg['individual_id'],cfg['frame_id']
  mid=np.array([[float(x['axis_x_px']),float(x['axis_y_px'])] for x in axes if x['frame_id']==frame])
  raw=np.r_[G[key]['head'],mid,G[key]['tail']]
  split=len(G[key]['head'])+len(mid)-1
  source=root/'frames'/frame
  trace(source/'cam4_preview.jpg',raw,('#fff36a','#7bf9fe'),split).save(out/f'{key}_lengths.jpg',quality=95)
  r=dict(individual_id=key,frame_id=frame,length_status='WITHHELD',height_status='WITHHELD',
     total_length_cam4_px=length(raw),head_trunk_cam4_px=length(raw[:split+1]),tail_cam4_px=length(raw[split:]),
     tail_height_status='WITHHELD',total_length_projected_mm=None,head_trunk_projected_mm=None,tail_projected_mm=None,
     body_height_reference_mm=None,tail_height_at_20pct_reference_mm=None)
  selected=reg[key,4]
  if selected['status']=='REFERENCE_PROJECTED':
   H=np.array(cal['4']['plane_pixel_to_mm'])@np.linalg.inv(selected['matrix'])
   xy=project(H,raw)
   r.update(length_status='REFERENCE_PROJECTED',total_length_projected_mm=length(xy),
      head_trunk_projected_mm=length(xy[:split+1]),tail_projected_mm=length(xy[split:]))
   if reg[key,2]['status']=='CONDITIONAL':
    P=np.array(reg[key,2]['matrix'])@camera
    positions=[line_at(project(H,mid),.5),line_at(xy[split:],.2)]
    im=Image.open(source/'cam2_preview.jpg').convert('RGB');d=ImageDraw.Draw(im)
    for i,(pos,col) in enumerate(zip(positions,('#60fac3','#ff9fb5'))):
     depth=np.array([-4,0,5,10,15,20])
     q=hp(P,np.c_[np.repeat(pos[None,:],len(depth),axis=0),depth])
     d.line([tuple(a) for a in q],fill=col,width=3)
     for n,(x,y) in zip(depth,q):
       d.ellipse((x-3,y-3,x+3,y+3),fill=col)
       d.text((x+8,y-8),str(n),fill='white',stroke_width=1,stroke_fill='black')
     print(key,i,np.round(q,1).tolist(),flush=True)
     if SIDE_Y[key][i] is not None:
      y0,y1=SIDE_Y[key][i]; z0,z1=at_y(P,pos,y0),at_y(P,pos,y1)
      r[['body_height_reference_mm','tail_height_at_20pct_reference_mm'][i]]=z0-z1
      p=hp(P,np.array([np.r_[pos,z0],np.r_[pos,z1]]))
      d.line([tuple(x) for x in p],fill=col,width=7)
      r[['height_status','tail_height_status'][i]]='REFERENCE_SIDE_APPROXIMATE_FOCAL'
     elif i==1:
      r['tail_height_status']='WITHHELD_OVERLAPPING_HINDLIMB'
    im.crop((155,590,1279,887)).save(out/f'{key}_side_review.jpg',quality=96)
  rows.append(r)
 write_csv(root/'representative_morphometry.csv',rows)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('results',type=Path)
 main(p.parse_args().results)
