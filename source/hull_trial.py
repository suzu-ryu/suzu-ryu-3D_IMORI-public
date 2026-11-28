"""Four-view Visual Hull trial with independent silhouette agreement gates."""
import argparse,csv,json,sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,label,map_coordinates

sys.path.insert(0,str(Path(__file__).resolve().parent/'mesh_support'))
from build_mesh import projection,vertex_mesh,raster,fit_score,export_ply,export_glb,preview
from reconstruct import apply_signed
from morphometry import side_camera
from process_session import project,write_csv,compose_panel,rgb

cam1_markers={
 1:[[327,254],[477,257],[447,298],[285,294]],
 3:[[1067,264],[1227,266],[1270,310],[1095,307]],
 0:[[122,446],[349,453],[271,561],[13,553]],
}
def horizontal(H,w,h,z,focal=1450.):
    U,V,T=np.linalg.inv(H).T
    K=np.array([[focal,0,(w-1)/2],[0,focal,(h-1)/2],[0,0,1.]])
    a,b=np.linalg.solve(K,U),np.linalg.solve(K,V)
    n=np.cross(a,b);D=K@(n/np.linalg.norm(n)*np.sqrt(np.linalg.norm(a)*np.linalg.norm(b)))
    return np.column_stack([U,V,D,T-z*D])

def photo1_H(cal):
    h3=np.array(cal['3']['plane_pixel_to_mm'])
    points=[]; target=[]
    for key,uv in cam1_markers.items():
        xy=project(h3,cal['3']['marker_corners_px'][str(key)])
        a,b=sorted(xy,key=lambda v:v[0],reverse=True)[:2],sorted(xy,key=lambda v:v[0])[:2]
        a=sorted(a,key=lambda v:v[1],reverse=True)
        b=sorted(b,key=lambda v:v[1])
        points.extend(a+b);target.extend(uv)
    H,_=cv.findHomography(np.array(target,float),np.array(points,float),0)
    rms=float(np.sqrt(np.mean(np.sum((project(H,target)-points)**2,axis=1))))
    return H,rms

def main(o):
    out=o/'visual_hull';out.mkdir(exist_ok=True)
    cal=json.loads((o/'calibration'/'parameters.json').read_text())
    reg={(r['individual_id'],r['camera']):r for r in json.loads((o/'calibration'/'camera_registration.json').read_text())}
    H1,rms=photo1_H(cal)
    core={1:horizontal(H1,*cal['1']['image_size'],38),
          2:side_camera(np.array(cal['2']['plane_pixel_to_mm']),*cal['2']['image_size']),
          3:horizontal(np.array(cal['3']['plane_pixel_to_mm']),*cal['3']['image_size'],38),
          4:horizontal(np.array(cal['4']['plane_pixel_to_mm']),*cal['4']['image_size'],0)}
    audit=[]; statuses=[]
    for d in sorted((o/'four_view_candidates').iterdir()):
        if not d.is_dir():continue
        key=d.name.split('_')[0]; q=out/key; q.mkdir(exist_ok=True)
        matrices={}
        cuts = {}
        for c in range(1,5):
            r=reg[key,c]
            # The views with insufficient fixed background features retain
            # their calibration-frame pose as a trial hypothesis.
            correction=np.array(r['matrix']) if c in (2,4) and 'matrix' in r else np.eye(3)
            matrices[c]=correction@core[c]
            cuts[c]=cv.imread(str(d/f'cam{c}_candidate.png'),cv.IMREAD_GRAYSCALE)>0
        h=np.linalg.inv(matrices[4][:,[0,1,3]])
        uv=np.fliplr(np.argwhere(cuts[4]))
        xy=project(h,uv)
        lo=np.r_[np.floor(xy.min(0))-8,-3.]
        hi=np.r_[np.ceil(xy.max(0))+8,24.]
        step=.65
        gg=np.meshgrid(*(np.arange(a,b+step/2,step) for a,b in zip(lo,hi)),indexing='ij',sparse=True)
        coords=np.stack(np.broadcast_arrays(*gg),-1)
        xyz=coords.reshape(-1,3)
        signed=[]
        for c in range(1,5):
            px=projection(matrices[c],xyz)
            vals=map_coordinates(apply_signed(cuts[c]),[px[:,1],px[:,0]],order=1,mode='constant',cval=-90)
            signed.append(vals)
        density=gaussian_filter(np.minimum.reduce(signed).reshape(coords.shape[:3]),.5)
        best=None
        for margin in [4,8,12]:
            # Largest connected volume with 26-neighbour connectivity.
            field=density+margin
            labels,n=label(field>0)
            sizes=np.bincount(labels.ravel());sizes[0]=0
            if sizes.max()<50:continue
            m=labels==sizes.argmax()
            frac=float(m.sum()/max((field>0).sum(),1))
            v,f=vertex_mesh(field,m,lo,step)
            imgs=[]
            quality=[]
            for c in range(1,5):
                ref=cuts[c]
                pred=raster(matrices[c],v,f,ref.shape)
                iou,cover,prec=fit_score(ref,pred)
                quality.append((iou,cover,prec))
                audit.append(dict(individual_id=key,camera=c,margin_px=margin,iou=iou,coverage=cover,precision=prec,
                                  largest_component_fraction=frac,cal_cam1_landmark_rms_mm=rms))
                raw=cv.imread(str(o/'frames'/d.name/f'cam{c}_preview.jpg'))
                im=raw.copy();im[ref]=(im[ref]*.6+.4*np.array([0,219,255])).astype('uint8')
                p,_=cv.findContours(pred.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
                cv.drawContours(im,p,-1,(238,220,20),2)
                imgs.append(rgb(im))
            qual=np.array(quality)
            grade=float(np.min(qual[:,0]))
            if best is None or grade>best[0]:
                best=(grade,margin,frac,qual,v,f,imgs)
        if best is None:
            statuses.append(dict(individual_id=key,status='WITHHELD_EMPTY_OR_TINY_HULL'))
            continue
        grade,margin,frac,qual,v,f,imgs=best
        accepted=grade>=.55 and np.min(qual[:,1])>=.6 and frac>=.80 and rms<2
        compose_panel(q/'reprojection_review.jpg',[(f'Best trial | margin {margin} px | IoU min {grade:.2f}',imgs)],
                      ['Cam1 side','Cam2 side','Cam3 dorsal','Cam4 ventral'],'Visual Hull trial | cyan outline, yellow observed')
        statuses.append(dict(individual_id=key,status='REFERENCE_3D_PREVIEW' if accepted else 'WITHHELD_REPROJECTION',
            minimum_iou=grade,minimum_coverage=float(np.min(qual[:,1])),margin_px=margin,
            largest_component_fraction=frac))
        if accepted:
            export_ply(q/'visual_hull.ply',v,f)
            export_glb(q/'visual_hull.glb',v,f)
            preview(q/'visual_hull_preview.jpg',v,f)
    if audit:write_csv(out/'reprojection_metrics.csv',audit)
    cols=list(dict.fromkeys(k for row in statuses for k in row))
    write_csv(out/'trial_status.csv',statuses,cols)
    (out/'calibration_status.json').write_text(json.dumps({'cam1_marker_fit_mm':rms,'camera_matrices':{c:P.tolist() for c,P in core.items()},
        'reference_only':True,'cam1_and_cam3_registration':'no verified rig-to-video transform'},indent=2))
    for st in statuses:print(st)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('results',type=Path);main(ap.parse_args().results)
