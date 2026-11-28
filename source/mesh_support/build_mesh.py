import argparse, csv, json, math, shutil, struct
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, label, map_coordinates
from scipy.sparse import coo_matrix, diags
from scipy.spatial.transform import Rotation

from reconstruct import BLOCK, GUIDES, apply_signed, fit, project, silhouette

ORIGIN=np.array([9.,-12.,-1.])
END=np.array([80.,106.,27.])
STEP=.5
DELIVERED_MARGIN=4

def camera_matrix(cam, v, width, height, exact_plane=True):
    f=np.exp(v[6])
    k=np.array([[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1.]])
    r=Rotation.from_rotvec(v[:3]).as_matrix()
    p=k@np.column_stack([r,v[3:6]])
    if cam in (1,4) and exact_plane:
        xyz,uv=(np.asarray(t,dtype=np.float32) for t in BLOCK[cam])
        H=cv.getPerspectiveTransform(xyz[:,:2].copy(),uv)
        # Preserve the measured planar homography. Extend normal to the plane
        # using the depth direction of the approximate pinhole camera.
        z=xyz[0,2]
        scale=p[2,3]+z*p[2,2]
        H*=scale
        p[:,[0,1,3]]=H
        p[:,3]-=z*p[:,2]
    return p

def projection(p,xyz):
    uvw=xyz @ p[:,:3].T + p[:,3]
    return uvw[:,:2]/uvw[:,2,None]

def vertex_mesh(level, inside, origin, step):
    # A consistent tetrahedral subdivision allows sub-voxel interpolation
    # without staircase faces. Keep only the selected solid component.
    field=np.pad(np.where(inside,np.maximum(level,1e-4),np.minimum(level,-1e-4)),1,constant_values=-100)
    corners=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,1],[1,0,1],[0,1,1],[1,1,1]])
    cell_codes=np.zeros(np.array(field.shape)-1,np.uint8)
    for k,(x,y,z) in enumerate(corners):
        slices=tuple(slice(n,n+size) for n,size in zip((x,y,z),cell_codes.shape))
        cell_codes|=(field[slices]>0).astype(np.uint8)<<k
    active=np.argwhere((cell_codes>0)&(cell_codes<255))
    local=active[:,None,:]+corners
    all_id=np.ravel_multi_index(tuple(local.transpose(2,0,1)),field.shape)
    scalar=field.ravel()[all_id]
    triangle_edges=[]
    for tet in ([0,1,3,7],[0,1,5,7],[0,2,3,7],[0,2,6,7],[0,4,5,7],[0,4,6,7]):
        vals=scalar[:,tet]
        codes=(vals>0)@np.array([1,2,4,8])
        for pattern in range(1,15):
            used=codes==pattern
            if not used.any(): continue
            pos=[j for j in range(4) if pattern&(1<<j)]
            neg=[j for j in range(4) if not pattern&(1<<j)]
            if len(pos)==2:
                edges=[(pos[0],neg[0]),(pos[1],neg[0]),(pos[1],neg[1]),(pos[0],neg[1])]
                tris=[[0,1,2],[0,2,3]]
            else:
                edges=[(p,n) for p in pos for n in neg]
                tris=[[0,1,2]]
            origin_c=corners[tet]
            direction=origin_c[neg].mean(0)-origin_c[pos].mean(0)
            mid=np.array([(origin_c[p]+origin_c[n])*.5 for p,n in edges])
            ids=all_id[used][:,tet]
            for i,j,k in tris:
                if np.cross(mid[j]-mid[i],mid[k]-mid[i])@direction<0: j,k=k,j
                e=ids[:,np.array([edges[t] for t in (i,j,k)])]
                triangle_edges.append(np.sort(e,axis=2))
    pair,faces=np.unique(np.concatenate(triangle_edges).reshape(-1,2),axis=0,return_inverse=True)
    a,b=(np.column_stack(np.unravel_index(pair[:,i],field.shape)) for i in range(2))
    fa,fb=field.ravel()[pair].T
    fraction=(fa/(fa-fb))[:,None]
    vertices=(a+fraction*(b-a)-1)*step+origin
    faces=faces.reshape(-1,3).astype(np.uint32)
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    adj=coo_matrix((np.ones(2*len(edges)),(edges.ravel(),edges[:,::-1].ravel())),shape=(len(vertices),)*2).tocsr()
    average=diags(1/np.asarray(adj.sum(axis=1)).ravel())@adj
    for _ in range(2):
        vertices+=.45*(average@vertices-vertices)
        vertices-=.47*(average@vertices-vertices)
    return vertices,faces

def export_ply(path,vertices,faces):
    with path.open('wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\ncomment Coordinates in mm, approximate model\n'
                 f'element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n'
                 f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n').encode())
        f.write(vertices.astype('<f4').tobytes())
        packed=np.empty(len(faces),dtype=[('count','u1'),('indices','<i4',(3,))])
        packed['count']=3
        packed['indices']=faces
        f.write(packed.tobytes())

def export_glb(path,vertices,faces):
    # glTF expects meters. Rotate so its Y axis points upward.
    positions=(vertices[:,[0,2,1]]*np.array([1,1,-1])/1000).astype('<f4')
    vec1=positions[faces[:,1]]-positions[faces[:,0]]
    vec2=positions[faces[:,2]]-positions[faces[:,0]]
    raw=np.cross(vec1,vec2)
    normals=np.zeros_like(positions)
    for q in faces.T: np.add.at(normals,q,raw)
    normals/=np.linalg.norm(normals,axis=1,keepdims=True).clip(1e-15)
    parts=[positions.tobytes(),normals.tobytes(),faces.astype('<u4').tobytes()]
    offset=0
    views=[]
    for i,part in enumerate(parts):
        views.append(dict(buffer=0,byteOffset=offset,byteLength=len(part),target=34963 if i==2 else 34962))
        offset+=len(part)
    count=len(vertices)
    model={
      'asset':{'version':'2.0','generator':'3D_IMORI four-view visual hull'},
      'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'name':'Newt C - approximate visual hull'}],
      'meshes':[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'material':0}]}],
      'materials':[{'pbrMetallicRoughness':{'baseColorFactor':[.19,.52,.54,1],'metallicFactor':0,'roughnessFactor':.85}}],
      'buffers':[{'byteLength':offset}],'bufferViews':views,
      'accessors':[{'bufferView':0,'componentType':5126,'count':count,'type':'VEC3',
                    'min':positions.min(0).tolist(),'max':positions.max(0).tolist()},
                   {'bufferView':1,'componentType':5126,'count':count,'type':'VEC3'},
                   {'bufferView':2,'componentType':5125,'count':faces.size,'type':'SCALAR'}],
    }
    j=json.dumps(model,separators=(',',':')).encode()
    j+=b' '*(-len(j)%4)
    with path.open('wb') as f:
        f.write(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+offset))
        f.write(struct.pack('<I4s',len(j),b'JSON')+j)
        f.write(struct.pack('<I4s',offset,b'BIN\0')+b''.join(parts))

def raster(p,vertices,faces,dim):
    uv=np.rint(projection(p,vertices)).astype(np.int32)
    render=np.zeros(dim,np.uint8)
    for q in uv[faces]: cv.fillConvexPoly(render,q,1)
    return render.astype(bool)

def fit_score(ref,estimate):
    both=(ref&estimate).sum()
    return float(both/(ref|estimate).sum()),float(both/ref.sum()),float(both/estimate.sum())

def preview(path,vertices,faces):
    w,h=630,415
    im=np.full((h,w,3),[239,245,247],np.uint8)
    angs=[(6,0),(48,8),(81,-10)]
    full=np.full((h,w*len(angs),3),[239,245,247],np.uint8)
    center=(vertices.max(0)+vertices.min(0))/2
    for tile,(elev,roll) in enumerate(angs):
        q=Rotation.from_euler('yz',[elev,roll],degrees=True).apply(vertices-center)
        view=q[:,[1,0]]
        view*=np.array([1.,-1.])
        scale=min((w-68)/np.ptp(view[:,0]),(h-100)/np.ptp(view[:,1]))
        px=np.rint(view*scale + np.array([w/2,h/2+13])).astype(np.int32)
        face_depth=q[faces,2].mean(1)
        q0,q1,q2=(q[faces[:,i]] for i in range(3))
        normal=np.cross(q1-q0,q2-q0)
        normal/=np.linalg.norm(normal,axis=1,keepdims=True).clip(1e-12)
        light=np.clip(normal@np.array([-0.24,-.4,.875]),0,1)
        color=(np.array([52,72,67])+light[:,None]*np.array([96,123,119])).astype(np.uint8)
        tile_im=im.copy()
        for i in np.argsort(face_depth):
            cv.fillConvexPoly(tile_im,px[faces[i]],tuple(int(v) for v in color[i]),lineType=cv.LINE_AA)
        cv.putText(tile_im,['Top','Oblique','Side oblique'][tile],(19,41),cv.FONT_HERSHEY_SIMPLEX,.86,(50,71,59),2,cv.LINE_AA)
        full[:,tile*w:(tile+1)*w]=tile_im
    cv.imwrite(str(path),full)

def mask_overlay(img,reference,pred):
    result=img.copy()
    for mask, color in [((reference&~pred),[0,144,255]),((pred&~reference),[255,204,14])]:
        result[mask]=(.6*result[mask]+.4*np.asarray(color)).astype(np.uint8)
    for mask, color in [(reference,(70,240,244)),(pred,(254,215,40))]:
        lines,_=cv.findContours(mask.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(result,lines,-1,color,2)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('images',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    (out/'masks').mkdir(exist_ok=True)
    cv.setNumThreads(1)
    cv.setRNGSeed(238)
    views=[]
    for cam in range(1,5):
        im=cv.imread(str(args.images/f'cam{cam}_preview.jpg'))
        if im is None: raise FileNotFoundError(f'camera {cam}')
        s=silhouette(im,GUIDES[cam])
        v,err=fit(cam,im.shape[1],im.shape[0],focal=1450,free=(cam==3))
        mat=camera_matrix(cam,v,im.shape[1],im.shape[0])
        views.append((im,s,mat,v,err))
        cv.imwrite(str(out/'masks'/f'cam{cam}_silhouette.png'),s.astype(np.uint8)*255)

    coordinates=[np.arange(a,b+STEP/2,STEP) for a,b in zip(ORIGIN,END)]
    grid=np.meshgrid(*coordinates,indexing='ij')
    xyz=np.column_stack([g.ravel() for g in grid])
    signed=[]
    for im,s,mat,*_ in views:
        pixel=projection(mat,xyz)
        values=map_coordinates(apply_signed(s),[pixel[:,1],pixel[:,0]],order=1,mode='constant',cval=-100)
        signed.append(values)
    min_dist=np.minimum.reduce(signed).reshape(grid[0].shape)
    reports=[]
    for margin in (0,4,8,12):
        level=gaussian_filter(min_dist,.50)+margin
        occupied=(level>=0)
        labels,n=label(occupied)
        counts=np.bincount(labels.ravel());counts[0]=0
        occupied=labels==counts.argmax()
        if not occupied.any(): raise ValueError('No silhouette intersection')
        vtx,faces=vertex_mesh(level,occupied,ORIGIN,STEP)
        summary=dict(tolerance_px=margin,vertices=len(vtx),triangles=len(faces),
            voxel_size_mm=STEP,occupied_voxels=int(occupied.sum()),retained_fraction=float(occupied.sum()/max(1,int((level>=0).sum()))))
        for cam,(im,ref,mat,v,err) in enumerate(views,1):
            pred=raster(mat,vtx,faces,ref.shape)
            iou,cover,prec=fit_score(ref,pred)
            reports.append(dict(**summary,cam=cam,iou=iou,reference_coverage=cover,prediction_precision=prec))
            if margin in (0,DELIVERED_MARGIN):
                details=mask_overlay(im,ref,pred)
                cv.imwrite(str(out/'masks'/f'cam{cam}_reprojection_{margin}px.jpg'),details)
        if margin==DELIVERED_MARGIN:
            export_ply(out/'newt_C_visual_hull.ply',vtx,faces)
            export_glb(out/'newt_C_visual_hull.glb',vtx,faces)
            preview(out/'model_preview.jpg',vtx,faces)
            model=dict(summary,extent_mm=list(np.ptp(vtx,axis=0)))
    with (out/'reprojection_quality.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    params=[]
    for i,(im,s,m,v,err) in enumerate(views,1):
        xyz0,uv0=(np.asarray(t) for t in BLOCK[i])
        pred=projection(m,xyz0)
        edge_error=float(np.sqrt(np.mean(np.sum((pred-uv0)**2,axis=1))))
        params.append(dict(camera=i,focal_model_px=float(np.exp(v[6])),pinhole_fit_rms_px=err,block_corner_fit_rms_px=edge_error,
            applied_planar_override=i in (1,4),projection=m.tolist(),block_points=xyz0.tolist(),block_pixels=uv0.tolist()))
    (out/'camera_calibration.json').write_text(json.dumps(dict(cameras=params,model=model),indent=2))

    sheet=Image.new('RGB',(1280,940),'#eef2f7')
    write=ImageDraw.Draw(sheet)
    for j in range(4):
        p=out/'masks'/f'cam{j+1}_reprojection_{DELIVERED_MARGIN}px.jpg'
        base=Image.open(p)
        mask=views[j][1]
        reference=np.array(np.where(mask))
        ymin,xmin=reference.min(axis=1)-48
        ymax,xmax=reference.max(axis=1)+49
        base=base.crop((xmin,ymin,xmax,ymax))
        base.thumbnail((600,409))
        x,y=j%2*640,j//2*464+5
        sheet.paste(base,(x+(640-base.width)//2,y+35))
        metrics=next(r for r in reports if r['cam']==j+1 and r['tolerance_px']==DELIVERED_MARGIN)
        write.text((x+24,y+9),f'cam{j+1}  |  IoU {metrics["iou"]:.3f}  |  yellow: observed, cyan: reconstructed',fill='#111e29')
    sheet.save(out/'four_view_reprojection.jpg',quality=95)

if __name__=='__main__':
    main()
