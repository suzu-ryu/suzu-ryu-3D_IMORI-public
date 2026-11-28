import argparse
from pathlib import Path
import json
import struct

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

keys = ['22c47ee4', '2f4ebdd1', '6f0b352f']
stl_record = np.dtype([('normal','<f4',(3,)),('triangle','<f4',(3,3)),('attribute','<u2')])
gap = 10

def read_ply(path):
    with path.open('rb') as file:
        count = {}
        for line in file:
            if line.startswith(b'element '):
                _, name, rows = line.split()
                count[name] = int(rows)
            if line.rstrip() == b'end_header':
                break
        vertices = np.fromfile(file,'<f4',count[b'vertex']*3).reshape((-1,3)).astype(float)
        elements = np.fromfile(file,dtype=[('n','u1'),('index','<i4',(3,))],count=count[b'face'])
        assert np.all(elements['n']==3) and not file.read(1), path
    return vertices, elements['index']

def check_mesh(vertices, faces):
    assert np.isfinite(vertices).all() and faces.min() >= 0 and faces.max() < len(vertices)
    tri = vertices[faces]
    normals = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    area = np.linalg.norm(normals,axis=1)
    assert np.all(area > 0), 'Zero-area triangle'
    oriented = np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    edges, ix, uses = np.unique(np.sort(oriented,axis=1),axis=0,return_counts=True,return_inverse=True)
    signs = np.bincount(ix,weights=(oriented[:,0]<oriented[:,1])*2-1)
    assert np.all(uses==2) and np.all(signs==0), 'Open or inconsistently oriented edge'
    adj = coo_matrix((np.ones(len(edges),dtype=bool),(edges[:,0],edges[:,1])),shape=(len(vertices),len(vertices)))
    count, labels = connected_components(adj.tocsr(),directed=False)
    for k in range(count):
        assert np.sum(np.einsum('ij,ij->i',tri[:,0],normals)[labels[faces[:,0]]==k])>0, 'Nonpositive signed volume'
    return count, labels, normals/area[:,None]

def make_plate(source, target):
    # Keep the source shape and scale. Rotate about the build-plate normal
    # and find a compact width while maintaining the same long-axis direction.
    meshes = []
    for key in keys:
        source_vertices, f = read_ply(source/key/'visual_hull.ply')
        v = np.column_stack((source_vertices[:,1],-source_vertices[:,0],source_vertices[:,2]))
        def rotate(degrees):
            r = np.radians(degrees)
            matrix = [[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]]
            return v[:,:2]@np.array(matrix).T
        yaw = min(range(-22,23),key=lambda angle: np.ptp(rotate(angle)[:,1]))
        v[:,:2] = rotate(yaw)
        v -= v.min(0)
        meshes.append((key,v,f,yaw))

    max_width = max(v[:,0].max() for _,v,_,_ in meshes)
    y = 0.0
    packed = []
    diagnostics = []
    preview = []
    for key, v, f, yaw in meshes:
        dims = v.max(0)
        v[:,0] += (max_width-dims[0])/2
        v[:,1] += y
        y += dims[1]+gap
        v = v.astype('<f4')
        count, _, normals = check_mesh(v,f)
        assert count==1, key
        record = np.zeros(len(f),dtype=stl_record)
        record['normal'] = normals
        record['triangle'] = v[f]
        packed.append(record)
        diagnostics.append(dict(capture=key,yaw=yaw,
                                box_mm=np.round(dims,3).tolist(),
                                xyz_min_mm=v.min(0).tolist(),xyz_max_mm=v.max(0).tolist(),
                                triangles=len(f),vertices_below_z_0_2mm=int(np.sum(v[:,2]<.2))))
        preview.append((v,f))
    with target.open('wb') as file:
        file.write(b'3D_IMORI | 2026-11-27 | Three specimens | Coordinates in mm'.ljust(80,b' '))
        file.write(struct.pack('<I',sum(len(f) for f in packed)))
        for record in packed:
            record.tofile(file)

    with target.open('rb') as file:
        assert len(file.read(80))==80
        expected = struct.unpack('<I',file.read(4))[0]
        saved = np.fromfile(file,dtype=stl_record)
        assert len(saved)==expected
    v, f = np.unique(saved['triangle'].reshape((-1,3)), axis=0, return_inverse=True)
    f = f.reshape((-1,3))
    count, lbl, normals = check_mesh(v,f)
    assert count==3 and np.allclose(normals,saved['normal'],atol=1e-5)
    limits = sorted([(v[lbl==k].min(0),v[lbl==k].max(0)) for k in range(count)],key=lambda b: b[0][1])
    assert all(a[0][2]==0. for a in limits)
    spacing = [float(right[0][1]-left[1][1]) for left,right in zip(limits,limits[1:])]
    assert min(spacing)>9.99
    print(json.dumps(dict(model=diagnostics,extent_mm=np.ptp(v,axis=0).tolist(),
                          spacing_mm=spacing,components=count,triangles=expected),indent=2))
    return preview

def render(geometry, output):
    points = np.concatenate([v for v,_ in geometry])
    scale = 5.3
    canvas = np.zeros((int(points[:,1].max()*scale+48),int(points[:,0].max()*scale+48),3),dtype='uint8')
    canvas[:]=[244,242,236]
    screen_margin = np.array([24,24])
    tones = np.array([[110,140,170],[133,166,132],[164,133,109]])
    for (v, f),tone in zip(geometry,tones):
        coords = np.rint(v[:,:2]*scale+screen_margin).astype('int32')
        t = v[f]
        perpendicular = np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        perpendicular /= np.linalg.norm(perpendicular,axis=1)[:,None]
        facing = (perpendicular[:,2]>0).nonzero()[0]
        order = facing[np.argsort(t[facing,:,2].mean(axis=1))]
        brightness = np.clip(perpendicular@np.array([-.42,-.44,.8]),0,1)
        colors = tone*(.48+.48*brightness[:,None])
        for i in order:
            cv2.fillConvexPoly(canvas,coords[f[i]],tuple(colors[i]),lineType=cv2.LINE_AA)
    cv2.imwrite(str(output),canvas)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Arrange the three trial visual hulls as one binary STL.')
    parser.add_argument('visual_hull', type=Path, help='Directory containing the three PLY files in capture-ID subdirectories')
    parser.add_argument('stl', type=Path)
    parser.add_argument('--preview', type=Path)
    args = parser.parse_args()
    geometry = make_plate(args.visual_hull, args.stl)
    if args.preview:
        render(geometry, args.preview)
