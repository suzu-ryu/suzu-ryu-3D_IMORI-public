"""Reproduce abdominal ROI and a reversible 2-D coordinate atlas.

No color threshold is used to define the abdominal ROI. Manual landmarks are
initial estimates, not independent anatomical ground truth. See README.md.
"""
from pathlib import Path
import argparse, csv, hashlib, json, shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_erosion, map_coordinates
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.tri as mtri

HERE = Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def font(size, bold=False):
    candidates = [
        '/usr/share/fonts/opentype/noto/NotoSansCJK-' + ('Bold' if bold else 'Regular') + '.ttc',
        'C:/Windows/Fonts/meiryo.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def csvwrite(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def blend(image, mask, color, amount=.4):
    a = np.asarray(image).copy()
    a[mask] = np.rint(a[mask]*(1-amount) + np.array(color)*amount).astype(np.uint8)
    return Image.fromarray(a)

def polygon_mask(shape, polygons):
    im = Image.new('L', (shape[1], shape[0]))
    d = ImageDraw.Draw(im)
    for poly in polygons:
        d.polygon([tuple(p) for p in poly['points']], fill=255)
    return np.asarray(im) > 0

class LinearCurve:
    """Piecewise-linear curve; preserves the ordering of trimmed transects."""
    def __init__(self,t,xy):
        self.t=np.asarray(t);self.xy=np.asarray(xy)
        self.slopes=np.diff(self.xy,axis=0)/np.diff(self.t)[:,None]
    def __call__(self,t):
        t=np.asarray(t)
        return np.stack([np.interp(t,self.t,self.xy[:,j]) for j in range(2)],axis=-1)
    def derivative(self):
        def value(t):
            k=np.searchsorted(self.t,np.asarray(t),side='right')-1
            return self.slopes[np.clip(k,0,len(self.slopes)-1)]
        return value

def geometry(frame, shape, full):
    t = np.asarray(frame['station_parameters'])
    A = np.asarray(frame['side_minus'], float)
    B = np.asarray(frame['side_plus'], float)
    assert A.shape == B.shape == (len(t), 2)
    assert t[0] == 0 and t[-1] == 1 and np.all(np.diff(t) > 0)
    guide_a = PchipInterpolator(t, A, axis=0)
    guide_b = PchipInterpolator(t, B, axis=0)
    dense_t = np.linspace(0, 1, 1001)
    a, b = guide_a(dense_t), guide_b(dense_t)
    # Trim each annotated cross-section to the retained whole-body foreground.
    # The manual strip still controls which body part is eligible; no colors
    # and no global mask edits are involved. Internal mask holes remain holes.
    fraction=np.linspace(0,1,1001)
    cross=a[:,None,:]+fraction[None,:,None]*(b-a)[:,None,:]
    occupied=map_coordinates(full.astype(np.uint8),[cross[:,:,1],cross[:,:,0]],
        order=0,mode='constant',cval=0)>0
    assert np.all(occupied.any(axis=1)), 'An empty cross-section requires landmark review'
    first=occupied.argmax(axis=1)
    last=occupied.shape[1]-1-occupied[:,::-1].argmax(axis=1)
    rows=np.arange(len(dense_t))
    a,b=cross[rows,first],cross[rows,last]
    fa,fb=LinearCurve(dense_t,a),LinearCurve(dense_t,b)
    midpoint = (a+b)/2
    # The longitudinal reference must not accumulate pixel-edge zigzags.
    # Smooth the transect midpoints (101/1001 stations, cubic), while retaining
    # both limb-boundary endpoints. The exact midpoint remains lateral zero.
    c=savgol_filter(midpoint,101,3,axis=0,mode='interp')
    c+=(1-dense_t[:,None])*(midpoint[0]-c[0])+dense_t[:,None]*(midpoint[-1]-c[-1])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    u = arc / arc[-1] * 100
    # Forward derivatives in (u, v), where v is in percentage units.
    center_d = (fa.derivative()(dense_t)+fb.derivative()(dense_t))/2
    half = (b-a)/2
    half_d = (fb.derivative()(dense_t)-fa.derivative()(dense_t))/2
    d1 = center_d[:, None, :] + np.array([-1,0,1])[None,:,None]*half_d[:,None,:]
    det = d1[:,:,0]*half[:,None,1] - d1[:,:,1]*half[:,None,0]
    assert np.all(det < -1e-4), 'Folded atlas / reversed sides: review landmarks'
    assert np.linalg.norm(b-a,axis=1).min() > 3
    # Structured nonoverlapping triangles; no convex-hull extrapolation.
    mesh_v=np.linspace(-100,100,41)
    pts = (a[:,None,:]+(mesh_v[None,:,None]+100)/200*(b-a)[:,None,:]).reshape(-1,2)
    q=(np.arange(1000)[:,None]*41+np.arange(40)[None,:]).reshape(-1)
    triangles = np.vstack([np.c_[q,q+1,q+41],np.c_[q+1,q+42,q+41]])
    tri = mtri.Triangulation(pts[:,0],pts[:,1],triangles)
    ui = mtri.LinearTriInterpolator(tri, np.repeat(u,41))
    vi = mtri.LinearTriInterpolator(tri, np.tile(mesh_v,1001))
    h,w = shape
    yy,xx = np.mgrid[:h,:w]
    um = ui(xx,yy).filled(np.nan).astype(np.float32)
    vm = vi(xx,yy).filled(np.nan).astype(np.float32)
    geom = np.isfinite(um)&np.isfinite(vm)
    # Uniform-u atlas. Raster color sampling is for display, not area counts.
    un = np.linspace(0,100,401)
    vn = np.linspace(-100,100,201)
    tn = np.interp(un,u,dense_t)
    an,bn = fa(tn),fb(tn)
    sample_xy = an[:,None,:] + (vn[None,:,None]+100)/200*(bn-an)[:,None,:]
    cd = (fa.derivative()(tn)+fb.derivative()(tn))/2
    hd = (fb.derivative()(tn)-fa.derivative()(tn))/2
    hh = (bn-an)/2
    du_dt = np.interp(tn,dense_t,np.gradient(u,dense_t))
    xy_u = (cd[:,None,:]+vn[None,:,None]/100*hd[:,None,:])/du_dt[:,None,None]
    xy_v = np.broadcast_to(hh[:,None,:]/100,xy_u.shape)
    jac = np.abs(xy_u[:,:,0]*xy_v[:,:,1]-xy_u[:,:,1]*xy_v[:,:,0])
    # Round-trip inverse geometry at interior, nonedge sample locations.
    rng=np.random.default_rng(31)
    test_uv = list(zip(rng.uniform(1,99,75),rng.uniform(-95,95,75)))
    errors=[]
    for uu,vv in test_uv:
        tt=np.interp(uu,u,dense_t)
        xy=fa(tt)+(vv+100)/200*(fb(tt)-fa(tt))
        ur=float(ui(xy[0],xy[1]));vr=float(vi(xy[0],xy[1]))
        errors.append(max(abs(ur-uu),abs(vr-vv)))
    assert max(errors) < .15, f'Inverse mapping error {max(errors):.6f}: review geometry'
    return dict(fa=fa,fb=fb,t=dense_t,u=u,a=a,b=b,c=c,midpoint=midpoint,geom=geom,
        um=um,vm=vm,sample_xy=sample_xy,jac=jac,
        un=un,vn=vn,arc_px=float(arc[-1]),roundtrip_error=max(errors),
        min_width=float(np.linalg.norm(b-a,axis=1).min()))

def normalized_panel(source, mask, visible, g):
    xy = g['sample_xy'];coords=[xy[:,:,1],xy[:,:,0]]
    rgb = np.stack([map_coordinates(np.asarray(source)[:,:,j].astype(float),coords,
        order=1,mode='constant',cval=0) for j in range(3)],axis=-1)
    ok = map_coordinates(mask.astype(float),coords,order=0,mode='constant',cval=0)>0
    vis = map_coordinates(visible.astype(float),coords,order=0,mode='constant',cval=0)>0
    rgba = np.dstack([rgb.clip(0,255).astype(np.uint8),ok.astype(np.uint8)*255])
    rgb[~ok] = [238,241,245]
    rgb[ok&~vis] = .35*rgb[ok&~vis]+.65*np.array([220,80,160])
    panel = Image.new('RGB',(370,590),'white');d=ImageDraw.Draw(panel)
    # 201 columns by 401 rows; padding leaves room for exact axis ticks.
    display=Image.fromarray(rgb.astype(np.uint8)).resize((260,520),Image.Resampling.BILINEAR)
    panel.paste(display,(65,30));d.rectangle((65,30,325,550),outline='#475569',width=1)
    for u in [0,25,50,75,100]:
        y=30+u/100*520;d.line((65,y,325,y),fill='#c4d5dd',width=1)
        d.text((10,y-10),str(u)+'%',font=font(16),fill='#334155')
    for v in [-100,0,100]:
        x=65+(v+100)/200*260;d.line((x,30,x,550),fill='#c4d5dd',width=1)
        d.text((x-23,557),str(v),font=font(15),fill='#334155')
    return Image.fromarray(rgba,'RGBA'),ok,vis,panel

def draw_landmarks(source, abdomen, visible, g, frame):
    im=blend(source,abdomen,(0,225,175),.25)
    im=blend(im,abdomen&~visible,(245,50,165),.65)
    d=ImageDraw.Draw(im)
    a,b=g['a'],g['b']
    d.line([tuple(v) for v in a],fill='#ffe169',width=3)
    d.line([tuple(v) for v in b],fill='#ffe169',width=3)
    d.line([tuple(v) for v in g['c']],fill='#00edff',width=3)
    for u in [25,50,75]:
        idx=int(np.argmin(abs(g['u']-u)));d.line([tuple(a[idx]),tuple(b[idx])],fill='#00edff',width=2)
        cx,cy=g['c'][idx];d.text((cx+7,cy),str(u),font=font(13),fill='white',stroke_width=2,stroke_fill='#102538')
    d.line([tuple(a[0]),tuple(b[0])],fill='#35ff62',width=4)
    d.line([tuple(a[-1]),tuple(b[-1])],fill='#ff9c35',width=4)
    for side, raw_points, curve in [('-',frame['side_minus'],g['a']),('+',frame['side_plus'],g['b'])]:
        points=np.array([curve[int(t*1000)] for t in frame['station_parameters']])
        for i,(x,y) in enumerate(points):
            if i in [0,4]:
                color='#35ff62' if i==0 else '#ff9c35'
                rx,ry=raw_points[i]
                d.line((rx,ry,x,y),fill='white',width=1)
                d.ellipse((rx-4,ry-4,rx+4,ry+4),outline='white',width=1)
                d.ellipse((x-5,y-5,x+5,y+5),fill=color,outline='#102538',width=1)
                label=('F' if i==0 else 'H')+side
                offset=-38 if side=='-' else 8
                d.text((x+offset,y-24),label,font=font(18,True),fill=color,stroke_width=2,stroke_fill='#102538')
            else:
                d.ellipse((x-2,y-2,x+2,y+2),fill='#ffe169')
    return im

def view_panels(source,full,abdomen,landmarks,crop):
    orig=source.copy()
    body=blend(source,full,(80,230,120),.45)
    edge=full&~binary_erosion(full)
    arr=np.asarray(body).copy();arr[edge]=[30,255,100];body=Image.fromarray(arr)
    mask=Image.fromarray(np.repeat((abdomen.astype(np.uint8)*255)[:,:,None],3,axis=2))
    panels=[]
    for im in [orig,body,mask,landmarks]:
        im=im.crop(crop);im.thumbnail((370,470),Image.Resampling.LANCZOS)
        p=Image.new('RGB',(370,470),'#e8edf2');p.paste(im,((370-im.width)//2,(470-im.height)//2))
        panels.append(p)
    return panels

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--annotations',type=Path,default=HERE/'annotations.json')
    ap.add_argument('--input-dir',type=Path,default=HERE/'inputs')
    ap.add_argument('--output-dir',type=Path,default=HERE/'results')
    ap.add_argument('--full-mask-dir',type=Path,help='Directory containing FRAME_ID_candidate_mask.png files')
    ap.add_argument('--diagnostic-image-dir',type=Path,help='Directory containing FRAME_ID_diagnostic.jpg panels')
    args=ap.parse_args()
    config=json.loads(args.annotations.read_text(encoding='utf-8'))
    inp,out=args.input_dir,args.output_dir
    inp.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    metrics=[];landmark_rows=[];images=[];provenance=[];qa=[]
    for f in config['frames']:
        key=f['frame_id'];sub=out/key;sub.mkdir(exist_ok=True)
        mask_path=inp/f'{key}_full_mask.png';source_path=inp/f'{key}_source_panel.png'
        if args.full_mask_dir:
            shutil.copyfile(args.full_mask_dir/f'{key}_candidate_mask.png',mask_path)
        elif not mask_path.exists():
            archived_masks = sorted(inp.glob(f'{key}_*_mask.png'))
            if len(archived_masks) == 1:
                mask_path = archived_masks[0]
            elif archived_masks:
                raise ValueError(f'{key}: multiple input masks. Use the name {key}_full_mask.png.')
        if args.diagnostic_image_dir:
            im=Image.open(args.diagnostic_image_dir/f'{key}_diagnostic.jpg').convert('RGB')
            assert im.size==(1920,1280)
            im.crop((0,0,960,1280)).save(source_path)
        source=Image.open(source_path).convert('RGB');full=np.array(Image.open(mask_path).convert('L'))>0
        assert source.size==(full.shape[1],full.shape[0])==(960,1280)
        mask_hash_before=sha(mask_path)
        g=geometry(f,full.shape,full)
        abdomen=full & g['geom']
        excluded=polygon_mask(full.shape,f['visibility_exclusion_polygons']) & abdomen
        visible=abdomen & ~excluded
        for name,m in [('abdomen_mask',abdomen),('visibility_exclusion_mask',excluded),('visible_abdomen_mask',visible)]:
            Image.fromarray(m.astype(np.uint8)*255).save(sub/f'{key}_{name}.png')
        for m in [g['um'],g['vm']]:m[~abdomen]=np.nan
        normalized,valid_norm,visible_norm,norm_panel=normalized_panel(source,abdomen,visible,g)
        normalized.save(sub/f'{key}_normalized_abdomen.png')
        Image.fromarray(visible_norm.astype(np.uint8)*255).save(sub/f'{key}_normalized_visible_mask.png')
        np.savez_compressed(sub/f'{key}_coordinate_maps.npz',
            longitudinal_percent=g['um'],lateral_percent=g['vm'],
            sample_xy=g['sample_xy'].astype(np.float32),
            normalized_u_percent=g['un'],normalized_v_percent=g['vn'],
            area_jacobian_px2_per_percent2=g['jac'].astype(np.float32),
            normalized_roi_mask=valid_norm,normalized_visible_mask=visible_norm)
        axis=[]
        for j in range(0,len(g['u']),2):
            axis.append(dict(u_percent=float(g['u'][j]),x=float(g['c'][j,0]),y=float(g['c'][j,1]),
                lateral_zero_x=float(g['midpoint'][j,0]),lateral_zero_y=float(g['midpoint'][j,1]),
                minus_x=float(g['a'][j,0]),minus_y=float(g['a'][j,1]),
                plus_x=float(g['b'][j,0]),plus_y=float(g['b'][j,1]),
                width_px=float(np.linalg.norm(g['b'][j]-g['a'][j]))))
        csvwrite(sub/f'{key}_axis.csv',axis)
        for side,points in [('-',f['side_minus']),('+',f['side_plus'])]:
            for j,point in enumerate(points):
                label=('F' if j==0 else 'H' if j==4 else 'side'+str(j))+side
                landmark_rows.append(dict(frame_id=key,individual_label=f['individual_label'],landmark=label,
                    x_px=point[0],y_px=point[1],station_t=f['station_parameters'][j],
                    annotation_method=f['annotation_method'],review_status=f['landmark_review_status'],
                    review_tolerance_px=f['review_tolerance_px']))
        for side,points in [('-',g['a']),('+',g['b'])]:
            for j,label in [(0,'F'),(-1,'H')]:
                point=points[j]
                landmark_rows.append(dict(frame_id=key,individual_label=f['individual_label'],landmark=label+side+'_ROI',
                    x_px=float(point[0]),y_px=float(point[1]),station_t=0 if j==0 else 1,
                    annotation_method='manual_transect_clipped_to_full_mask',review_status=f['landmark_review_status'],
                    review_tolerance_px=f['review_tolerance_px']))
        over=draw_landmarks(source,abdomen,visible,g,f);over.save(sub/f'{key}_landmarks_overlay.jpg',quality=95)
        # Same spatial crop for all four columns, isotropic scaling.
        yy,xx=np.where(full);crop=(max(0,int(xx.min())-45),max(70,int(yy.min())-45),
            min(960,int(xx.max())+45),min(1280,int(yy.max())+45))
        panels=view_panels(source,full,abdomen,over,crop)
        bounds=np.vstack([g['a'],g['b']])
        lo=bounds.min(axis=0);hi=bounds.max(axis=0)
        detail_crop=(max(0,int(lo[0])-70),max(70,int(lo[1])-70),
            min(960,int(hi[0])+70),min(1280,int(hi[1])+70))
        detail_panels=view_panels(source,full,abdomen,over,detail_crop)
        coverage=100*abdomen.sum()/g['geom'].sum()
        metrics.append(dict(frame_id=key,individual_id=f['individual_id'],individual_label=f['individual_label'],
            time_after_hammer_s=f['time_after_hammer_s'],whole_mask_px=int(full.sum()),
            abdomen_px=int(abdomen.sum()),visible_abdomen_px=int(visible.sum()),excluded_px=int(excluded.sum()),
            full_mask_fill_of_clipped_strip_pct=round(coverage,3),
            geometric_axis_length_px=round(g['arc_px'],3),
            review_status=f['landmark_review_status'],island_statistics='EXCLUDED_METHOD_VALIDATION_ONLY'))
        # Geometric validation does not prove anatomical accuracy.
        checks=dict(frame_id=key,abdomen_subset_of_full_mask=bool(np.all(~abdomen|full)),
            source_full_mask_unchanged=sha(mask_path)==mask_hash_before,
            pixel_count_positive=int(abdomen.sum())>0,
            coordinates_finite_in_roi=bool(np.all(np.isfinite(g['um'][abdomen])) and np.all(np.isfinite(g['vm'][abdomen]))),
            u_range_valid=bool(np.all((g['um'][abdomen]>=-.001)&(g['um'][abdomen]<=100.001))),
            v_range_valid=bool(np.all((g['vm'][abdomen]>=-100.001)&(g['vm'][abdomen]<=100.001))),
            inverse_forward_max_error_percent=round(g['roundtrip_error'],6),
            atlas_nonfolding=True,independent_anatomical_validation=False)
        assert all(checks[k] for k in ['abdomen_subset_of_full_mask','source_full_mask_unchanged','pixel_count_positive',
            'coordinates_finite_in_roi','u_range_valid','v_range_valid','atlas_nonfolding'])
        qa.append(checks)
        provenance.append(dict(frame_id=key,source_image_sha256=sha(source_path),
            full_mask_sha256=mask_hash_before,source_image_kind='SOURCE_IMAGE_PANEL'))
        images.append((f,panels,norm_panel,detail_panels))
    csvwrite(out/'frame_summary.csv',metrics);csvwrite(out/'landmarks.csv',landmark_rows);csvwrite(out/'geometry_checks.csv',qa)
    (out/'provenance.json').write_text(json.dumps(dict(annotations_sha256=sha(args.annotations),frames=provenance),ensure_ascii=False,indent=2))
    def board(rows,path,detail=False):
        W=1540;rh=555
        im=Image.new('RGB',(W,135+rh*len(rows)+70),'white');d=ImageDraw.Draw(im)
        d.text((22,12),'腹部ROI・体軸・基準点の比較'+('（腹部拡大）' if detail else ''),font=font(30,True),fill='#142d40')
        d.text((22,57),'目視による暫定基準点。4個体は手法検証用。元画像には診断画像の原画像パネルを使用した。',font=font(18),fill='#44576b')
        for j,title in enumerate(['元画像パネル','全身マスク','全身マスクから切り出した腹部','基準点・体軸・評価除外部']):
            d.text((22+j*380,100),title,font=font(19,True),fill='#20394d')
        for i,(f,panels,npanel,detail_panels) in enumerate(rows):
            if detail:panels=detail_panels
            y=135+i*rh
            d.rectangle((12,y,W-12,y+rh-5),fill='#f5f7fa')
            d.text((24,y+6),f"{f['individual_label']} ｜ {f['frame_id']} ｜ 打撃音から +{f['time_after_hammer_s']}秒",font=font(22,True),fill='#142d40')
            for j,p in enumerate(panels):im.paste(p,(20+j*380,y+42))
            tags=[]
            if f['visibility_exclusion_polygons']:tags.append('桃色＝重なり・反射の評価除外候補')
            if f['review_tolerance_px']>=10:tags.append('ぼけ／基準点の不確かさあり')
            d.text((25,y+516),' ／ '.join(tags) or '付け根・側縁の位置は独立した確認が必要',font=font(17),fill='#825127')
        d.text((22,im.height-56),'緑 F− / F＋：前肢側0%　橙 H− / H＋：後肢側100%　水色：幾何学的体軸　黄：胴の側縁',font=font(19),fill='#233e50')
        d.text((22,im.height-29),'白丸＝指定基準点、色丸＝全身マスク内の断面端。− / ＋は頭を上にした画像の左右（解剖学的な左右は未確定）。',font=font(17),fill='#44576b')
        im.save(path,quality=94)
    reps=[v for v in images if v[0]['representative']]
    reps.sort(key=lambda r:['1667a048','9b3f179f','dc64d463','0e40fefa'].index(r[0]['individual_id']))
    board(reps,out/'four_individuals_abdomen_review.jpg')
    board(reps,out/'four_individuals_abdomen_detail.jpg',detail=True)
    board(images,out/'all_11_frames_abdomen_review.jpg')
    im=Image.new('RGB',(1540,765),'white');d=ImageDraw.Draw(im)
    d.text((20,12),'腹部座標の正規化',font=font(30,True),fill='#142d40')
    d.text((20,58),'頭側0% → 尾側100% ／ 左右 −100% → ＋100% ／ 桃色は模様評価の除外候補',font=font(19),fill='#44576b')
    for j,(f,panel,norm_panel,detail_panels) in enumerate(reps):
        d.text((20+j*380,100),f['individual_label']+'  '+f['frame_id'],font=font(18,True),fill='#233e50')
        im.paste(norm_panel,(10+j*380,135))
    d.text((20,728),'形をそろえた表示は面積を変形します。黒斑面積率は元画像の腹部／可視マスク内で集計します。',font=font(20),fill='#825127')
    im.save(out/'four_individuals_normalized_preview.jpg',quality=95)
    print(json.dumps(dict(frames=len(metrics),representatives=len(reps),checks='PASS_GEOMETRY_ONLY',
        maximum_roundtrip_error_percent=max(q['inverse_forward_max_error_percent'] for q in qa),
        results_directory=str(out)),ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
