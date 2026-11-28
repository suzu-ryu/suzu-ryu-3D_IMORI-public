"""Process 4-camera videos, using cam1 for the abdominal pattern."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from statistics import fmean, stdev
import subprocess

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from abdomen_geometry import geometry, polygon_mask, normalized_panel, draw_landmarks, font
from abdomen_pattern_analysis import METRICS, extract, evaluate_repeatability, save_mask, write_csv

HERE = Path(__file__).resolve().parent
CAL = '2aed3e7c'
CAMERAS = range(1, 5)
PROJECTED_METRICS = (
    'abdominal_axis_projected_mm', 'abdominal_projected_area_mm2',
    'visible_projected_area_mm2', 'black_candidate_projected_mm2',
    'black_candidate_area_weighted_pct',
)
SUMMARY_METRICS = (*METRICS, 'visible_pct', *PROJECTED_METRICS)


def mean_by_individual(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row['individual_id'], []).append(row)

    summaries = []
    variation = []
    for individual_id, group in groups.items():
        summary = dict(
            individual_id=individual_id,
            individual_label=group[0]['individual_label'],
            n_frames=len(group),
            sample_role=group[0]['sample_role'],
            aggregation='arithmetic_mean_of_all_selected_frames',
            n_frames_with_projection=sum(row['abdominal_axis_projected_mm'] is not None for row in group),
            n_partially_visible_frames=sum('PARTIAL_VISIBILITY' in row['quality_flags'].split('|') for row in group),
        )
        for metric in SUMMARY_METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            all_present = len(values) == len(group)
            mean = fmean(values) if all_present else None
            summary[metric] = mean
            variation.append(dict(individual_id=individual_id,individual_label=summary['individual_label'],
                metric=metric,n_selected=len(group),n_valid=len(values),mean=mean,
                sd=stdev(values) if all_present and len(values)>1 else None,
                minimum=min(values) if values else None,maximum=max(values) if values else None))
        summaries.append(summary)
    return summaries, variation


def video(folder, session, camera):
    return folder / f'RS_af54f74f_{session}_cam{camera}.MP4'


def command(*args):
    return subprocess.check_output(args)


def video_times(path):
    data = json.loads(command('ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(path)))
    return np.array([float(f['best_effort_timestamp_time']) for f in data['frames']])


def get_frame(path, number):
    data = command('ffmpeg','-v','error','-i',str(path),'-vf',f'select=eq(n\\,{number})',
                   '-frames:v','1','-f','image2pipe','-c:v','png','-threads','1','-')
    return Image.open(BytesIO(data)).convert('RGB')


def near_frame(path, t):
    pts = video_times(path)
    i = int(np.argmin(abs(pts-t)))
    return get_frame(path,i),i,float(pts[i])


def audio_peak(path):
    data = json.loads(command('ffprobe','-v','error','-select_streams','a:0',
        '-show_entries','stream=start_time','-of','json',str(path)))
    start = float(data['streams'][0]['start_time'])
    pcm = np.frombuffer(command('ffmpeg','-v','error','-i',str(path),'-map','0:a:0',
        '-ac','1','-ar','8000','-f','f32le','-'),dtype=np.float32)
    d = np.diff(pcm)
    rms = np.sqrt(np.mean(d[:len(d)//80*80].reshape(-1,80)**2,axis=1))
    t = start + (np.arange(len(rms))+.5)/100
    window = (t>=.55)&(t<=1.35)
    peak = np.flatnonzero(window)[np.argmax(rms[window])]
    return float(t[peak]), float(rms[peak]/max(np.median(rms[window]),1e-12))


def edge(image, positions, low, high):
    gradient = np.linalg.norm(np.diff(image[low:high+1,positions],axis=0),axis=2)
    peaks = gradient.argmax(axis=0) + low + .5
    line = np.polyfit(positions,peaks,1)
    for _ in range(3):
        keep = np.abs(peaks-np.polyval(line,positions))<2.5
        if keep.sum()<20: raise ValueError('Too few reliable block edge points')
        line = np.polyfit(positions[keep],peaks[keep],1)
    return line


def intersection(horizontal, vertical):
    a,b = horizontal
    c,d = vertical
    x = (c*b+d)/(1-a*c)
    return [x,a*x+b]


def project(h, points):
    xy = np.asarray(points, dtype=np.float64).reshape(-1,1,2)
    return cv.perspectiveTransform(xy,h).reshape(-1,2)


def calibration(folder, out):
    path = video(folder,CAL,1)
    im,_,pts = near_frame(path,1.4)
    g = np.asarray(im).astype(float)
    t = edge(g,np.arange(327,530),332,360)
    b = edge(g,np.arange(339,530),1248,1279)
    l = edge(g.transpose(1,0,2),np.arange(615,990),54,82)
    r = edge(g.transpose(1,0,2),np.arange(615,990),776,810)
    corners = np.array([intersection(t,l),intersection(t,r),intersection(b,r),intersection(b,l)])
    plane = [[0,0],[89,0],[89,110],[0,110]]
    H = cv.getPerspectiveTransform(corners.astype('float32'),np.float32(plane))
    p = cv.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
    detector = cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50),p)
    overlay = np.asarray(im).copy()
    cv.polylines(overlay,[corners.round().astype(np.int32)],True,(75,255,100),3)
    detector_rows, marker_summary = [], []
    for cam in CAMERAS:
        cap = cv.VideoCapture(str(video(folder,CAL,cam)))
        seen = {}
        sampled = 0
        i = 0
        while True:
            ok,frame = cap.read()
            if not ok: break
            if i>=5 and i%5==0:
                sampled+=1
                points,ids,_ = detector.detectMarkers(cv.cvtColor(frame,cv.COLOR_BGR2GRAY))
                if ids is not None:
                    for q,marker in zip(points,ids.ravel()):
                        seen.setdefault(int(marker),[]).append(q.reshape(4,2))
            i+=1
        cap.release()
        for marker, arrays in sorted(seen.items()):
            median = np.median(arrays,axis=0)
            displacement = np.max(np.linalg.norm(np.asarray(arrays)-median,axis=2))
            marker_summary.append(dict(camera=cam,marker_id=marker,detected=len(arrays),sampled_frames=sampled,max_corner_displacement_px=displacement))
            if cam==1:
                mm = project(H,median)
                lengths = np.linalg.norm(np.roll(mm,-1,axis=0)-mm,axis=1)
                for j,(xy,uv,dist) in enumerate(zip(median,mm,lengths)):
                    detector_rows.append(dict(marker_id=marker,corner_index=j,x_px=xy[0],y_px=xy[1],x_mm=uv[0],y_mm=uv[1],edge_to_next_mm=dist))
                cv.polylines(overlay,[median.round().astype(np.int32)],True,(255,182,40),2)
    errors = np.array([r['edge_to_next_mm'] for r in detector_rows])
    assert len(errors)==16
    assert np.max(abs(project(H,corners)-plane))<1e-4
    write_csv(out/'calibration_marker_detection.csv',marker_summary)
    write_csv(out/'cam1_marker_corners.csv',detector_rows)
    audit = dict(camera=1,calibration_video=path.name,frame_pts_s=pts,frame_size_px=im.size,
        face_mm=[89,110],black_edge_nominal_mm=18,corners_px=corners.tolist(),matrix_px_to_mm=H.tolist(),
        marker_edges_range_mm=[float(errors.min()),float(errors.max())],
        marker_edge_rms_vs_18_mm=float(np.sqrt(np.mean((errors-18)**2))))
    (out/'cam1_calibration.json').write_text(json.dumps(audit,indent=2))
    Image.fromarray(overlay).save(out/'cam1_calibration_review.jpg',quality=95)
    return H,im


def background_features(image):
    rgb = np.asarray(image)
    allowed = np.zeros(rgb.shape[:2],np.uint8)
    allowed[:275,35:910]=255
    allowed[:,813:950]=255
    # Excludes the mobile die and its vicinity in all three videos.
    allowed[:305,210:460]=0
    return cv.SIFT_create(nfeatures=2000,contrastThreshold=.019).detectAndCompute(
        cv.cvtColor(rgb,cv.COLOR_RGB2GRAY),allowed)


def transfer(calibration_image, image, guide):
    k0,d0 = background_features(calibration_image)
    k1,d1 = background_features(image)
    matches = [m for pair in cv.BFMatcher().knnMatch(d0,d1,k=2)
               if len(pair)==2 for m,n in [pair] if m.distance<.74*n.distance]
    if len(matches)<12:
        return dict(transfer_status='WITHHELD_FEW_MATCHES',registration_inliers=len(matches))
    x = np.array([k0[m.queryIdx].pt for m in matches])
    y = np.array([k1[m.trainIdx].pt for m in matches])
    M,mask = cv.estimateAffinePartial2D(x,y,ransacReprojThreshold=3)
    if M is None:
        return dict(transfer_status='WITHHELD_ALIGNMENT_FAILED',registration_inliers=0)
    good = mask.ravel()>0
    residual = np.linalg.norm(cv.transform(x[good,None,:],M).reshape(-1,2)-y[good],axis=1)
    delta = np.linalg.norm(cv.transform(guide[:,None,:],M).reshape(-1,2)-guide,axis=1)
    effective = int(good.sum())>=20 and np.ptp(x[good,0])>=400 and np.median(residual)<1.2 and max(delta)<=2
    return dict(transfer_status='CONDITIONAL_SAME_VIEW' if effective else 'WITHHELD_ALIGNMENT_DIFFERENCE',
        registration_inliers=int(good.sum()),registration_residual_median_px=float(np.median(residual)),
        estimated_shift_at_abdomen_max_px=float(max(delta)))


def correction_features(image, reference=False):
    rgb = np.asarray(image)
    allowed = None
    if reference:
        yy, xx = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
        # The block and red die move between recordings. Use only exposed
        # textured background around the block in the calibration image.
        rim = (yy < 312) | ((xx > 822) & (xx < 945)) | ((xx > 8) & (xx < 45))
        die = (xx > 190) & (xx < 500) & (yy < 335)
        allowed = (rim & ~die & (xx > 10) & (xx < 950) & (yy > 15) & (yy < 1268)).astype(np.uint8)*255
    detector = cv.SIFT_create(nfeatures=5000,contrastThreshold=.008)
    return detector.detectAndCompute(cv.cvtColor(rgb,cv.COLOR_RGB2GRAY),allowed)


def corrected_projection(H, reference_features, image, guide):
    k0, d0 = reference_features
    k1, d1 = correction_features(image)
    if d0 is None or d1 is None or len(d1)<2:
        return None, None, {}
    matched = cv.BFMatcher().knnMatch(d0,d1,k=2)
    pairs = [m for candidates in matched if len(candidates)==2
             for m,n in [candidates] if m.distance < .72*n.distance]
    x = np.array([k0[m.queryIdx].pt for m in pairs]).reshape(-1,2)
    y = np.array([k1[m.trainIdx].pt for m in pairs]).reshape(-1,2)
    top = x[:,1]<312
    holdout = ~top
    stats = dict(correction_train_matches=int(top.sum()),correction_holdout_matches=int(holdout.sum()))
    if top.sum()<40 or np.ptp(x[top,0])<500 or holdout.sum()<8:
        return None, None, stats
    fit, inliers = cv.estimateAffinePartial2D(x[top],y[top],ransacReprojThreshold=2.2)
    if fit is None:
        return None, None, stats
    M = np.vstack([fit,[0,0,1]])
    error = np.linalg.norm(project(M,x)-y,axis=1)
    scale = float(np.hypot(fit[0,0],fit[1,0]))
    rotation = float(np.degrees(np.arctan2(fit[1,0],fit[0,0])))
    shift = float(np.linalg.norm(project(M,guide)-guide,axis=1).max())
    stats.update(correction_train_inliers=int(inliers.sum()),correction_train_median_px=float(np.median(error[top])),
        correction_holdout_median_px=float(np.median(error[holdout])),
        correction_holdout_p90_px=float(np.quantile(error[holdout],.90)),
        correction_scale=scale,correction_rotation_deg=rotation,correction_shift_at_abdomen_px=shift)
    accepted = (inliers.mean()>=.8 and stats['correction_train_median_px']<=1
        and stats['correction_holdout_median_px']<=1.5 and stats['correction_holdout_p90_px']<=3
        and .99<=scale<=1.01 and abs(rotation)<=2 and shift<=20)
    if not accepted:
        return None, None, stats
    stats['correction_cal_to_video_matrix'] = json.dumps(M.tolist(),separators=(',',':'))
    # An affine fit is a sensitivity check, not an independent scale reading.
    affine,_ = cv.estimateAffine2D(x,y,ransacReprojThreshold=2.2)
    alternative = H @ np.linalg.inv(np.vstack([affine,[0,0,1]])) if affine is not None else None
    return H @ np.linalg.inv(M), alternative, stats


def whole_candidate(im, bg, annotation, geom):
    rgb = np.asarray(im)
    x0,y0,x1,y1 = annotation['box']
    roi = rgb[y0:y1,x0:x1].copy()
    background = np.asarray(bg)[y0:y1,x0:x1]
    lab = cv.cvtColor(roi,cv.COLOR_RGB2LAB).astype(np.float32)
    lb = cv.cvtColor(background.copy(),cv.COLOR_RGB2LAB).astype(np.float32)
    d = np.linalg.norm(lab-lb,axis=2)
    # Image-guided GrabCut. The original ROI guides are supplied by hand.
    seed = np.full(d.shape,cv.GC_PR_BGD,dtype=np.uint8)
    seed[d<11] = cv.GC_BGD
    seed[d>32] = cv.GC_PR_FGD
    local = geom[y0:y1,x0:x1]
    seed[local] = cv.GC_PR_FGD
    core = cv.erode(local.astype(np.uint8),cv.getStructuringElement(cv.MORPH_ELLIPSE,(17,17)))>0
    seed[core] = cv.GC_FGD
    cv.grabCut(roi,seed,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),
               3,cv.GC_INIT_WITH_MASK)
    _,labels,_,_ = cv.connectedComponentsWithStats((seed%2).astype(np.uint8),8)
    votes = np.bincount(labels[core])
    votes[0] = 0
    main = (labels==votes.argmax()) if votes.max() else np.zeros_like(local)
    result = np.zeros(rgb.shape[:2],bool)
    result[y0:y1,x0:x1] = main
    return result


def metric_mm(H, geom, abdomen, visible, black):
    y,x = np.nonzero(abdomen)
    # Exact local area scale of the planar homography, evaluated at pixel centers.
    w = H[2,0]*x+H[2,1]*y+H[2,2]
    weights = abs(np.linalg.det(H)/w**3)
    points = project(H,geom['c'])
    return dict(abdominal_axis_projected_mm=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),
        abdominal_projected_area_mm2=float(weights.sum()),visible_projected_area_mm2=float(weights[visible[y,x]].sum()),
        black_candidate_projected_mm2=float(weights[black[y,x]].sum()),
        black_candidate_area_weighted_pct=float(100*weights[black[y,x]].sum()/weights[visible[y,x]].sum()))


def compose_panel(path, rows, labels, header):
    w,h=275,275
    im=Image.new('RGB',(w*len(labels),75+h*len(rows)),'#edf2f5')
    draw=ImageDraw.Draw(im)
    draw.text((12,6),header,font=font(24,True),fill='#20364b')
    for j,label in enumerate(labels):
        draw.text((j*w+12,45),label,font=font(15,True),fill='#20364b')
    for i,(what,panels) in enumerate(rows):
        y=75+i*h
        draw.text((12,y+3),what,font=font(15,True),fill='#20364b')
        for j,panel in enumerate(panels):
            p=panel.copy()
            p.thumbnail((w-12,h-33))
            im.paste(p,(j*w+(w-p.width)//2,y+26+(h-30-p.height)//2),p if p.mode=='RGBA' else None)
    im.save(path,quality=95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reviewed-masks',type=Path,
                        help='Optional directory of reviewed FRAME_ID_black_mask.png files')
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    root_frames=out/'frames'; root_frames.mkdir(exist_ok=True)
    spots_dir=out/'black_pattern_candidates'; spots_dir.mkdir(exist_ok=True)
    repeated=out/'repeatability'; repeated.mkdir(exist_ok=True)
    H,cal_image=calibration(args.videos,out)
    reference_features=correction_features(cal_image,reference=True)
    annotations=json.loads((HERE/'annotations.json').read_text(encoding='utf-8'))['frames']
    pairs = dict.fromkeys(f['individual_id'] for f in annotations)
    sync_rows,frame_rows,all_spots,regions=[],[],[],[]
    geometry_rows = []
    atlases={}
    synced, reviews=[],{}
    correction_rows, inventory = [], []
    def count_frames(key, stamps):
        for camera,t in stamps.items():
            inventory.append(dict(recording=key,camera=f'cam{camera}',frames=len(t),
                start_pts_s=t[0],end_pts_s=t[-1],median_fps=1/np.median(np.diff(t))))

    count_frames(CAL,{c:video_times(video(args.videos,CAL,c)) for c in CAMERAS})
    fixed_threshold_rows=[]
    for key in pairs:
        paths={c:video(args.videos,key,c) for c in CAMERAS}
        stamps={c:video_times(p) for c,p in paths.items()}
        count_frames(key,stamps)
        hits={c:audio_peak(p) for c,p in paths.items()}
        bg,_,_=near_frame(paths[1],.6)
        color_inputs=[]
        for c,(hit,snr) in hits.items():
            sync_rows.append(dict(individual_id=key,camera=c,knock_pts_s=hit,shift_vs_cam1_s=hit-hits[1][0],peak_over_local_median=snr))
        for f in [f for f in annotations if f['individual_id']==key]:
            name=f['frame_id']
            where=root_frames/name;where.mkdir(exist_ok=True)
            pts1=stamps[1][int(np.argmin(abs(stamps[1]-f['time_s'])))]
            f['time_after_hammer_s']=float(pts1-hits[1][0])
            views, selected_pts = {}, {}
            for cam,p in paths.items():
                target=pts1+hits[cam][0]-hits[1][0]
                choices=stamps[cam]
                idx=int(np.argmin(abs(choices-target)))
                selected_pts[f'cam{cam}_pts_s']=float(choices[idx])
                selected_pts[f'cam{cam}_frame']=idx
                selected_pts[f'cam{cam}_residual_to_sync_target_ms']=1000*float(choices[idx]-target)
                if f['representative'] or cam==1:
                    views[cam]=get_frame(p,idx)
                    views[cam].save(where/f'cam{cam}_preview.jpg',quality=92)
            im=views[1]
            shape=(im.height,im.width)
            manual=geometry(f,shape,np.ones(shape,bool))
            full=whole_candidate(im,bg,f,manual['geom'])
            guide=manual['geom']
            fraction=100*(full&guide).sum()/guide.sum()
            try:
                g=geometry(f,shape,full)
                mask_method='GUIDED_GRABCUT_LANDMARK_ROI'
                ab=full & g['geom']
            except (AssertionError,RuntimeError,ValueError) as exc:
                # Maintain the explicit anatomical guide when mask-bound tracing
                # makes the coordinate grid invalid; log and expose the fallback.
                g=manual
                ab=full & guide
                mask_method='GUIDED_GRABCUT_FIXED_ABDOMEN_GRID'
                (where/'geometry_fallback.txt').write_text(str(exc)+'\n',encoding='utf-8')
            assert ab.any() and np.all(~ab|full)
            visible=ab & ~polygon_mask(shape,f['visibility_exclusion_polygons'])
            normalized,ok,vis,_=normalized_panel(im,ab,visible,g)
            for station in range(0,len(g['u']),10):
                minus_x,minus_y = g['a'][station]
                plus_x,plus_y = g['b'][station]
                axis_x,axis_y = g['c'][station]
                geometry_rows.append(dict(frame_id=name,u_percent=g['u'][station],
                    minus_x_px=minus_x,minus_y_px=minus_y,plus_x_px=plus_x,plus_y_px=plus_y,
                    axis_x_px=axis_x,axis_y_px=axis_y))
            maps=dict(longitudinal_percent=np.where(ab,g['um'],np.nan),
                lateral_percent=np.where(ab,g['vm'],np.nan),sample_xy=g['sample_xy'].astype(np.float32),
                normalized_roi_mask=ok,normalized_visible_mask=vis,
                area_jacobian_px2_per_percent2=g['jac'].astype(np.float32))
            np.savez_compressed(where/'geometry.npz',**maps)
            normalized.save(where/'normalized_abdomen.png')
            for stem,m in [('whole_candidate',full),('abdomen',ab),('visible_abdomen',visible)]:
                save_mask(where/f'{stem}.png',m)
            m,ss,reg,black_atlas,support,black=extract(name,im,ab,visible,maps,f,spots_dir,args.reviewed_masks)
            edges=np.vstack([g['a'][::25],g['b'][::25]])
            verification=transfer(cal_image,im,edges)
            # Metric scale is provisional even for matches: no independent test
            # object at the actual skin surface, and residual optical error.
            mm=dict.fromkeys(PROJECTED_METRICS)
            if verification['transfer_status']=='CONDITIONAL_SAME_VIEW':
                mm=metric_mm(H,g,ab,visible,black)
            elif verification['transfer_status']=='WITHHELD_ALIGNMENT_DIFFERENCE':
                corrected, alternative, diagnosis=corrected_projection(H,reference_features,im,edges)
                if corrected is not None:
                    verification['transfer_status']='PROVISIONAL_BACKGROUND_REGISTRATION'
                    mm=metric_mm(corrected,g,ab,visible,black)
                    if alternative is not None:
                        alt=metric_mm(alternative,g,ab,visible,black)
                        for field in ('abdominal_axis_projected_mm','abdominal_projected_area_mm2'):
                            diagnosis[field+'_affine_minus_similarity']=alt[field]-mm[field]
                correction_rows.append(dict(frame_id=name,transfer_status=verification['transfer_status'],**diagnosis))
            m.update(selected_pts)
            m.update(dict(transfer_status=None,registration_inliers=None,registration_residual_median_px=None,
                          estimated_shift_at_abdomen_max_px=None))
            m.update(verification)
            m.update(mm,anatomical_mask_method=mask_method,
                     segmentation_coverage_of_side_guides_pct=float(fraction),whole_candidate_px=int(full.sum()),
                     annotations=f['notes'])
            channels=np.asarray(im).astype(np.int16)
            scores = (channels[:,:,0]-channels[:,:,2])[visible]
            color_inputs.append((m,scores,f['representative']))
            all_spots.extend(ss);regions.extend(reg);frame_rows.append(m)
            atlases[name]=(black_atlas,support)
            loc=np.argwhere(ab)
            xa=max(0,int(loc[:,1].min())-63); xb=min(im.width,int(loc[:,1].max())+64)
            ya=max(0,int(loc[:,0].min())-52); yb=min(im.height,int(loc[:,0].max())+53)
            box=(xa,ya,xb,yb)
            diff=np.array(im)
            diff[black] = np.rint(.52*diff[black]+.48*np.array([0,230,247])).astype(np.uint8)
            diff[ab & ~visible] = [255,102,167]
            skeleton=draw_landmarks(im,ab,visible,g,f)
            annotation_panel=skeleton.crop(box)
            annotation_panel.save(where/'abdomen_landmarks.jpg',quality=94)
            reviews.setdefault(key,[]).append((f'{f["individual_label"]}  {name}  |  {m["black_pct"]:.1f}%',
                [im.crop(box),annotation_panel,Image.fromarray(diff).crop(box),normalized]))
            if f['representative']:
                outim=np.array(im)
                boundary=full&~(cv.erode(full.astype(np.uint8),np.ones((3,3),np.uint8))>0)
                outim[boundary]=[80,255,120]
                Image.fromarray(outim).save(where/'whole_candidate_review.jpg',quality=93)
                synced.append((f'{f["individual_label"]}  {name}  |  cam1 {pts1:.3f} sec',
                  [views[c] for c in CAMERAS]))
        cutoff=next(m['score_cutoff_rb'] for m,_,rep in color_inputs if rep)
        for m,values,rep in color_inputs:
            ratio=float(100*(values<=cutoff).mean())
            otsu_ratio=float(100*(values<=m['score_cutoff_rb']).mean())
            fixed_threshold_rows.append(dict(individual_id=key,frame_id=m['frame_id'],
                 threshold_from_representative=cutoff,framewise_otsu_pct=otsu_ratio,
                 same_individual_fixed_threshold_pct=ratio,difference_pp=ratio-otsu_ratio))
    write_csv(out/'audio_sync.csv',sync_rows)
    write_csv(out/'source_frames.csv',inventory)
    if correction_rows:
        fields=list(dict.fromkeys(k for row in correction_rows for k in row))
        write_csv(out/'calibration_background_registration.csv',correction_rows,fields)
    write_csv(out/'frame_results.csv',frame_rows)
    write_csv(out/'axis_and_boundaries.csv',geometry_rows)
    write_csv(out/'longitudinal_bands.csv',regions)
    write_csv(out/'same_individual_fixed_cutoff.csv',fixed_threshold_rows)
    write_csv(out/'black_pattern_candidates'/'spot_components.csv',all_spots)
    evaluate_repeatability(frame_rows,atlases,repeated)
    summaries, variation = mean_by_individual(frame_rows)
    write_csv(out/'individual_summary.csv',summaries)
    write_csv(out/'individual_mean_sd.csv',variation)
    for key,panels in reviews.items():
        compose_panel(out/f'abdomen_review_{key}.jpg',panels,
            ['Cam1 close-up','Abdominal landmarks and axis','Black candidate in cyan','Straightened abdomen'],
            'Japanese sword-tail newt | selected abdomen frames')
    compose_panel(out/'synchronized_four_views.jpg',synced,['Cam1 | ventral','Cam2 | side','Cam3 | side','Cam4 | dorsal'],
        'Four synchronized views | one reference frame per individual')


if __name__=='__main__':
    main()
