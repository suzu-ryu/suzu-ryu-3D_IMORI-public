"""New four-camera session. Requires OpenCV with ArUco, SciPy, PIL, NumPy, matplotlib, ffmpeg."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

from analyze_session import (audio_peak, compose_panel, edge, intersection, mean_by_individual,
    metric_mm, project, video_times, whole_candidate)
from abdomen_geometry import geometry, normalized_panel, draw_landmarks
from abdomen_pattern_analysis import extract, save_mask, evaluate_repeatability, write_csv
from template_registration import checked_similarity

cv.setNumThreads(2)
SOURCE = Path(__file__).resolve().parent
CAMERAS = range(1, 5)

def png(mask_path, img):
    cv.imwrite(str(mask_path), img)

def rgb(im):
    return Image.fromarray(cv.cvtColor(im, cv.COLOR_BGR2RGB))

class Session:
    def __init__(self,input_path,out):
        self.config=json.loads((SOURCE/'session_config.json').read_text())
        self.out=out
        self.paths={}
        self.stamps={}
        self.caps={}
        expected={(k,c) for k in [*self.config['groups'],self.config['calibration_id']] for c in CAMERAS}
        for p in sorted(input_path.glob('*.MP4')):
            _,_,key,cam=p.stem.split('_')
            k=(key,int(cam[-1]))
            if k not in expected:
                continue
            assert k not in self.paths
            self.paths[k]=p
            self.stamps[k]=video_times(p)
        assert set(self.paths)==expected

    @lru_cache(maxsize=24)
    def image(self,key,cam,frame):
        if (key,cam) not in self.caps:
            self.caps[key,cam]=cv.VideoCapture(str(self.paths[key,cam]))
        cap=self.caps[key,cam]
        cap.set(cv.CAP_PROP_POS_FRAMES,frame)
        ok,bgr=cap.read()
        if not ok:
            raise ValueError(f'Failed to read {key}, cam{cam} frame {frame}')
        return bgr

    def write_inventory(self):
        out=[]
        for k,p in self.paths.items():
            pts=self.stamps[k]
            out.append(dict(recording=k[0],camera=k[1],filename=p.name,byte_count=p.stat().st_size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),frames=len(pts),start_pts_s=pts[0],
                end_pts_s=pts[-1],median_fps=1/np.median(np.diff(pts))))
        write_csv(self.out/'source_frames.csv',out)

def align(calibration,bg,rectangles):
    h,w=calibration.shape[:2]
    mask=np.zeros((h,w),np.uint8)
    for x0,y0,x1,y1 in rectangles:
        mask[y0:y1,x0:x1]=255
    sift=cv.SIFT_create(nfeatures=3800,contrastThreshold=.011)
    p,dp=sift.detectAndCompute(cv.cvtColor(calibration,cv.COLOR_BGR2GRAY),mask)
    q,dq=sift.detectAndCompute(cv.cvtColor(bg,cv.COLOR_BGR2GRAY),None)
    match=[a for pair in cv.BFMatcher().knnMatch(dp,dq,k=2) if len(pair)==2
           for a,b in [pair] if a.distance < .74*b.distance]
    a=np.array([p[m.queryIdx].pt for m in match]); b=np.array([q[m.trainIdx].pt for m in match])
    if len(a)<12:
        return None,dict(matches=len(a),status='WITHHELD_FEW_MATCHES')
    test=np.arange(len(a))%5==0
    M,g=cv.estimateAffinePartial2D(a[~test],b[~test],ransacReprojThreshold=2.0)
    if M is None:
        return None,dict(matches=len(a),status='WITHHELD_ALIGNMENT_FAILED')
    M=np.vstack([M,[0,0,1]])
    error=np.linalg.norm(project(M,a)-b,axis=1)
    inside=error<2
    stats=dict(matches=len(a),matches_within_2px=int(inside.sum()),fit_inliers=int(g.sum()),
               withheld_matches=int(test.sum()),withheld_median_px=float(np.median(error[test])),
               withheld_q90_px=float(np.quantile(error[test],.90)),median_inlier_px=float(np.median(error[inside])),
               inlier_span_px=np.ptp(a[inside],axis=0).round(2).tolist(),
               scale=float(np.linalg.norm(M[0,:2])),matrix=M.tolist())
    acceptance=(stats['withheld_median_px']<1.5 and stats['matches_within_2px']>=30
                and min(stats['inlier_span_px'])>100 and abs(stats['scale']-1)<.035)
    stats['status']='CONDITIONAL' if acceptance else 'WITHHELD_REGISTRATION_QUALITY'
    return M if acceptance else None,stats

ALIGNMENT_RIMS={
 1:[[16,15,1263,212]],
 2:[[15,20,1250,452],[1180,455,1260,920]],
 3:[[820,198,945,1120],[15,30,235,115],[550,25,930,116],[24,190,146,904],[65,1030,900,1250]],
 4:[[690,130,947,1224],[38,40,359,160],[560,36,924,172],[80,1167,922,1257]],
}

def fit_calibration(s):
    group=s.config['calibration_id']; number=s.config['calibration_frame']
    directory=s.out/'calibration'; directory.mkdir()
    still={c:s.image(group,c,number).copy() for c in CAMERAS}
    mappings={}
    # The visible wood perimeter is refined from the strongest local edges.
    specs={
        2:((340,1000,477,516),(325,1000,823,858),(560,773,159,191),(574,785,1136,1172)),
        3:((386,594,123,177),(385,591,951,988),(345,707,165,197),(361,740,815,845)),
    }
    for cam in CAMERAS:
        im=still[cam]; h,w=im.shape[:2]; review=im.copy()
        p=cv.aruco.DetectorParameters();p.cornerRefinementMethod=cv.aruco.CORNER_REFINE_SUBPIX
        detector=cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50),p)
        corners,ids,_=detector.detectMarkers(im)
        markers=dict(zip([int(x) for x in ids.ravel()] if ids is not None else [],
                    [m.reshape(4,2).tolist() for m in corners]))
        if ids is not None: cv.aruco.drawDetectedMarkers(review,corners,ids)
        entry=dict(calibration_camera=cam,recording_camera=int(next(k for k,v in s.config['observed_to_calibration'].items() if v==cam)),
                   calibration_file=s.paths[group,cam].name, frame=number, time_s=float(s.stamps[group,cam][number]),
                   image_size=[w,h],marker_corners_px=markers)
        if cam in specs:
            segs=[]
            for i,(a,b,l,u) in enumerate(specs[cam]):
                segs.append(edge(im.astype(float) if i<2 else im.transpose(1,0,2).astype(float),np.arange(a,b),l,u))
            t,b,l,r=segs
            box=np.array([intersection(t,l),intersection(t,r),intersection(b,r),intersection(b,l)])
            plane=np.float32([[0,38],[110,38],[110,0],[0,0]]) if cam==2 else np.float32([[89,0],[0,0],[0,110],[89,110]])
            H=cv.getPerspectiveTransform(box.astype(np.float32),plane)
            measured=np.concatenate([np.linalg.norm(project(H,m)-np.roll(project(H,m),-1,axis=0),axis=1) for m in markers.values()])
            entry.update(outer_corners_px=box.tolist(),plane_pixel_to_mm=H.tolist(),
                         marker_edges_mm=measured.tolist(),marker_edge_rms_mm=float(np.sqrt(np.mean((measured-18)**2))))
            cv.polylines(review,[box.round().astype(np.int32)],True,(40,235,245),4)
        if cam==4:
            # The board's left edge is clipped. Use two complete and two
            # partial black marker squares on the same block used previously.
            prior=json.loads((SOURCE/'previous_block_face_cam1.json').read_text())
            previous=np.array(prior['plane_pixel_to_mm'])
            known={int(k):project(previous,v) for k,v in prior['marker_corners_px'].items()}
            gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
            partial=np.float32([[100,394],[102,241],[104,1102],[104,940]]).reshape(-1,1,2)
            cv.cornerSubPix(gray,partial,(5,5),(-1,-1),(cv.TERM_CRITERIA_EPS+cv.TERM_CRITERIA_MAX_ITER,40,.001))
            observed={4:np.array(markers[4]),6:np.array(markers[6]),7:partial[:2,0],5:partial[2:,0]}
            world={4:known[4],6:known[6],7:known[7][[0,3]],5:known[5][[0,3]]}
            H,_=cv.findHomography(np.vstack(list(observed.values())),np.vstack(list(world.values())),0)
            errs={}
            for k in observed:
                uv=np.vstack([p for i,p in observed.items() if i!=k]);xy=np.vstack([p for i,p in world.items() if i!=k])
                alt,_=cv.findHomography(uv,xy,0)
                errs[k]=float(np.sqrt(np.mean(np.sum((project(alt,observed[k])-world[k])**2,axis=1))))
            edges=np.concatenate([np.linalg.norm(project(H,m)-np.roll(project(H,m),-1,axis=0),axis=1) for m in [observed[4],observed[6]]])
            item=dict(plane_pixel_to_mm=H.tolist(),expected_plane_marker_corners_mm={i:v.tolist() for i,v in world.items()},
                observed_partial_marker_corners_px={i:observed[i].tolist() for i in [5,7]},marker_leave_one_out_rms_mm=errs,
                marker_edges_mm=edges.tolist(),marker_edge_rms_mm=float(np.sqrt(np.mean((edges-18)**2))),
                calibration_method='same_block_marker_transfer_two_full_and_two_partial')
            entry.update(item)
            box=project(np.linalg.inv(H),[[0,0],[89,0],[89,110],[0,110]])
            cv.polylines(review,[box.round().astype(np.int32)],True,(40,235,245),4)
            for p0 in partial[:,0]: cv.circle(review,np.rint(p0).astype(int),6,(40,235,245),2)
        mappings[str(cam)]=entry
        png(directory/f'cal_cam{cam}.jpg',review)
    (directory/'parameters.json').write_text(json.dumps(mappings,indent=2))
    return still, mappings

def ventral_transfers(s, reference):
    """Match three stable sections visible on both sides of the board occlusion."""
    ids=list(s.config['groups'])
    bg={k:np.rint(np.median([s.image(k,4,i) for i in s.config['background_frames']],axis=0)).astype(np.uint8) for k in ids}
    M,st=checked_similarity(reference,bg['2f4ebdd1'],
        [(454,62),(433,75),(480,76),(642,1197),(519,1250),(485,1239),(392,1182),(358,1208)],.60,4)
    st['basis']='fixed_die_and_lower_fixture_template_leave_one_out'
    result={'2f4ebdd1':(M,st)}
    if M is None:return result
    N,st_a=checked_similarity(bg['2f4ebdd1'],bg['22c47ee4'],
        [(450,74),(432,714),(633,680),(512,1225),(485,1238)],.60,5.5)
    st_a['basis']='calibration_via_2f4ebdd1_with_top_middle_bottom_holdout'
    result['22c47ee4']=(N@M if N is not None else None,st_a)
    N,st_c=align(bg['2f4ebdd1'],bg['6f0b352f'],[(10,10,950,1269)])
    st_c['basis']='calibration_via_2f4ebdd1_and_sift_holdout'
    result['6f0b352f']=(N@M if N is not None else None,st_c)
    for key,(P,stats) in result.items():
        if P is not None:
            stats.update(status='REFERENCE_PROJECTED',matrix=P.tolist())
        else: stats.setdefault('status','WITHHELD')
    return result

def track(reference,frame,guides):
    a=np.array(guides['minus'],np.float32)
    b=np.array(guides['plus'],np.float32)
    p=np.r_[a,b]
    if reference is frame: return a,b,0,0.
    g1=cv.cvtColor(reference,cv.COLOR_BGR2GRAY);g2=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    mask=np.zeros(g1.shape,np.uint8)
    cv.fillPoly(mask,[np.rint(np.r_[a,b[::-1]]).astype(np.int32)],255)
    mask=cv.erode(mask,np.ones((7,7),np.uint8))
    features=cv.goodFeaturesToTrack(g1,250,.004,5,mask=mask)
    params=dict(winSize=(31,31),maxLevel=2)
    q,s,_=cv.calcOpticalFlowPyrLK(g1,g2,features,None,**params)
    back,sb,_=cv.calcOpticalFlowPyrLK(g2,g1,q,None,**params)
    p0=features[:,0]; p1=q[:,0]
    keep=(s[:,0]==1)&(sb[:,0]==1)&(np.linalg.norm(back[:,0]-p0,axis=1)<1.5)
    p0,p1=p0[keep],p1[keep]
    M,inlier=cv.estimateAffinePartial2D(p0,p1,ransacReprojThreshold=2.4)
    if M is None or inlier.sum()<14:
        raise RuntimeError('Insufficient visible landmarks to track the abdomen')
    # Follow small local changes instead of forcing curved skin to move as a rigid body.
    q0=cv.transform(p0[:,None,:],M)[:,0]
    q1=cv.transform(p[:,None,:],M)[:,0]
    res=p1-q0
    base=np.linalg.norm(res,axis=1)<8
    d=np.linalg.norm(p[:,None,:]-p0[None,:,:],axis=2)
    weights=np.exp(-.5*(d/34)**2)*base
    q1+=weights @ res/weights.sum(axis=1,keepdims=True)
    return q1[:5],q1[5:],int(inlier.sum()), float(np.median(np.linalg.norm(res[base],axis=1)))

def boundary(im,mask):
    o=im.copy()
    outline=mask & ~(cv.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0)
    o[outline]=[50,244,135]
    return o

def process(s):
    o=s.out
    for folder in ['frames','background','black_pattern_candidates','repeatability']: (o/folder).mkdir()
    s.write_inventory()
    cals,cal=fit_calibration(s)
    Hcal=np.array(cal['4']['plane_pixel_to_mm'])
    ventral=ventral_transfers(s,cals[4])
    inventory=[]; bg_rows=[]; sync=[]; summaries=[]; data=[]; spots=[]; bands=[]; widths=[]
    atlas={}; synced=[]; track_rows=[]; registration=[]; rules=[]
    for key,guides in s.config['groups'].items():
        target=o/'background'/key;target.mkdir()
        bk={}
        for c in CAMERAS:
            frames=s.config['background_frames']
            stack=np.array([s.image(key,c,i) for i in frames])
            median=np.rint(np.median(stack,axis=0)).astype(np.uint8); bk[c]=median
            png(target/f'cam{c}_background.png',median)
            bg_rows.append(dict(recording=key,camera=c,frames=';'.join(map(str,frames)),
                first_pts_s=s.stamps[key,c][frames[0]],last_pts_s=s.stamps[key,c][frames[-1]],
                image=f'background/{key}/cam{c}_background.png'))
        heights={}
        for c in CAMERAS:
            ci=s.config['observed_to_calibration'][str(c)]
            M, row=ventral[key] if c==4 and key in ventral else align(cals[ci],bk[c],ALIGNMENT_RIMS[ci])
            registration.append(dict(individual_id=key,camera=c,calibration_camera=ci,**row))
            heights[c]=M
        shift=heights[4]
        geom_scale=Hcal@np.linalg.inv(shift) if shift is not None else None
        support=registration[-1]
        accept=(geom_scale is not None and cal['4']['marker_edge_rms_mm']<1.5
                and max(cal['4']['marker_leave_one_out_rms_mm'].values())<1.5)
        print(key,'planar geometry',accept,support,flush=True)
        hits={c:audio_peak(s.paths[key,c]) for c in CAMERAS}
        for c,(hit,snr) in hits.items():
            sync.append(dict(individual_id=key,camera=c,knock_pts_s=hit,shift_vs_cam4_s=hit-hits[4][0],peak_over_local_median=snr))
        rep_idx=guides['representative']; ref=s.image(key,4,rep_idx)
        review=[]; first=len(data); color_inputs=[]
        for n in guides['frames']:
            keyframe=f'{key}_f{n}'
            where=o/'frames'/keyframe; where.mkdir()
            t=float(s.stamps[key,4][n]); f=ref if n==rep_idx else s.image(key,4,n)
            minus,plus,n_inliers,track_error=track(ref,f,guides)
            track_rows.append(dict(individual_id=key, frame_id=keyframe,inliers=n_inliers,residual_median_px=track_error))
            annot=dict(frame_id=keyframe,individual_id=key,individual_label=guides['label'],time_s=t,
                time_after_hammer_s=t-hits[4][0],representative=n==rep_idx,station_parameters=[0,.25,.5,.75,1],
                side_minus=minus.tolist(),side_plus=plus.tolist(),box=guides['box'],
                visibility_exclusion_polygons=[],landmark_review_status='LANDMARK_GUIDE_VISUAL_QA',
                use_for_island_statistics=False,notes='Session ID only; island and individual linkage unspecified')
            rules.append(annot)
            image=rgb(f); manual=geometry(annot,f.shape[:2],np.ones(f.shape[:2],bool))
            full=whole_candidate(image,rgb(bk[4]),annot,manual['geom'])
            # Fill small internal holes only. Retain the original full GrabCut mask as evidence.
            holes=binary_fill_holes(full)&~full
            _,lab,stats,_=cv.connectedComponentsWithStats(holes.astype(np.uint8),8)
            full_for_roi=full|((lab>0)&(stats[:,cv.CC_STAT_AREA][lab]<=65))
            cov=float((full_for_roi&manual['geom']).sum()/manual['geom'].sum())
            try:
                geom=geometry(annot,f.shape[:2],full_for_roi); status='GUIDED_GRABCUT_LANDMARK_ROI'
            except (AssertionError,RuntimeError,ValueError) as exc:
                geom=manual;status='FIXED_ABDOMEN_GRID'
                (where/'geometry_fallback.txt').write_text(str(exc)+'\n')
            ab=full_for_roi & geom['geom']
            if not ab.any(): raise RuntimeError(f'Empty abdomen {keyframe}')
            visible=ab
            nrm,ok,vis,_=normalized_panel(image,ab,visible,geom)
            maps=dict(longitudinal_percent=np.where(ab,geom['um'],np.nan),
                lateral_percent=np.where(ab,geom['vm'],np.nan),sample_xy=geom['sample_xy'].astype(np.float32),
                normalized_roi_mask=ok,normalized_visible_mask=vis,area_jacobian_px2_per_percent2=geom['jac'].astype(np.float32))
            np.savez_compressed(where/'geometry.npz',**maps)
            nrm.save(where/'normalized_abdomen.png')
            for name,mask in [('whole_candidate',full),('abdomen',ab),('visible_abdomen',visible)]:
                save_mask(where/f'{name}.png',mask)
            m,ss,reg,black_atlas,area_valid,black=extract(keyframe,image,ab,visible,maps,annot,o/'black_pattern_candidates',None)
            m.update(anatomical_mask_method=status,geometry_coverage_pct=100*cov,cam4_frame=n,cam4_pts_s=t,
                planar_calibration_status='REFERENCE_PROJECTED' if accept else 'WITHHELD',
                lm_tracking_inliers=n_inliers)
            if accept:
                m.update(metric_mm(geom_scale,geom,ab,visible,black))
                half=np.interp(50,geom['u'],geom['t'])
                width=float(np.linalg.norm(np.diff(project(geom_scale,[geom['fa'](half),geom['fb'](half)]),axis=0)))
            else:
                from analyze_session import PROJECTED_METRICS
                m.update(dict.fromkeys(PROJECTED_METRICS));width=None
            m['abdominal_width_mid_projected_mm']=width
            for c in CAMERAS:
                pts=s.stamps[key,c]; target_t=t+hits[c][0]-hits[4][0];j=int(np.argmin(abs(pts-target_t)))
                m[f'cam{c}_frame']=j;m[f'cam{c}_pts_s']=float(pts[j])
                m[f'cam{c}_residual_ms']=1000*float(pts[j]-target_t)
                if n==rep_idx or c==4:
                    png(where/f'cam{c}_preview.jpg',s.image(key,c,j))
            scores=np.asarray(image).astype(np.int16)
            color_inputs.append((m,(scores[:,:,0]-scores[:,:,2])[visible],n==rep_idx))
            yy,xx=np.where(ab)
            crop=(max(0,int(xx.min())-61),max(0,int(yy.min())-55),
                  min(f.shape[1],int(xx.max())+62),min(f.shape[0],int(yy.max())+56))
            tint=np.array(image);tint[black]=np.rint(.52*tint[black]+.48*np.array([0,230,247]))
            overlay=draw_landmarks(image,ab,visible,geom,annot)
            overlay.crop(crop).save(where/'abdomen_landmarks.jpg',quality=94)
            review.append((f'{keyframe} | {m["black_pct"]:.1f}%', [image.crop(crop),overlay.crop(crop),Image.fromarray(tint).crop(crop),nrm]))
            if n==rep_idx:
                png(where/'whole_candidate_review.jpg',boundary(f,full))
                synced.append((f'{keyframe} | cam4 {t:.3f}s',[rgb(s.image(key,c,m[f'cam{c}_frame'])) for c in CAMERAS]))
            data.append(m); spots.extend(ss); bands.extend(reg); atlas[keyframe]=(black_atlas,area_valid)
            for i in range(0,len(geom['u']),10):
                a,b,c=geom['a'][i],geom['b'][i],geom['c'][i]
                inventory.append(dict(frame_id=keyframe,u_percent=geom['u'][i],minus_x_px=a[0],minus_y_px=a[1],
                    plus_x_px=b[0],plus_y_px=b[1],axis_x_px=c[0],axis_y_px=c[1]))
        cut=next(m['score_cutoff_rb'] for m,_,rep in color_inputs if rep)
        for m,values,rep in color_inputs:
            summaries.append(dict(individual_id=key,frame_id=m['frame_id'],threshold_from_representative=cut,
                framewise_otsu_pct=m['black_pct'],same_individual_fixed_threshold_pct=float(100*(values<=cut).mean())))
        compose_panel(o/f'abdomen_review_{key}.jpg',review,['Ventral','Abdomen and centerline','Black candidate','Normalized'],
                      'Abdomen segmentation | cam4')
        vals=[d['abdominal_width_mid_projected_mm'] for d in data[first:]]
        widths.append(dict(individual_id=key,abdominal_width_mid_projected_mm=float(np.mean(vals)) if None not in vals else None))
        print(key,'processed',len(data)-first,flush=True)
    compose_panel(o/'four_views.jpg',synced,['cam1 | side','cam2 | opposite side','cam3 | dorsal','cam4 | ventral'],
                  'Audio synchronized, representative frame for each recording')
    write_csv(o/'background_selection.csv',bg_rows)
    write_csv(o/'audio_sync.csv',sync)
    write_csv(o/'frame_results.csv',data)
    write_csv(o/'axis_and_boundaries.csv',inventory)
    write_csv(o/'landmark_tracking.csv',track_rows)
    write_csv(o/'black_pattern_candidates'/'spot_components.csv',spots)
    write_csv(o/'longitudinal_bands.csv',bands)
    write_csv(o/'same_individual_fixed_cutoff.csv',summaries)
    evaluate_repeatability(data,atlas,o/'repeatability')
    rows,sd=mean_by_individual(data)
    for m,w in zip(rows,widths): m.update(w)
    write_csv(o/'individual_summary.csv',rows)
    write_csv(o/'individual_mean_sd.csv',sd)
    (o/'calibration'/'camera_registration.json').write_text(json.dumps(registration,indent=2))
    (o/'selected_landmarks.json').write_text(json.dumps(rules,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('input',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    process(Session(args.input,args.out))
