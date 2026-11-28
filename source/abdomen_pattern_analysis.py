import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ISLANDS = ('Aka', 'Geruma', 'Fukaji')
BAND_METRICS = tuple(f'black_u{u}_{u+25}_pct' for u in (0,25,50,75))
METRICS = ('black_pct', 'spot_count', 'mean_spot_px', 'mean_spot_area_pct_roi',
           'black_u', 'black_v', 'lr_diff_pp', 'mirror_jaccard',
           'spots_per_10000_px', 'nearest_spot_uv', 'mean_circularity', 'mean_elongation')+BAND_METRICS
FIELD_METRICS = tuple(m for m in METRICS if m not in ('mean_spot_px','spots_per_10000_px'))
PRIMARY = 'black_pct'


def write_csv(path, rows, fields=None):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def mask(path):
    return np.asarray(Image.open(path).convert('L')) > 0


def save_mask(path, data):
    Image.fromarray(data.astype(np.uint8)*255).save(path)


def pct(n, d):
    return 100*n/d if d else None


def average(values):
    return float(np.mean(values)) if len(values) else None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jaccard(a, b, valid):
    union = np.count_nonzero((a | b) & valid)
    return np.count_nonzero(a & b & valid)/union if union else None


def otsu(scores):
    hist = np.bincount(scores.astype(int)+255, minlength=511)
    # Square normalized floating point moments, not large integer counts.
    weights = hist.cumsum(dtype=np.float64) / len(scores)
    sums = (hist*np.arange(-255, 256)).cumsum(dtype=np.float64) / len(scores)
    denom = weights*(weights[-1]-weights)
    objective = np.zeros(511)
    valid = denom > 0
    objective[valid] = (sums[-1]*weights[valid]-sums[valid]*weights[-1])**2 / denom[valid]
    if not valid.any():
        return None, None
    best = int(np.argmax(objective)) - 255
    return best, float(objective.max()/np.var(scores))


def components(binary):
    remaining = set(zip(*np.nonzero(binary)))
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        points = [seed]
        for y, x in points:
            for dy, dx in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
                point = (y+dy, x+dx)
                if point in remaining:
                    remaining.remove(point)
                    points.append(point)
        yield points


def atlas_pixels(maps):
    xy = maps['sample_xy']
    gx, gy = np.rint(xy).astype(int).transpose(2, 0, 1)
    return gy, gx


def normalize_frame(root, norm_dir, key):
    sub = root/'results'/key
    image = Image.open(root/'inputs'/f'{key}_source_panel.png').convert('RGB')
    abdomen = mask(sub/f'{key}_abdomen_mask.png')
    visible = mask(sub/f'{key}_visible_abdomen_mask.png')
    path = sub/f'{key}_coordinate_maps.npz'
    with np.load(path, allow_pickle=False) as data:
        maps = {k: data[k] for k in data.files}
    assert visible.any() and np.all(~visible | abdomen)
    assert abdomen.shape == (image.height, image.width)
    u, v = maps['longitudinal_percent'], maps['lateral_percent']
    assert np.isfinite(u[abdomen]).all() and np.isfinite(v[abdomen]).all()
    assert ((u[abdomen] >= -.001) & (u[abdomen] <= 100.001)).all()
    assert ((v[abdomen] >= -100.001) & (v[abdomen] <= 100.001)).all()
    assert np.all(np.isfinite(maps['area_jacobian_px2_per_percent2']))
    assert np.all(maps['area_jacobian_px2_per_percent2'] > 0)
    gy, gx = atlas_pixels(maps)
    assert np.all((gx >= 0) & (gx < image.width) & (gy >= 0) & (gy < image.height))
    source_atlas = Image.open(sub/f'{key}_normalized_abdomen.png').convert('RGBA')
    assert source_atlas.size == (201, 401)
    assert np.array_equal(np.asarray(source_atlas)[:,:,3] > 0, maps['normalized_roi_mask'])
    target = norm_dir/key
    target.mkdir(exist_ok=True)
    source_atlas.save(target/'normalized_abdomen.png')
    save_mask(target/'normalized_visible.png', maps['normalized_visible_mask'])
    np.savez_compressed(target/'geometry.npz', **maps)
    return image, abdomen, visible, maps, source_atlas, sha(path)


def extract(key, image, abdomen, visible, maps, meta, spot_dir, reviewed_dir):
    rgb = np.asarray(image).astype(np.int16)
    score = rgb[:,:,0] - rgb[:,:,2]
    threshold, separation = otsu(score[visible])
    candidate = visible & (score <= threshold) if threshold is not None else np.zeros_like(visible)
    n = int(visible.sum())
    lower = pct(int((visible & (score <= threshold-5)).sum()), n) if threshold is not None else None
    upper = pct(int((visible & (score <= threshold+5)).sum()), n) if threshold is not None else None
    luma = (77*rgb[:,:,0].astype(int) + 150*rgb[:,:,1].astype(int) + 29*rgb[:,:,2].astype(int))//256
    luma_cutoff,_ = otsu(luma[visible])
    luma_candidate = (luma <= luma_cutoff) & visible if luma_cutoff is not None else np.zeros_like(visible)
    agreement = jaccard(candidate,luma_candidate,visible)
    reviewed_path = reviewed_dir/f'{key}_black_mask.png' if reviewed_dir else None
    reviewed = reviewed_path is not None and reviewed_path.is_file()
    if reviewed:
        candidate = mask(reviewed_path)
        if candidate.shape != visible.shape or (candidate & ~visible).any():
            raise ValueError(f'Reviewed black mask must be inside visible abdomen: {key}')
    measured = reviewed or threshold is not None
    u, v = maps['longitudinal_percent'], maps['lateral_percent']
    gy, gx = atlas_pixels(maps)
    atlas_visible = maps['normalized_visible_mask'] & visible[gy,gx]
    atlas_candidate = candidate[gy,gx] & atlas_visible
    symmetric_support = atlas_visible & atlas_visible[:,::-1]
    minus = symmetric_support.copy()
    minus[:,100:] = False
    plus = minus[:,::-1]
    side_left = pct(int((atlas_candidate & minus).sum()), int(minus.sum()))
    side_right = pct(int((atlas_candidate & plus).sum()), int(plus.sum()))

    border = visible.copy()
    for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
        shifted = np.roll(visible, (dy, dx), axis=(0,1))
        if dy: shifted[0 if dy > 0 else -1,:] = False
        if dx: shifted[:,0 if dx > 0 else -1] = False
        border &= shifted
    border = visible & ~border
    spots = []
    retained_labels = np.zeros_like(candidate, dtype=np.uint16)
    for points in components(candidate):
        area = len(points)
        if area < 20:
            continue
        yy, xx = np.asarray(points).T
        point_set = set(points)
        perim = sum((y+dy,x+dx) not in point_set for y,x in points
                    for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)))
        eigen = np.linalg.eigvalsh(np.cov(np.asarray(points).T, bias=True))
        spot_id = len(spots)+1
        retained_labels[yy,xx] = spot_id
        spots.append(dict(frame_id=key, spot_id=spot_id, area_px=area,
            x_px=float(xx.mean()), y_px=float(yy.mean()), u_percent=float(u[yy,xx].mean()),
            v_percent=float(v[yy,xx].mean()), perimeter_grid_px=perim,
            circularity=4*np.pi*area/perim**2,
            elongation=float(np.sqrt(eigen[1]/eigen[0])) if eigen[0]>0 else None,
            touches_visibility_boundary=bool(border[yy,xx].any())))
    complete = [s for s in spots if not s['touches_visibility_boundary']]
    coords = np.array([[s['u_percent']/100,s['v_percent']/200] for s in complete])
    nearest = None
    if len(coords)>1:
        dist = np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=-1)
        np.fill_diagonal(dist,np.inf)
        nearest = float(dist.min(axis=1).mean())
    flags = ['REVIEWED_MASK'] if reviewed else ['COLOR_UNVALIDATED']
    if meta.get('landmark_review_status') != 'APPROVED': flags.append('LANDMARK_REVIEW')
    if meta.get('visibility_exclusion_polygons'): flags.append('PARTIAL_VISIBILITY')
    if key.startswith('1667a048') or key == 'dc64d463_t03': flags.append('BLUR_NOTED_DURING_ROI_REVIEW')
    if not reviewed:
        if separation is None or separation < .55: flags.append('WEAK_SCORE_SEPARATION')
        if upper is None or upper-lower > 10: flags.append('THRESHOLD_SENSITIVE')
        if agreement is None or agreement < .75: flags.append('COLOR_MODEL_DISAGREEMENT')
    if len(complete) != len(spots): flags.append('BOUNDARY_TOUCHING_COMPONENT')
    if not complete: flags.append('NO_COMPLETE_COMPONENT')
    if not symmetric_support.any(): flags.append('NO_PAIRED_SIDE_SUPPORT')

    result = dict(frame_id=key, individual_id=meta['individual_id'],
        individual_label=meta['individual_label'], time_after_hammer_s=meta['time_after_hammer_s'],
        sample_role='pilot' if not meta.get('use_for_island_statistics') else 'field_pending_review',
        visible_px=n, abdomen_px=int(abdomen.sum()), visible_pct=pct(n,int(abdomen.sum())),
        candidate_px=int(candidate.sum()), black_pct=pct(int(candidate.sum()),n) if measured else None,
        black_mask_origin='reviewed_mask' if reviewed else 'experimental_rb_otsu',
        reviewed_mask_sha256=sha(reviewed_path) if reviewed else None,
        score_cutoff_rb=threshold, score_separation=separation,
        alternative_luma_mask_jaccard=agreement,
        threshold_minus5_pct=lower, threshold_plus5_pct=upper,
        threshold_range_pp=upper-lower if upper is not None else None,
        spot_count=len(spots) if measured else None,
        complete_spot_count=len(complete), mean_spot_px=average([s['area_px'] for s in complete]),
        mean_spot_area_pct_roi=average([100*s['area_px']/n for s in complete]),
        black_u=average(u[candidate]), black_v=average(v[candidate]),
        lr_diff_pp=side_right-side_left if side_left is not None and measured else None,
        mirror_jaccard=jaccard(atlas_candidate,atlas_candidate[:,::-1],symmetric_support),
        paired_side_support_pct=pct(int(symmetric_support.sum()),int(atlas_visible.sum())),
        spots_per_10000_px=10000*len(spots)/n if measured else None,
        nearest_spot_uv=nearest, mean_circularity=average([s['circularity'] for s in complete]),
        mean_elongation=average([s['elongation'] for s in complete if s['elongation'] is not None]),
        quality_flags='|'.join(flags))
    regions = []
    for start in (0,25,50,75):
        end = start+25
        region = visible & (u >= start-.001 if start==0 else u >= start) & (u <= end+.001 if end==100 else u < end)
        count = int((candidate & region).sum())
        total = int(region.sum())
        result[f'black_u{start}_{end}_pct'] = pct(count,total) if measured else None
        regions.append(dict(frame_id=key,u_start=start,u_end=end,visible_px=total,
                            candidate_px=count,black_pct=pct(count,total) if measured else None))
    assert sum(r['visible_px'] for r in regions) == n
    assert not (candidate & ~visible).any()
    target = spot_dir/key
    target.mkdir(exist_ok=True)
    save_mask(target/'black_candidate_native.png',candidate)
    save_mask(target/'black_candidate_normalized.png',atlas_candidate)
    save_mask(target/'black_evaluable_normalized.png',atlas_visible)
    Image.fromarray(retained_labels).save(target/'components_native.png')
    return result,spots,regions,atlas_candidate,atlas_visible,candidate


def panel(canvas, source, x, y, width, height, upscale=False):
    rgba = source.convert('RGBA')
    scale = min(width/rgba.width, height/rgba.height)
    if not upscale:
        scale = min(1, scale)
    size = (round(rgba.width*scale),round(rgba.height*scale))
    resized = rgba.resize(size, Image.Resampling.LANCZOS)
    canvas.paste(resized, (x+(width-size[0])//2,y+(height-size[1])//2),resized)


def small_font(size):
    try:
        return ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',size)
    except OSError:
        return ImageFont.load_default(size=size)


def review_board(items, path, pattern=False):
    w, row_h = 1115, 270
    im = Image.new('RGB',(w,95+row_h*len(items)), '#f4f7fb')
    d = ImageDraw.Draw(im)
    d.text((24,12),'Black pattern candidates (exploratory)' if pattern else
           'Abdominal coordinates before and after normalization',font=small_font(29),fill='#102b43')
    labels = ('Source ROI', 'Native pixels: candidate in cyan', 'Normalized pattern', 'Normalized photo') if pattern else (
        'Source image', 'Abdominal ROI and axis', 'Normalized abdomen', 'Normalized evaluable region')
    for i,title in enumerate(labels):
        d.text((24+273*i,58),title,font=small_font(16),fill='#274660')
    for i, (label, panels) in enumerate(items):
        y=90+i*row_h
        d.text((24,y),label,font=small_font(17),fill='#102b43')
        for j,p in enumerate(panels):
            x = 20+273*j
            d.rounded_rectangle((x,y+25,x+263,y+254),radius=9,fill='white',outline='#d8e1ea')
            panel(im,p,x+7,y+29,249,202 if j>=2 else 220,upscale=True)
            if j>=2:
                d.text((x+18,y+43),'0%',font=small_font(13),fill='#304960')
                d.text((x+12,y+220),'100%',font=small_font(13),fill='#304960')
                d.text((x+70,y+234),'-100      0      +100',font=small_font(13),fill='#304960')
    im.save(path,quality=94)


def pattern_panel(black, support):
    rgb = np.full((*black.shape,3),[231,236,241],dtype=np.uint8)
    rgb[support] = [226,157,101]
    rgb[black] = [27,45,66]
    return Image.fromarray(rgb)


def evaluate_repeatability(rows, atlases, directory):
    repeated, pairs, per_individual = [], [], []
    ids = list(dict.fromkeys(r['individual_id'] for r in rows))
    # Broad diagnostic tolerances, not acceptance criteria.
    limits = dict(black_pct=5,spot_count=2,mean_spot_px=50,mean_spot_area_pct_roi=.5,
                  black_u=5,black_v=10,lr_diff_pp=10,mirror_jaccard=.15,
                  spots_per_10000_px=2,nearest_spot_uv=.10,mean_circularity=.15,mean_elongation=.5)
    limits.update(dict.fromkeys(BAND_METRICS,10))
    for animal in ids:
        group = [r for r in rows if r['individual_id']==animal]
        summary = dict(individual_id=animal,individual_label=group[0]['individual_label'],n_frames=len(group),
                       sample_role=group[0]['sample_role'])
        for metric in METRICS:
            vals = [r[metric] for r in group if r[metric] is not None]
            med = float(np.median(vals)) if vals else None
            spread = float(np.ptp(vals)) if len(vals)>1 else None
            sd = float(np.std(vals,ddof=1)) if len(vals)>1 else None
            summary[metric] = med
            repeated.append(dict(individual_id=animal,individual_label=group[0]['individual_label'],
                metric=metric,n_valid=len(vals),median=med,minimum=min(vals) if vals else None,
                maximum=max(vals) if vals else None,range=spread,sd=sd,screen_range_limit=limits[metric],
                screen_status='INSUFFICIENT' if spread is None else 'HIGH_VARIATION' if spread>limits[metric] else 'WITHIN_SCREEN'))
        per_individual.append(summary)
        for r1,r2 in itertools.combinations(group,2):
            a, va = atlases[r1['frame_id']]
            b, vb = atlases[r2['frame_id']]
            shared = va & vb
            if r1[PRIMARY] is None or r2[PRIMARY] is None:
                shared = np.zeros_like(shared)
            difference = (a ^ b) & shared
            visual = np.full((*a.shape,3),[232,237,242],dtype=np.uint8)
            visual[shared] = [255,255,255]
            visual[shared & a & b] = [28,51,76]
            visual[difference & a] = [32,166,185]
            visual[difference & b] = [228,121,59]
            pair_name = r1['frame_id']+'--'+r2['frame_id']
            Image.fromarray(visual).save(directory/f'{pair_name}.png')
            pairs.append(dict(individual_id=animal,frame_a=r1['frame_id'],frame_b=r2['frame_id'],
                shared_support_pct=pct(int(shared.sum()),int((va|vb).sum())),
                normalized_jaccard=jaccard(a,b,shared),
                normalized_disagreement_pct=pct(int(difference.sum()),int(shared.sum())),
                abs_black_pct_diff_pp=abs(r1[PRIMARY]-r2[PRIMARY]) if r1[PRIMARY] is not None and r2[PRIMARY] is not None else None))
    write_csv(directory/'within_individual.csv',repeated)
    write_csv(directory/'review_flags.csv',[r for r in repeated if r['screen_status']!='WITHIN_SCREEN'],list(repeated[0]))
    write_csv(directory/'frame_pairs.csv',pairs,['individual_id','frame_a','frame_b','shared_support_pct',
        'normalized_jaccard','normalized_disagreement_pct','abs_black_pct_diff_pp'])
    return per_individual


def field_chart(groups, output, metric):
    im=Image.new('RGB',(840,540),'white')
    draw=ImageDraw.Draw(im)
    title='Visible abdominal black area (%)' if metric==PRIMARY else metric
    draw.text((30,19),title+' | one point per individual',font=small_font(23),fill='#102b43')
    vals_all=np.concatenate(list(groups.values()))
    low,high=(0,100) if metric==PRIMARY else (min(0,float(vals_all.min())),max(.01,float(vals_all.max())*1.05))
    def scale(value): return 425-(value-low)/(high-low)*345
    for value in np.linspace(low,high,6):
        y=scale(value)
        draw.line((70,y,805,y),fill='#d8e1ea',width=1)
        draw.text((18,y-9),f'{value:.3g}',font=small_font(17),fill='#102b43')
    rng=np.random.default_rng(35)
    for i, (island, vals) in enumerate(groups.items()):
        x=188+i*240
        for value,dx in zip(vals,rng.uniform(-34,34,len(vals))):
            y=scale(value)
            draw.ellipse((x+dx-5,y-5,x+dx+5,y+5),fill='#1b7891')
        if len(vals):
            y=scale(np.mean(vals))
            draw.line((x-54,y,x+54,y),fill='#c56824',width=3)
        draw.text((x-50,447),f'{island}  n={len(vals)}',font=small_font(18),fill='#102b43')
    draw.text((30,497),'Orange line: island mean. Input: approved field frames, median within individual.',font=small_font(16),fill='#35526a')
    im.save(output)


def field_analysis(frame_rows, manifest, directory, metric):
    by_frame = {r['frame_id']:r for r in frame_rows}
    field, excluded = {}, []
    seen = set()
    for entry in manifest:
        key = entry['frame_id']
        if key in seen: raise ValueError(f'Duplicate manifest frame: {key}')
        seen.add(key)
        r = by_frame.get(key)
        if r is None: raise ValueError(f'Unknown manifest frame: {key}')
        if entry['sample_role'] != 'field' or entry['review_approved'].upper() != 'YES':
            excluded.append(dict(frame_id=key, reason='not an approved field entry'))
            continue
        if r['sample_role'] != 'field_pending_review' or 'LANDMARK_REVIEW' in r['quality_flags']:
            excluded.append(dict(frame_id=key, reason='source metadata does not allow field analysis'))
            continue
        if r[metric] is None:
            excluded.append(dict(frame_id=key, reason='missing selected metric'))
            continue
        island, animal = entry['island'],entry['individual_id']
        if island not in ISLANDS or animal != r['individual_id'] or not animal:
            raise ValueError(f'Invalid island or mismatched individual: {key}')
        record = field.setdefault(animal,dict(island=island,values=[],origins=set()))
        if record['island']!=island: raise ValueError(f'Individual assigned to multiple islands: {animal}')
        record['values'].append(r[metric])
        record['origins'].add(r['black_mask_origin'])
    individuals = [dict(individual_id=animal,island=data['island'],n_frames=len(data['values']),
                         mask_origins='|'.join(sorted(data['origins'])),
                         **{metric:float(np.median(data['values']))}) for animal,data in field.items()]
    groups = {i:np.asarray([r[metric] for r in individuals if r['island']==i]) for i in ISLANDS}
    write_csv(directory/'field_individuals.csv',individuals,['individual_id','island','n_frames','mask_origins',metric])
    write_csv(directory/'excluded_frames.csv',excluded,['frame_id','reason'])
    island_rows = [dict(island=i,metric=metric,n_individuals=len(a),mean=average(a),
        median=float(np.median(a)) if len(a) else None) for i,a in groups.items()]
    write_csv(directory/'island_summary.csv',island_rows)
    rng=np.random.default_rng(35)
    comparisons=[]
    for first,second in itertools.combinations(ISLANDS,2):
        a,b=groups[first],groups[second]
        row=dict(metric=metric,island_a=first,island_b=second,n_a=len(a),n_b=len(b),mean_difference=None,
                 ci95_low=None,ci95_high=None,permutation_p=None,holm_p=None,status='INSUFFICIENT')
        if min(len(a),len(b))>=2:
            delta=float(a.mean()-b.mean())
            boot=rng.choice(a,(4999,len(a)),replace=True).mean(axis=1)-rng.choice(b,(4999,len(b)),replace=True).mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            pool=np.r_[a,b]
            exceeds=0
            for _ in range(9999):
                q=rng.permutation(pool)
                exceeds += abs(q[:len(a)].mean()-q[len(a):].mean()) >= abs(delta)-1e-12
            row.update(mean_difference=delta,ci95_low=float(lo),ci95_high=float(hi),
                       permutation_p=(exceeds+1)/10000,status='EXPLORATORY_SMALL_N' if min(len(a),len(b))<10 else 'ESTIMATED')
        comparisons.append(row)
    # Keep the three planned comparisons in the family even when a pair is missing.
    ordered=sorted((r for r in comparisons if r['permutation_p'] is not None),key=lambda r:r['permutation_p'])
    adjusted=0
    for rank,r in enumerate(ordered):
        adjusted=min(1,max(adjusted,(3-rank)*r['permutation_p']))
        r['holm_p']=adjusted
    write_csv(directory/'island_comparisons.csv',comparisons)
    chart = directory/'metric_by_island.png'
    if individuals: field_chart(groups,chart,metric)
    elif chart.exists(): chart.unlink()
    (directory/'status.json').write_text(json.dumps(dict(n_field_animals=len(individuals),
        status='FIELD_DATA_AVAILABLE' if individuals else 'NO_APPROVED_FIELD_DATA',
        primary_metric=metric),indent=2),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description='Analyze abdominal pattern candidates and repeatability from annotated abdomen results.')
    ap.add_argument('--abdomen-results',type=Path,required=True,help='Directory containing annotations.json, inputs/ and results/')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--field-manifest',type=Path)
    ap.add_argument('--reviewed-mask-dir',type=Path)
    ap.add_argument('--field-metric',choices=FIELD_METRICS,default=PRIMARY)
    args=ap.parse_args()
    root=args.abdomen_results
    config=json.loads((root/'annotations.json').read_text(encoding='utf-8'))
    metadata=config['frames']
    if not metadata or len({f['frame_id'] for f in metadata})!=len(metadata):
        raise ValueError('Missing or duplicate input frame IDs')
    norm_dir,spot_dir,repeat_dir,field_dir=[args.out/s for s in ('abdomen_normalization', 'black_pattern_candidates', 'repeatability', 'island_comparison')]
    for directory in (norm_dir,spot_dir,repeat_dir,field_dir): directory.mkdir(parents=True,exist_ok=True)
    rows,spots,regions,provenance=[],[],[],[]
    atlases={}
    normalization_boards,pattern_boards=[],[]
    for f in metadata:
        key=f['frame_id']
        image,abdomen,visible,maps,normalized,digest=normalize_frame(root,norm_dir,key)
        res,objects,profile,atlas,support,candidate=extract(key,image,abdomen,visible,maps,f,spot_dir,args.reviewed_mask_dir)
        rows.append(res)
        spots.extend(objects)
        regions.extend(profile)
        atlases[key]=(atlas,support)
        provenance.append(dict(frame_id=key,original_geometry_sha256=digest,
            source_image_sha256=sha(root/'inputs'/f'{key}_source_panel.png'),
            abdomen_mask_sha256=sha(root/'results'/key/f'{key}_abdomen_mask.png'),
            visible_mask_sha256=sha(root/'results'/key/f'{key}_visible_abdomen_mask.png')))
        if f['representative']:
            yy,xx=np.nonzero(abdomen)
            box=(max(0,int(xx.min())-48),max(0,int(yy.min())-48),
                 min(image.width,int(xx.max())+49),min(image.height,int(yy.max())+49))
            overlay=Image.open(root/'results'/key/f'{key}_landmarks_overlay.jpg')
            label=key+'   |   +'+str(f['time_after_hammer_s'])+' s'
            vis_image=pattern_panel(np.zeros_like(atlas),support)
            normalization_boards.append((label,(image.crop(box),overlay.crop(box),normalized,vis_image)))
            rgb=np.array(image)
            rgb[candidate]=.5*rgb[candidate]+.5*np.array([0,220,240])
            rgb[abdomen&~visible]=.4*rgb[abdomen&~visible]+.6*np.array([253,72,151])
            pattern_boards.append((label,(image.crop(box),Image.fromarray(rgb).crop(box),
                                         pattern_panel(atlas,support),normalized)))
    if normalization_boards:
        review_board(normalization_boards,norm_dir/'normalization_before_after.jpg')
        review_board(pattern_boards,spot_dir/'black_pattern_review.jpg',pattern=True)
    write_csv(norm_dir/'provenance.csv',provenance)
    write_csv(spot_dir/'frame_features.csv',rows)
    write_csv(spot_dir/'spots.csv',spots,['frame_id','spot_id','area_px','x_px','y_px','u_percent','v_percent',
        'perimeter_grid_px','circularity','elongation','touches_visibility_boundary'])
    write_csv(spot_dir/'longitudinal_bands.csv',regions)
    individuals=evaluate_repeatability(rows,atlases,repeat_dir)
    write_csv(spot_dir/'individual_features.csv',individuals)
    manifest=read_csv(args.field_manifest) if args.field_manifest else []
    field_analysis(rows,manifest,field_dir,args.field_metric)
    write_csv(field_dir/'field_manifest_template.csv',[],['frame_id','individual_id','island','sample_role','review_approved'])
    print(f'{len(rows)} frames, {len(individuals)} individuals, {len(spots)} candidate components')


if __name__=='__main__':
    main()
