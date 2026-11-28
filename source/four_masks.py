"""Foreground candidates from the individual recordings' empty backgrounds."""
import argparse,json
from pathlib import Path

from PIL import Image,ImageDraw
import cv2 as cv
import numpy as np
from scipy.ndimage import binary_fill_holes

from process_session import CAMERAS, compose_panel, rgb
from abdomen_pattern_analysis import save_mask

# Loose bounds and contour hints on representative frames, excluding the
# reflected duplicate below the platform where it is distinct.
GUIDES={
'22c47ee4':{
 1:[[550,700],[585,713],[665,747],[730,754],[777,719],[810,663],[785,607],[743,579],
 [752,538],[793,503],[880,489],[983,494],[1090,511],[1220,525],[1256,543],[1279,597],
 [1268,621],[1180,623],[1160,685],[1083,671],[1048,630],[959,637],[957,711],
 [902,711],[869,675],[877,628],[832,623],[846,691],[824,757],[781,799],[682,801],[553,768]],
 2:[[177,763],[202,737],[258,709],[324,680],[416,676],[475,698],[558,700],[603,697],
 [606,650],[644,654],[666,683],[742,681],[785,697],[793,725],[766,738],[717,725],
 [651,735],[670,794],[632,811],[581,783],[453,789],[360,776],[316,794],[274,823],
 [245,823],[241,802],[294,776],[239,788],[183,792]],
 3:[[273,180],[405,180],[482,346],[507,453],[660,518],[651,709],[513,724],
 [415,638],[277,611],[266,482],[238,381]],
 },
'2f4ebdd1':{
 1:[[436,451],[494,468],[568,507],[631,502],[709,487],[751,460],[828,467],[917,450],
 [1004,450],[1064,472],[1113,461],[1154,492],[1162,531],[1124,555],[1145,581],
 [1096,598],[1008,580],[933,580],[917,644],[873,654],[804,610],[812,569],[744,559],
 [680,557],[599,575],[514,553],[456,512]],
 2:[[197,788],[231,768],[323,738],[430,686],[515,665],[599,678],[681,686],[748,697],
 [852,724],[989,746],[1036,776],[1041,827],[997,819],[901,794],[774,778],[734,778],
 [709,818],[673,817],[674,779],[576,798],[532,820],[549,858],[501,887],[443,886],
 [438,823],[350,840],[273,836],[202,837]],
 3:[[125,228],[282,213],[368,276],[397,397],[436,525],[430,694],
 [378,764],[223,852],[143,878],[124,792],[209,751],[258,655],[210,551],[138,508],[115,340]],
 },
'6f0b352f':{
 1:[[185,440],[260,443],[342,476],[503,480],[625,483],[696,476],[795,482],[933,488],
 [1052,514],[1130,534],[1181,561],[1191,618],[1148,639],[1080,629],[1046,665],
 [1019,665],[967,626],[879,618],[812,613],[809,673],[778,698],[733,683],[708,636],
 [706,578],[612,571],[533,557],[437,573],[344,565],[239,519]],
 2:[[278,747],[303,726],[376,695],[462,687],[582,688],[666,690],[814,717],[945,727],
 [1098,731],[1279,763],[1279,795],[1138,796],[1023,786],[889,788],[798,782],
 [750,811],[715,814],[666,805],[588,795],[464,804],[426,823],[377,827],[353,802],
 [304,797],[283,795]],
 3:[[169,242],[416,261],[471,433],[484,514],[445,601],[400,623],[353,702],
 [313,836],[274,936],[219,1044],[148,1021],[147,950],[217,858],[236,754],
 [231,648],[228,592],[202,536],[218,443],[183,340]],
 },
}

def mask(bg,im,guide):
    shape=im.shape[:2]
    paper=np.zeros(shape,np.uint8)
    cv.fillPoly(paper,[np.array(guide,np.int32)],1)
    f=cv.cvtColor(im,cv.COLOR_BGR2LAB).astype('float32')
    b=cv.cvtColor(bg,cv.COLOR_BGR2LAB).astype('float32')
    delta=np.linalg.norm(f-b,axis=2)
    B=im[:,:,0].astype(int); R=im[:,:,2].astype(int)
    core=(delta>24)&(R+11>B)&(cv.erode(paper,cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))>0)
    if core.sum()<120:raise ValueError('Foreground seed too small')
    state=np.full(shape,cv.GC_BGD,np.uint8)
    state[paper>0]=cv.GC_PR_BGD;state[(paper>0)&(delta>15)]=cv.GC_PR_FGD
    state[core]=cv.GC_FGD
    cv.grabCut(im,state,None,np.zeros((1,65)),np.zeros((1,65)),3,cv.GC_INIT_WITH_MASK)
    fg=(state%2)>0
    fg=cv.morphologyEx(fg.astype(np.uint8),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,lab,stat,_=cv.connectedComponentsWithStats(fg,8)
    benefit=np.bincount(lab[core],minlength=n);benefit[0]=0
    chosen=lab==benefit.argmax()
    filled=binary_fill_holes(chosen)
    n,l,H,_=cv.connectedComponentsWithStats((filled&~chosen).astype(np.uint8),8)
    candidate=chosen|((l>0)&(H[:,cv.CC_STAT_AREA][l]<=240))
    return candidate,delta

def main(root):
    metas=json.loads((root/'selected_landmarks.json').read_text())
    out=root/'four_view_candidates';out.mkdir(exist_ok=True)
    for f in [f for f in metas if f['representative']]:
        k,n=f['individual_id'],f['frame_id']; d=out/n;d.mkdir(exist_ok=True)
        rows=[]
        for c in CAMERAS:
            q=root/'frames'/n
            im=cv.imread(str(q/f'cam{c}_preview.jpg'))
            bg=cv.imread(str(root/'background'/k/f'cam{c}_background.png'))
            if c in GUIDES[k]:
                m,diff=mask(bg,im,GUIDES[k][c])
            else:
                m=cv.imread(str(q/'whole_candidate.png'),cv.IMREAD_GRAYSCALE)>0
                diff=np.linalg.norm(cv.cvtColor(im,cv.COLOR_BGR2LAB).astype(float)-cv.cvtColor(bg,cv.COLOR_BGR2LAB),axis=2)
            assert m.sum()>600
            save_mask(d/f'cam{c}_candidate.png',m)
            ol=im.copy()
            ol[m]=(.65*ol[m]+.35*np.array([105,245,40])).astype(np.uint8)
            contour,_=cv.findContours(m.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
            cv.drawContours(ol,contour,-1,(105,245,40),2)
            a,b=np.where(m)
            bounds=(max(0,int(b.min())-35),max(0,int(a.min())-35),min(im.shape[1],int(b.max())+36),min(im.shape[0],int(a.max())+36))
            delta=cv.applyColorMap(np.clip(diff*3,0,255).astype(np.uint8),cv.COLORMAP_VIRIDIS)
            rows.append((f'cam{c} | candidate mask = {m.sum()} px',
                         [rgb(bg).crop(bounds),rgb(im).crop(bounds),rgb(delta).crop(bounds),rgb(ol).crop(bounds)]))
        compose_panel(d/'background_and_foreground_review.jpg',rows,['Empty background','Synchronized frame','Difference magnitude','Foreground candidate'],n)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('results',type=Path);main(p.parse_args().results)
