import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser(description='Render the synchronized four-view video for capture 2.')
parser.add_argument('videos', type=Path, help='Directory containing the original MP4 files')
parser.add_argument('results', type=Path, help='Directory containing audio_sync.csv and frame_results.csv')
parser.add_argument('out', type=Path)
parser.add_argument('--preview', type=Path, help='Optional JPEG of the poster time point')
args = parser.parse_args()
key = '2f4ebdd1'
paths = {i: next(args.videos.glob(f'*{key}_cam{i}.MP4')) for i in range(1,5)}

def timecodes(path):
    raw = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)])
    return np.array([float(f['best_effort_timestamp_time']) for f in json.loads(raw)['frames']])

times = {i: timecodes(path) for i,path in paths.items()}
with (args.results/'audio_sync.csv').open(encoding='utf-8-sig') as file:
    shifts = {int(row['camera']): float(row['shift_vs_cam4_s'])
              for row in csv.DictReader(file) if row['individual_id']==key}

shared_start = max(times[i][0]-shifts[i] for i in paths)
shared_end = min(times[i][-1]-shifts[i] for i in paths)
camera4_indices = np.flatnonzero((times[4]>=shared_start)&(times[4]<=shared_end))
timeline = times[4][camera4_indices]
sample = {i: np.abs(times[i][None,:]-timeline[:,None]-shifts[i]).argmin(1) for i in paths}
for i in paths:
    assert np.all(np.diff(sample[i])>=0)
assert np.all(sample[4]==camera4_indices)
with (args.results/'frame_results.csv').open(encoding='utf-8-sig') as file:
    photo = next(f for f in csv.DictReader(file) if f['frame_id']==f'{key}_f176')
index = int(np.flatnonzero(camera4_indices==176)[0])
assert all(sample[i][index]==int(photo[f'cam{i}_frame']) for i in paths), 'Poster frame mismatch'

def font(size, *choices):
    for choice in choices:
        if Path(choice).is_file():
            return ImageFont.truetype(choice, size)
    raise FileNotFoundError('Install Noto Sans CJK for Japanese captions or use Windows with Meiryo.')

title_font = font(33, '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 'C:/Windows/Fonts/meiryob.ttc', 'C:/Windows/Fonts/meiryo.ttc')
badge_font = font(24, '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 'C:/Windows/Fonts/meiryob.ttc', 'C:/Windows/Fonts/meiryo.ttc')
clock_font = font(26, '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 'C:/Windows/Fonts/consola.ttf', 'C:/Windows/Fonts/meiryo.ttc')
layout = {
    3: dict(x=24,  y=73, name='背面（上）',     crop=(113,399)),
    4: dict(x=966, y=73, name='腹面（下）',     crop=(162,163)),
    2: dict(x=24,  y=573,name='側面（左）',   crop=(152,464)),
    1: dict(x=966, y=573,name='反対側の側面（右）',crop=(259,300)),
}
width,height = 1920,1080
tile_w,tile_h = 930,482
base = Image.new('RGB',(width,height),'#101923')
draw = ImageDraw.Draw(base)
draw.text((24,15),'イモリ２｜4方向の同期映像',font=title_font,fill='#f1f6fb')
draw.line((24,61,1895,61),fill='#30465b',width=2)
base = np.asarray(base).copy()
badges = {}
for i, tile in layout.items():
    label = tile['name']
    span = round(badge_font.getlength(label))
    bg = Image.new('RGBA',(span+33,45),(0,0,0,0))
    d = ImageDraw.Draw(bg)
    d.rounded_rectangle((0,0,bg.width-1,bg.height-1),radius=7,fill=(9,19,30,214))
    d.text((16,5),label,font=badge_font,fill='#ffffff')
    a = np.asarray(bg)
    badges[i] = (a[:,:,:3],a[:,:,3:]/255.0)

class SequentialDecoder:
    def __init__(self,path):
        self.reader = cv2.VideoCapture(str(path))
        assert self.reader.isOpened(), path
        self.current = -1

    def get(self, target):
        assert target>=self.current
        while self.current<target:
            ok, self.frame = self.reader.read()
            if not ok:
                raise RuntimeError(f'Cannot decode frame {self.current+1}')
            self.current += 1
        return self.frame

def compose(j, readers):
    frame = base.copy()
    for i,tile in layout.items():
        bgr = readers[i].get(sample[i][j])
        if i in [3,4]:
            bgr = cv2.rotate(bgr,cv2.ROTATE_90_COUNTERCLOCKWISE)
        assert bgr.shape[:2]==(960,1280)
        u,v = tile['crop']
        patch = cv2.cvtColor(cv2.resize(bgr[v:v+496,u:u+956],(tile_w,tile_h),
                           interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        rgb,alpha = badges[i]
        h,w,_ = rgb.shape
        badge_area = patch[13:13+h,13:13+w]
        badge_area[:] = (rgb*alpha + badge_area*(1-alpha)).astype('uint8')
        x,y = tile['x'],tile['y']
        frame[y:y+tile_h,x:x+tile_w] = patch
    clock = Image.fromarray(frame[:,1600:].copy()[:61])
    ImageDraw.Draw(clock).text((294,33),f'00:{j/30:05.2f}',font=clock_font,fill='#c7daed',anchor='rm')
    frame[:61,1600:] = np.asarray(clock)
    return frame

def main():
    cv2.setNumThreads(2)
    n = len(timeline)
    duration = n/30
    command = ['ffmpeg','-v','warning','-y','-f','rawvideo','-pixel_format','rgb24',
            '-video_size',f'{width}x{height}','-framerate','30','-i','pipe:0',
            '-ss',f'{timeline[0]:.9f}','-i',str(paths[4]),
            '-map','0:v:0','-map','1:a:0','-t',f'{duration:.9f}',
            '-c:v','libx264','-threads','4','-preset','fast','-crf','18',
            '-pix_fmt','yuv420p','-colorspace','bt709','-color_trc','bt709',
            '-color_primaries','bt709','-vf','scale=out_color_matrix=bt709',
            '-c:a','aac','-b:a','128k','-movflags','+faststart',
            '-metadata','title=イモリ２｜4方向の同期映像', str(args.out)]
    readers = {i:SequentialDecoder(path) for i,path in paths.items()}
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        for j in range(n):
            frame = compose(j,readers)
            if args.preview and j==index:
                Image.fromarray(frame).save(args.preview,quality=94)
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait()!=0:
            raise RuntimeError('FFmpeg encoding failed')
    print(json.dumps(dict(frames=n,duration=duration,start=float(timeline[0]),
                          end=float(timeline[-1]),poster_frame=index,
                          maximum_nearest_frame_error_ms={i: float(np.max(np.abs(times[i][sample[i]]-timeline-shifts[i]))*1000)
                                                          for i in paths}),indent=2))

if __name__=='__main__':
    main()
