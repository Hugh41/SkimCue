"""Render English previews of the shared link and archived execution replay."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
BG, INK, MUTED, LINE = "#f0f5f8", "#173042", "#466174", "#d1dee6"
BLUE, RED, GREEN, AMBER = "#24628a", "#a83c42", "#286958", "#9f5926"
WHITE = "#ffffff"


@lru_cache(maxsize=None)
def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def label(draw, point, message, size=22, color=INK, *, anchor="lm", bold=False):
    draw.text(point, message, fill=color, font=font(size,bold), anchor=anchor)


def base(title, subtitle):
    image = Image.new("RGB", (960, 520), BG)
    draw = ImageDraw.Draw(image)
    label(draw,(27,30),title,26,bold=True)
    label(draw,(27,66),subtitle,16,MUTED)
    return image, draw


def save(frames, destination):
    # Build a common palette to avoid flicker between frames.
    strip=Image.new("RGB",(420,240*len(frames[::8])),BG)
    for i,frame in enumerate(frames[::8]):
        crop=frame.resize((420,228),Image.Resampling.LANCZOS)
        strip.paste(crop,(0,i*240))
    palette=strip.quantize(colors=112,method=Image.Quantize.MEDIANCUT)
    indexed=[frame.quantize(palette=palette,dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(destination,save_all=True,append_images=indexed[1:],
                    duration=80,loop=0,optimize=True,disposal=1)


def shared_link(destination):
    frames=[]
    lanes = [
        ("Ask", ((0,"Grant",BLUE,41),(41,"Report",BLUE,81),(122,"Command",AMBER,57)),
         "The report uses service. Guidance arrives after expiry."),
        ("Send guidance", ((0,"Command",AMBER,57),),
         "New guidance arrives while the vessel can still move."),
        ("Wait", (), "Existing guidance expires without a replacement."),
    ]
    x0,xmax,deadline=250,845,575
    for t in range(76):
        image,draw=base("Three choices on one shared link","Schematic sequence with packet bars scaled by emitted bytes")
        head=x0+min(t,64)*9.3
        for i,(name,packets,note) in enumerate(lanes):
            y=109+i*121
            draw.rounded_rectangle((25,y-12,934,y+99),10,fill=WHITE,outline=LINE,width=2)
            label(draw,(42,y+12),name,20,bold=True)
            draw.line((x0,y+18,xmax,y+18),fill=LINE,width=2)
            for offset,text,color,width in packets:
                left=x0+round(offset*3.2)
                right=left+round(width*3.2)
                if head<=left:
                    continue
                draw.rounded_rectangle((left,y+1,min(right,head),y+35),4,fill=color)
                if head>left+55:
                    label(draw,(left+8,y+18),text,15,WHITE)
            draw.line((deadline,y-1,deadline,y+63),fill=MUTED,width=2)
            if head>=deadline:
                label(draw,(deadline+7,y+55),"Old command expires",13,MUTED)
            label(draw,(42,y+80),note,16)
        draw.line((x0,490,xmax,490),fill=LINE,width=3)
        draw.line((x0,490,min(head,xmax),490),fill=GREEN,width=3)
        label(draw,(873,489),"Time",14,MUTED)
        frames.append(image)
    save(frames,destination)


def replay(destination):
    data_dir=ROOT/"experiments/paired_execution/illustration"
    cases=((json.loads((data_dir/"joint.json").read_text()),"Joint scheduling",RED),
           (json.loads((data_dir/"separated.json").read_text()),"Separate scheduling",BLUE))
    count=len(cases[0][0]["masses"])
    sizes={"grant":41,"report":81,"full":57,"renew":41}
    for case,_,_ in cases:
        sent=sum(sizes[p["kind"]] for p in case["events"]["packets"] if p["emitted"])
        if sent!=case["events"]["metrics"]["task_IP_bytes"]:
            raise ValueError("Replay packet lengths disagree with the byte ledger.")
    frames=[]
    size=237
    for i in range(0,count,8):
        t=i*.05
        image,draw=base("Matched execution replay","Recorded finite-volume simulation with a shared link allowance")
        label(draw,(930,35),f"{t:04.1f} s",23,MUTED,anchor="rm",bold=True)
        for j,(case,name,color) in enumerate(cases):
            left=31+j*464
            draw.rounded_rectangle((left,103,left+430,481),12,fill=WHITE,outline=LINE,width=2)
            label(draw,(left+18,130),name,20,color,bold=True)
            x0,y0=left+19,154
            draw.rectangle((x0,y0,x0+size,y0+size),fill="#e3eef2",outline=LINE,width=2)

            def point(row):
                return x0+row[0]*size/3, y0+size-row[1]*size/3

            for boat in range(len(case["trajs"][0])):
                points=[point(row[boat]) for row in case["trajs"][:i+1:2]]
                if len(points)>1:
                    draw.line(points,fill=color,width=2)
                x,y=point(case["trajs"][i][boat])
                draw.ellipse((x-6,y-6,x+6,y+6),fill=color,outline=WHITE)
                label(draw,(x+8,y-8),str(boat+1),13,color)
            emitted=sum(sizes[p["kind"]] for p in case["events"]["packets"]
                        if p["emitted"] and p["start"]<=t+1e-9)
            label(draw,(left+273,182),"Remaining",16,MUTED)
            label(draw,(left+273,211),f"{case['masses'][i]:.2f} U",22,color,bold=True)
            label(draw,(left+273,265),"Emitted so far",16,MUTED)
            label(draw,(left+273,294),f"{emitted} B",22,color,bold=True)
            mini=(left+21,405,left+409,445)
            draw.rectangle(mini,fill=BG)
            mass=case["masses"]
            graph=[(mini[0]+k*(mini[2]-mini[0])/(count-1),
                    mini[3]-(mass[k]-3.4)*(mini[3]-mini[1])/2.3)
                   for k in range(i+1)]
            if len(graph)>1:
                draw.line(graph,fill=color,width=2)
            label(draw,(left+20,462),"Remaining mass over mission time",14,MUTED)
        frames.append(image)
    frames.extend([frames[-1]]*13)
    save(frames,destination)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"artifacts"/"animations")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    shared_link(args.output/"shared_link.gif")
    replay(args.output/"execution_replay.gif")


if __name__=="__main__":
    main()
