"""Render the coastal basin, execution replay and reassignment cases."""

import argparse
import csv
import json
from pathlib import Path
import math

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
from PIL import Image

INK="#233449"
BLUE="#24678e"
RED="#a63a37"
AMBER="#a35c21"
TEAL="#28715f"
MUTE="#5c6975"
TIMES=(0,15,30,45,60)
mpl.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","STIXGeneral"],
                     "font.size":8,"pdf.fonttype":42,"axes.labelsize":8,"axes.edgecolor":"#74828c",
                     "axes.labelcolor":INK,"text.color":INK,"axes.spines.top":False,
                     "axes.spines.right":False,"xtick.color":INK,"ytick.color":INK,
                     "axes.linewidth":.55})


def show(ax,path,*,projection=False):
    with Image.open(path) as image:
        if image.width<1920:
            raise ValueError(f"Native frame resolution is too small: {path}")
        if projection:
            # Remove a fixed narrow margin around the calibrated vertical image.
            inset=round(.055*image.width)
            image=image.crop((inset,inset,image.width-inset,image.height-inset))
        ax.imshow(np.asarray(image))
    ax.axis("off")


def title(ax,text,y=-.05):
    ax.text(.5,y,text,transform=ax.transAxes,ha="center",va="top",weight="bold",fontsize=8)


def callout(ax,text,anchor,end):
    ax.annotate(text,anchor,xytext=end,xycoords="axes fraction",color="white",fontsize=8,
                va="center",ha="left",path_effects=[patheffects.withStroke(linewidth=1.7,foreground=INK)],
                arrowprops={"arrowstyle":"-","color":"white","lw":.75,"shrinkA":2,"shrinkB":1})


def save(fig,path):
    fig.savefig(path,dpi=320,facecolor="white",metadata={"Title":path.stem,"Creator":"SkimCue"})
    plt.close(fig)


def environment(root,dst):
    frames=root/"skimcue"
    fig=plt.figure(figsize=(3.47,1.94))
    overview=fig.add_axes([.005,.140,.670,.805])
    show(overview,frames/"overview_00.png")
    callout(overview,"Gateway",(.75,.77),(.69,.90))
    callout(overview,"Eight skimmers",(.37,.34),(.06,.15))
    title(overview,"(a) Coastal basin",-.045)
    detail=fig.add_axes([.685,.579,.309,.416])
    show(detail,frames/"detail_00.png")
    callout(detail,"Antenna",(.39,.80),(.06,.90))
    callout(detail,"Intake",(.67,.22),(.21,.10))
    title(detail,"(b) Bow detail",-.05)
    field=fig.add_axes([.698,.080,.280,.457])
    show(field,frames/"top_30.png",projection=True)
    scale = 1/(2*8.2*math.tan(.81/2)*.89)
    field.plot([.08,.08+scale],[.095,.095],transform=field.transAxes,color="white",lw=1.15,
               path_effects=[patheffects.withStroke(linewidth=2.3,foreground=INK)])
    field.text(.08+scale/2,.125,"1 m",transform=field.transAxes,color="white",fontsize=8,
               ha="center",path_effects=[patheffects.withStroke(linewidth=1.65,foreground=INK)])
    title(field,"(c) Oil field, 30 s",-.045)
    save(fig,dst/"coastal_basin.pdf")


def trace(path):
    with path.open(newline="") as fp:
        rows=list(csv.DictReader(fp))
    return {key:np.array([float(row[key]) for row in rows]) for key in rows[0]}


def packet_raster(ax, log, group, method, method_color):
    lanes = (
        ("grant", "Grant", TEAL),
        ("report", "Report", BLUE),
        ("full", "Command", AMBER),
        ("renew", "Renewal", RED),
    )
    top = (7.75, 3)[group]
    ax.axhspan(top-3.48, top+.51, color=("#f7f4f3", "#f2f6f8")[group], lw=0, zorder=0)
    ax.text(-.29, top-1.5, method, transform=ax.get_yaxis_transform(),
            rotation=90, ha="center", va="center", color=method_color, weight="bold", fontsize=7)
    for i, (kind, label, color) in enumerate(lanes):
        y = top-i
        ax.text(-.018, y, label, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=7, color=color)
        packets = [p for p in log["packets"] if p["kind"] == kind]
        sent = [p["emission"] for p in packets if p["status"] != "erased"]
        erased = [p["emission"] for p in packets if p["status"] == "erased"]
        ax.vlines(sent, y-.40, y+.20, color=color, lw=.13 if kind == "full" else .33)
        # Erasures occupy the top of their own lane, clear of nearby ticks.
        ax.plot(erased, [y+.36]*len(erased), ls="", marker="x", color=color, ms=1.10, mew=.30)



def execution(root,dst):
    original_height, height = 2.87, 3.13
    fig=plt.figure(figsize=(7.05,height))
    methods=(("skimcue","SkimCue",RED),("ask-type","Ask-type",BLUE))
    # Keep the other panels at their original physical size.
    def upper(y):
        return (y*original_height+height-original_height)/height

    mass_ax=fig.add_axes([.585,.141*original_height/height,.382,.145*original_height/height])
    events_ax=fig.add_axes([.144,.40/height,.346,.855/height])
    for row,(method,label,color) in enumerate(methods):
        data=root/method
        series=trace(data/"trace.csv")
        with (data/"events.json").open() as fp:
            log=json.load(fp)
        fig.text(.047,upper(.814-row*.273),label,rotation=90,ha="center",va="center",
                 color=color,fontsize=8.7,weight="bold")
        for col,time in enumerate(TIMES):
            x=.088+col*.179
            ax=fig.add_axes([x,upper(.701-row*.273),.165,.242*original_height/height])
            show(ax,data/f"top_{time:02d}.png")
            if row==0:
                ax.set_title(f"{time} s",pad=2,color=INK,fontsize=8)
            at=int(np.argmin(np.abs(series["time_s"]-time)))
            assert abs(series["time_s"][at]-time)<1e-9
            ax.text(.5,-.02,f'{int(series["task_bytes"][at])} B',
                    transform=ax.transAxes,va="top",ha="center",fontsize=7.6)
        mass_ax.plot(series["time_s"],series["mass"],color=color,lw=1.35,
                     ls="-" if row==0 else "--",label=label)
        packet_raster(events_ax, log, row, label, color)
    events_ax.set(xlim=(-.5,60.5),ylim=(-.52,8.30),yticks=[])
    events_ax.spines["left"].set_visible(False)
    mass_ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),ncol=2,frameon=False,fontsize=7.6)
    mass_ax.axvspan(12,45,color="#e8eced",alpha=.85,zorder=0)
    mass_ax.set(xlim=(-.5,60.5),ylabel="Mass (U)")
    mass_ax.grid(axis="y",lw=.5,ls="--",color="#d4dce1")
    for ax in (events_ax,mass_ax):
        ax.set_xticks(TIMES)
        ax.tick_params(axis="x",length=2.5,pad=2.3,labelsize=7.6)
        ax.set_xlabel("Mission time (s)",labelpad=-.5)
    fig.text(.48,upper(.369),"(a) Overhead views and cumulative emitted bytes",ha="center",weight="bold")
    fig.text(.317,.017,"(b) Packet emissions",ha="center",weight="bold")
    fig.text(.775,.024*original_height/height,"(c) Remaining pollutant mass",ha="center",weight="bold")
    save(fig,dst/"paired_cleanup.pdf")


REASSIGN_FIGURE = "reassignment_cases"
REASSIGN_CASES = (("held","Held",BLUE,"--"),("early","Early",RED,"-"),
                  ("delayed","Delayed",AMBER,"-."),("limited","Early, limited",TEAL,":"))


def reassignment(root,dst):
    fig=plt.figure(figsize=(7.05,3.1))
    path_ax=fig.add_axes([.058,.205,.254,.301])
    collect_ax=fig.add_axes([.398,.205,.254,.301])
    mass_ax=fig.add_axes([.736,.205,.248,.301])
    for i,(key,name,color,style) in enumerate(REASSIGN_CASES):
        case=root/key
        ax=fig.add_axes([.042+i*.245,.581,.192,.375])
        show(ax,case/"top_17600ms.png")
        ax.text(.5,1.025,name,transform=ax.transAxes,ha="center",va="bottom",
                weight="bold",color=color)
        data=trace(case/"trace.csv")
        path_ax.plot(data["middle_x"],data["middle_y"],color=color,ls=style,lw=1.15)
        path_ax.plot(data["middle_x"][-1],data["middle_y"][-1],"o",ms=3,color=color,mfc="white")
        collect_ax.plot(data["time_s"],data["middle_collected"],color=color,ls=style,lw=1.15)
        mass_ax.plot(data["time_s"],data["mass"],color=color,ls=style,lw=1.15)
    path_ax.set(xlabel="Position x (m)",ylabel="Position y (m)")
    collect_ax.set(xlabel="Mission time (s)",ylabel="Removal (U)",xlim=(0,22.4))
    mass_ax.set(xlabel="Mission time (s)",ylabel="Mass (U)",xlim=(0,22.4))
    for ax in (collect_ax,mass_ax):
        ax.axvspan(6.4,9.6,color="#e8eced",zorder=0)
        ax.set_xticks((0,6.4,13.44,22.4),labels=("0","6.4","13.44","22.4"))
    for ax in (path_ax,collect_ax,mass_ax):
        ax.grid(lw=.45,ls="--",color="#d4dce1")
    for x,y,label in ((.5,.544,"(a) Native overhead views at 17.6 s"),
                      (.185,.025,"(b) Middle-vessel path"),(.525,.025,"(c) Middle-vessel removal"),
                      (.86,.025,"(d) Remaining pollutant mass")):
        fig.text(x,y,label,ha="center",weight="bold")
    save(fig,dst/(REASSIGN_FIGURE+".pdf"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--reassignment",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    if args.reassignment:
        reassignment(args.runs,args.output)
        return
    summaries=[]
    for method in ("skimcue","ask-type"):
        summaries.append(json.loads((args.runs/method/"summary.json").read_text()))
    for key in ("trial_index","source_centers","initial_mass","released","frames"):
        assert summaries[0][key]==summaries[1][key],key
    environment(args.runs,args.output)
    execution(args.runs,args.output)


if __name__=="__main__":
    main()
