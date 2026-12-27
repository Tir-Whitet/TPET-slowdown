#!/usr/bin/env python3
"""Figure 7 R3: Stage050 vertical qV decomposition layout under W2."""
from __future__ import annotations
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from paper_qc04_r3_common import *

STEM="F7_W2"; WIDTH_MM,HEIGHT_MM=170,100
TERMS=("actual_anomaly","dynamic","moisture_state","interaction")
LABELS={"actual_anomaly":"Actual","dynamic":"Dynamic","moisture_state":"Moisture state","interaction":"Interaction"}
COLORS={"actual_anomaly":"#303030","dynamic":"#C95768","moisture_state":"#82ADD0","interaction":"#AAAAAA"}
A=(0.085,0.490,0.780,0.400);B=(0.085,0.090,0.780,0.250)

def main()->None:
    setup_style(); annual=pd.read_csv(DATA/"04_F7_qvn_annual.csv"); trends=pd.read_csv(DATA/"04_F7_qvn_trends.csv")
    east=annual[annual.macro_boundary.eq("East")].sort_values("year")
    fig=plt.figure(figsize=(WIDTH_MM*MM,HEIGHT_MM*MM)); ax=fig.add_axes(A); ab=fig.add_axes(B)
    transition_band(ax); endpoints={}
    for term in TERMS:
        values=east[term].to_numpy()*1e3
        segmented_line(ax,east.year,values,COLORS[term],lw=1.25 if term in ("actual_anomaly","dynamic") else .92,
                       alpha=.92 if term in ("actual_anomaly","dynamic") else .78,marker=False)
        endpoints[term]=(float(east.year.iloc[-1]),float(values[-1]))
    for term in ("actual_anomaly","dynamic"):
        fit_segment(ax,east.year,east[term]*1e3,PRE,COLORS[term],lw=1.55)
        fit_segment(ax,east.year,east[term]*1e3,POST,COLORS[term],lw=1.55,ls=(0,(3,2)))
    ax.axhline(0,color="#777777",lw=.55);ax.set(xlim=(1981.5,2022.5),xticks=(1982,1990,1997,2002,2010,2022),
        ylabel="East 500-hPa qV anomaly\n(10⁻³ kg kg⁻¹ m s⁻¹)")
    finish_axis(ax);panel_label(ax,"a")
    for term,offset in {"dynamic":4,"actual_anomaly":-4,"moisture_state":-1,"interaction":3}.items():
        ax.annotate(LABELS[term],xy=endpoints[term],xytext=(6,offset),textcoords="offset points",ha="left",va="center",
                    color=COLORS[term],fontsize=7.4,clip_on=False)

    w2=trends[trends.scheme.eq("W2")]; regions=("East","South","North");x=np.arange(3);width=.18
    for i,term in enumerate(TERMS):
        values=[float(w2[(w2.boundary.eq(r))&(w2.component.eq(term))].delta_slope.iloc[0])*1e4 for r in regions]
        ab.bar(x+(i-1.5)*width,values,width,color=COLORS[term],alpha=.86)
    ab.axhline(0,color="#777777",lw=.65);ab.set(xticks=x,xticklabels=regions,ylabel="Δslope\n(10⁻⁴ kg kg⁻¹ m s⁻¹ yr⁻¹)")
    finish_axis(ab,grid=True);panel_label(ab,"b")
    ab.legend(handles=[Patch(facecolor=COLORS[t],label=LABELS[t]) for t in TERMS],ncol=4,loc="lower center",
              bbox_to_anchor=(.5,1.015),frameon=False,handlelength=1,handletextpad=.35,columnspacing=.8,borderaxespad=0)
    save(fig,STEM)
    write_layout_qa(STEM,{"width_mm":WIDTH_MM,"height_mm":HEIGHT_MM,"panel_b_to_a_height_ratio":B[3]/A[3],
                          "horizontal_center_offset_fraction":0.0})

if __name__=="__main__":main()
