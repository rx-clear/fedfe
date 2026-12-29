"""Export editable SVG and a high-resolution PNG from the audited layout table."""
from pathlib import Path


def figure(cells,out,width):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    groups = {(r['d'],r['mode'],r['width']):r for r in cells}
    dims = sorted({r['d'] for r in cells})
    positions = list(range(len(dims)))
    series = [('coord','Per-coordinate','#455879','o','-'),
              ('linear','Blockwise','#BD6027','s','--'),
              ('joint','Joint blockwise','#00776B','D','-.')]
    panels = [('proof_B','(a)  Range proof','Proof size (KiB)',1/1024),
              ('generate_s','(b)  Encryption and proof generation','Elapsed time (s)',1),
              ('verify_s','(c)  Verification','Elapsed time (s)',1),
              ('hwm_increment_MiB','(d)  Process memory after warm-up','Peak increase (KiB)',1024)]
    style = {'svg.hashsalt':'FedFE-dimension-v1','svg.fonttype':'path',
             'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
             'axes.spines.right':False,'axes.edgecolor':'#788787','axes.linewidth':0.8,
             'axes.titlecolor':'#122F34','xtick.color':'#304448','ytick.color':'#304448',
             'axes.labelcolor':'#263B3F','axes.labelsize':9,'axes.titlesize':10.2}
    with mpl.rc_context(style):
        fig,axes=plt.subplots(2,2,figsize=(8.35,6.65))
        fig.subplots_adjust(left=.101,right=.978,top=.868,bottom=.134,hspace=.535,wspace=.32)
        for ax,(metric,title,ylabel,factor) in zip(axes.flat,panels):
            ax.grid(axis='y',lw=.6,color='#E0E7E7')
            ax.set_axisbelow(True)
            ax.set_title(title,loc='left',pad=8,weight='semibold')
            ax.set_ylabel(ylabel)
            ax.set_xlabel('Shared update dimension')
            ax.tick_params(length=3)
            ymax=0
            for i,(mode,_,color,marker,style) in enumerate(series):
                data=[groups[d,mode,1 if mode=='coord' else width] for d in dims]
                values=[r[metric]*factor for r in data]
                if metric=='proof_B':
                    ymax=max(ymax,max(values))
                else:
                    lo=[(r[metric]-r['min_'+metric])*factor for r in data]
                    hi=[(r['max_'+metric]-r[metric])*factor for r in data]
                    ymax=max(ymax,max(v+h for v,h in zip(values,hi)))
                    if any(lo) or any(hi):
                        ax.errorbar(positions,values,yerr=[lo,hi],color=color,ls='none',
                                    capsize=2.8,alpha=.8,elinewidth=.95,capthick=.85)
                ax.plot(positions,values,color=color,marker=marker,linestyle=style,lw=1.45,
                        markersize=5.3-i*.35,markeredgewidth=1.05,markerfacecolor='white',zorder=4)
            ax.set_xticks(positions,list(map(str,dims)))
            ax.set_xlim(-.20,max(positions)+.20)
            ax.set_ylim(0,max(ymax*1.13,.1))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
        handles=[Line2D([0],[0],color=c,lw=1.6,marker=marker,markersize=5,
                        markerfacecolor='white',linestyle=style,label=name)
                 for _,name,c,marker,style in series]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.987),
                   frameon=False,ncol=3,handlelength=2.7,columnspacing=2.5)
        n=cells[0]['n']
        note=f'Block width {width}  ·  {n} observation'+('s' if n>1 else '')+' per point'
        if n>1:
            note+='  ·  Markers show medians, bars show minima and maxima.'
        fig.text(.5,.03,note,ha='center',color='#364E51',fontsize=8.4)
        fig.savefig(Path(out)/'dimension.svg',metadata={'Date':None,'Creator':'FedFE'})
        fig.savefig(Path(out)/'dimension.png',dpi=400,metadata={'Software':'FedFE'})
        plt.close(fig)
