"""Generate paper figures from audited, measured cohort sessions."""
def plot(out,summary):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D

    colors = ['#465D7C','#AE5424','#007365','#9A6994']
    sizes = [r['n'] for r in summary]
    specs = [
        ('(a)  Online computation','Elapsed time (s)',
         [('online_s','Total'),('upload_s','Client submissions'),('server_accept_s','Acceptance')],1),
        ('(b)  Preparation and share distribution','Elapsed time (s)',
         [('sharing_s','Online sharing'),('offline_s','Offline preparation')],1),
        ('(c)  Recovery and verification','Elapsed time (s)',
         [('recover_s','Recovery + synthesis'),('keycheck_s','Two-row check')],1),
        ('(d)  Selected application messages','Volume (MiB)',
         [('selected_B','Total'),('directory_digest_down_B','Directory hashes'),('upload_up_B','Signed uploads')],2**-20)]
    style = {'svg.hashsalt':'FedFE-cohort-1','svg.fonttype':'path',
             'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
             'axes.spines.right':False,'axes.edgecolor':'#728786','axes.linewidth':.8,
             'axes.titlecolor':'#133338','xtick.color':'#304448','ytick.color':'#304448',
             'axes.labelcolor':'#263B3F','axes.labelsize':9,'axes.titlesize':10.3}
    with mpl.rc_context(style):
        fig,axes=plt.subplots(2,2,figsize=(9.1,7.5))
        fig.subplots_adjust(left=.093,right=.978,top=.934,bottom=.127,hspace=.62,wspace=.28)
        for ax,(title,ylabel,series,factor) in zip(axes.flat,specs):
            ax.grid(axis='y',lw=.65,color='#E0E7E7')
            ax.set_axisbelow(True)
            ax.set_title(title,loc='left',pad=24,weight='semibold')
            ax.set_ylabel(ylabel)
            ax.set_xlabel('Candidate clients')
            ax.tick_params(length=3)
            ymax = 0
            handles = []
            for i,(metric,name) in enumerate(series):
                color,marker,ls = colors[i],['o','s','D'][i],['-','--','-.'][i]
                vals = [r[metric]*factor for r in summary]
                lo = [(r[metric]-r['min_'+metric])*factor for r in summary]
                hi = [(r['max_'+metric]-r[metric])*factor for r in summary]
                ymax = max(ymax,max(y+dy for y,dy in zip(vals,hi)))
                if any(lo) or any(hi):
                    ax.errorbar(sizes,vals,yerr=[lo,hi],color=color,ls='none',capsize=2.3,
                                alpha=.85,elinewidth=.94,capthick=.87)
                ax.plot(sizes,vals,color=color,marker=marker,linestyle=ls,lw=1.5,
                        markersize=4.6,markerfacecolor='white',markeredgewidth=1,zorder=4)
                handles.append(Line2D([0],[0],color=color,linestyle=ls,marker=marker,lw=1.4,
                                      markersize=4.5,markerfacecolor='white',label=name))
            ax.legend(handles=handles,ncol=len(series),bbox_to_anchor=(-.01,1.01),loc='lower left',
                      frameon=False,fontsize=7.5,borderaxespad=0,handlelength=1.7,
                      handletextpad=.4,columnspacing=.8,borderpad=0)
            ax.set_xticks(sizes)
            margin=max(1,(max(sizes)-min(sizes))*.05)
            ax.set_xlim(min(sizes)-margin,max(sizes)+margin)
            ax.set_ylim(0,max(ymax*1.11,.01))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
        count = summary[0]['sessions']
        note = '16 coordinates  ·  Block width 32  ·  Threshold 3  ·  One rejected client'
        if count>1:
            note+='  ·  Medians and ranges across '+str(count)+' sessions per size'
        fig.text(.5,.029,note,ha='center',color='#364E51',fontsize=8.7)
        fig.savefig(out/'cohort.svg',metadata={'Date':None,'Creator':'FedFE'})
        fig.savefig(out/'cohort.png',dpi=400,metadata={'Software':'FedFE'})
        plt.close(fig)
