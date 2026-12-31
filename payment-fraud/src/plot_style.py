"""图的统一样式：中文字体按系统可用者取用；颜色按固定顺序使用。"""
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
_have={f.name for f in fm.fontManager.ttflist};_zh=[f for f in ('Microsoft YaHei','SimHei','Noto Sans CJK SC','Noto Sans CJK JP','Noto Serif CJK SC','Noto Serif CJK JP','PingFang SC') if f in _have]
C=['#257de0','#f47230','#00b894','#f2a600'];INK='#191919';MUTE='#666666';GRID='#e7e7e7';GRAY='#9a9a9a'
plt.rcParams.update({'font.family':_zh+['DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':GRID,'grid.linewidth':.6,'axes.edgecolor':'#c2c2c2','xtick.color':MUTE,'ytick.color':MUTE,'axes.labelcolor':MUTE,'text.color':INK,'axes.titlesize':11,'axes.titlelocation':'left','lines.linewidth':2,'figure.dpi':150,'legend.frameon':False,'legend.fontsize':9})
def flow(ax,boxes,w=1.0,h=.62,fs=9):
    """boxes: [(列,行,标题,说明,颜色序号)]，按顺序用箭头连接同一行相邻的框。"""
    from matplotlib.patches import FancyBboxPatch
    ax.axis('off');pos=[]
    for c,r,t,s,k in boxes:
        x,y=c*1.25,-r*1.0;ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.05',fc='#ffffff',ec=C[k],lw=1.6));ax.text(x+w/2,y+h*.74,t,ha='center',va='center',fontsize=fs,weight='bold');ax.text(x+w/2,y+h*.33,s,ha='center',va='center',fontsize=fs-2,color=MUTE);pos.append((c,r,x,y))
    for a,b in zip(pos[:-1],pos[1:]):
        if a[1]==b[1]:ax.annotate('',(b[2]-.03 if b[0]>a[0] else b[2]+w+.03,b[3]+h/2),(a[2]+w+.03 if b[0]>a[0] else a[2]-.03,a[3]+h/2),arrowprops=dict(arrowstyle='->',color=MUTE,lw=1.2))
        else:ax.annotate('',(b[2]+w/2,b[3]+h+.03),(a[2]+w/2,a[3]-.03),arrowprops=dict(arrowstyle='->',color=MUTE,lw=1.2))
    ax.set_xlim(-.08,max(p[2] for p in pos)+w+.08);ax.set_ylim(min(p[3] for p in pos)-.08,h+.1)
