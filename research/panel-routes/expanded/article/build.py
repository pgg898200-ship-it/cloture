"""Build the self-contained article and its SVG figures. Python with NumPy and Matplotlib."""
import argparse
from collections import Counter
import csv
import gzip
import io
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'archive'))
from analyze import summarize
INK='#162725'; BLUE='#1950ad'; ORANGE='#b74726'; FAINT='#d7dfd9'; DIM='#50645e'; MINT='#d6e8dc'
COLORS=[BLUE,ORANGE,'#62746e']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'svg.fonttype':'none','svg.hashsalt':'routes-2026',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':FAINT,'xtick.color':DIM,'ytick.color':DIM,'axes.labelcolor':INK,'text.color':INK})
LAYOUTS={'0010111001':'5 + 5','0010111022':'4 + 4 + 2','0010112022':'4 + 3 + 3',
         '0010112233':'3 + 3 + 2 + 2','0010112222':'3 + 3 + 4 (four moved)',
         '0012123344':'2 + 2 + 2 + 2 + 2','0012345678':'One pair + eight singles','0213456789':'Ten singles'}
SUBJECTS=['biology','business','chemistry','computer science','economics','engineering','health','history','law','math','other','philosophy','physics','psychology']
def svg(fig,path,alt):
    buf=io.StringIO();fig.savefig(buf,format='svg',metadata={'Date':None},bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
    source=buf.getvalue();source=source[source.index('<svg'):]
    source=re.sub(r'width="[\d.]+pt" height="[\d.]+pt"','',source,count=1)
    source=source.replace('<svg ',f'<svg role="img" aria-label="{alt}" class="scientific scrollable" ',1)
    path.write_text(source)
    return source

def frontier(raw,path):
    fig,axes=plt.subplots(1,2,figsize=(11.2,3.8),gridspec_kw={'width_ratios':[1.25,1]})
    for ax in axes:
        ax.spines['bottom'].set_visible(False);ax.grid(axis='y',color=FAINT,lw=.8);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
    routes=lambda r,k:[int(v[k]) for v in raw if int(v['max_new'])==r and int(v['max_moves'])<=6]
    ax=axes[0]
    ax.plot(range(7),routes(2,'max_en_all'),color=BLUE,marker='o',lw=2.2,label='Up to 4 routes')
    ax.plot(range(7),routes(1,'max_en_all'),color=ORANGE,marker='s',lw=1.9,ls='--',label='Up to 3 routes')
    ax.set(ylim=(-15,610),yticks=[0,150,300,450,588],xticks=range(7),xlabel='Calls moved',ylabel='Certified English items')
    ax.legend(frameon=False,loc='lower right',fontsize=10);ax.set_title('Best fixed placement',loc='left',fontsize=13,fontweight='semibold')
    ax=axes[1];x=range(2,7)
    ax.plot(x,routes(2,'max_en_all')[2:],color=BLUE,marker='o',lw=2.2,label='Selected after seeing votes')
    ax.plot(x,routes(2,'blind_en_all')[2:],color=DIM,marker='D',ls='--',lw=1.7,label='Balanced without votes')
    ax.set(ylim=(424,530),yticks=[430,450,470,490,510,530],xticks=range(2,7),xlabel='Calls moved')
    ax.legend(frameon=False,loc='lower right',fontsize=9.5);ax.set_title('Four routes, expanded vertical scale',loc='left',fontsize=13,fontweight='semibold')
    fig.tight_layout(w_pad=3)
    return svg(fig,path,'English routing frontier. With four routes the best placement certifies 438, 468, 512, 515 and 516 panels at two through six moves.')
def groups(vector):
    return [[i for i,x in enumerate(vector) if x==y] for y in sorted(set(vector))]
def worst(votes,vec,dev=False):
    c=Counter(v for v in votes if v!='?')
    a=min('ABCDEFGHIJ',key=lambda l:-c[l]);domains=groups(vec)
    developers=groups('0012233445') if dev else [[]]
    best=None
    for route in domains:
        for d in developers:
            changed=set(route)|set(d)
            survived=Counter(v for j,v in enumerate(votes) if j not in changed and v!='?')
            b=min((l for l in 'ABCDEFGHIJ' if l!=a),key=lambda l:-survived[l])
            k=len(votes)-sum(survived.values());gap=survived[a]-survived[b]-k
            if best is None or gap<best[0]:best=gap,a,b,changed
    return best
def scopes(path):
    fig,ax=plt.subplots(figsize=(11.2,3.72));ax.set(xlim=(0,16),ylim=(-.5,4.0));ax.axis('off')
    rows=[('8 routes · two pairs','0011234567',0),('9 routes · dissent outside the pair','0012345678',2),('9 routes · dissent inside the pair','0012345678',0),('10 routes · dissent anywhere','0123456789',2)]
    for j,(title,vec,i) in enumerate(rows):
        y=3-j
        vote=''.join('B' if k==i else 'A' for k in range(10));gap,_,b,affected=worst(vote,vec,True)
        left=6.15
        ax.text(0,y+.22,title,va='center',fontsize=12)
        for route in groups(vec):
            w=len(route)*.59+.08;ax.add_patch(FancyBboxPatch((left-.04,y-.12),w,.69,boxstyle='round,pad=.012,rounding_size=.07',facecolor='white',edgecolor='#93a8a0',linewidth=1))
            for k in route:
                changed=k in affected; label=b if changed else vote[k]
                col=ORANGE if changed else BLUE if label=='B' else MINT
                ax.add_patch(Rectangle((left+.025,y-.055),.52,.55,color=col))
                ax.text(left+.28,y+.215,label,ha='center',va='center',color='white' if col!=MINT else INK,fontweight='bold',fontsize=10);left+=.59
            left+=.17
        ax.text(15.96,y+.22,f'A wins {(10+gap)//2}–{(10-gap)//2}' if gap>0 else ('Tie 5–5' if gap==0 else f'B wins {(10-gap)//2}–{(10+gap)//2}'),va='center',ha='right',color=BLUE if gap>0 else ORANGE,fontweight='bold')
    ax.text(0,3.78,'Outline = one route',fontsize=10,color=DIM)
    ax.text(6.12,3.78,'■',color=ORANGE);ax.text(6.43,3.78,'Affected by route or developer',fontsize=10,color=DIM)
    ax.text(11.28,3.78,'■',color=BLUE);ax.text(11.59,3.78,'Existing dissent outside fault',fontsize=10,color=DIM)
    return svg(fig,path,'Mixed failures. Eight routes can force a tie with one dissent. Nine routes protect a lone dissent inside the sole pair. Ten routes protect it anywhere.')
def cohort(m,a,c,path):
    keys=['5+5','4+4+2','4+3+3']
    designs=[t['shape'] for t in a['all']['layouts']]
    fig,ax=plt.subplots(figsize=(10.8,3.65))
    y=np.arange(3)*1.32
    for i,k in enumerate(keys):
        col=('#adbeb5',BLUE,ORANGE)[i]
        vals=[100*m['all']['layouts'][designs.index(k)]['coverage'],100*a['all']['layouts'][designs.index(k)]['coverage'],100*c[k.replace('+','/')]['mean_item_probability']]
        yy=y+(i-1)*.28
        ax.barh(yy,vals,color=col,height=.23,label=k.replace('+',' + '))
        for yi,v in zip(yy,vals):ax.text(v+1.05,yi,f'{v:.1f}%' if v else '0%',va='center',fontsize=10,color=col if v else DIM)
    ax.set_yticks(y,['Multilingual models','Archived five-shot models','Human image labels']);ax.invert_yaxis()
    ax.tick_params(length=0,pad=7);ax.set(xlim=(0,100),xticks=[0,20,40,60,80,100],xlabel='Share of panels certified (%)')
    ax.grid(axis='x',color=FAINT);ax.set_axisbelow(True);ax.legend(loc='upper center',bbox_to_anchor=(.57,1.18),ncol=3,frameon=False)
    fig.tight_layout();return svg(fig,path,'Exact average certified coverage across route assignments for three cohorts. Results depend strongly on voter agreement.')
def matched(path):
    data=json.loads((ROOT/'matched/results.json').read_text())
    fig,ax=plt.subplots(figsize=(10.8,3.3))
    sections=[data['groups'],data['both_panels_complete']['groups']]
    names=[]; positions=[3.4,2.65,1.35,.6]
    for j,group in enumerate(sections):
        for index,shape in enumerate(['4+4+2','4+3+3']):
            y=positions[2*j+index]
            vals=[]
            for tag in ['archive','lite_english']:
                results=group[tag]
                records=results['layouts'] if isinstance(results,dict) else results
                vals.append(100*next(r['coverage'] for r in records if r['shape']==shape))
            ax.plot(vals,[y,y],color='#b7c9bf',lw=2.7,zorder=1)
            for x,c,alt in zip(vals,[ORANGE,BLUE],[False,True]):
                ax.scatter([x],[y],s=68,color=c,zorder=3)
                ax.text(x+(1.55 if alt else -1.55),y,f'{x:.1f}%',va='center',ha='left' if alt else 'right',color=c,fontweight='bold',fontsize=11)
            names.append(('509 matched' if j==0 else '405 complete')+'  ·  '+shape)
    for name,c in [('Five-shot archive',ORANGE),('Newer English panel',BLUE)]:
        ax.scatter([],[],s=50,color=c,label=name)
    ax.set(yticks=positions,yticklabels=names,xticks=[0,20,40,60,80,100],xlim=(0,100),ylim=(0,4),xlabel='Panels with a guaranteed winner (%)')
    ax.tick_params(length=0,pad=8);ax.set_axisbelow(True);ax.grid(axis='x',color=FAINT)
    ax.axhline(2.0,color=FAINT,lw=1);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.22),ncol=2)
    fig.tight_layout();return svg(fig,path,'At 4+4+2, the newer panel certifies 75.8 percent and the archive certifies 25.1 percent on identical items. A large gap persists on complete panels and at 4+3+3.')

def main(output):
    data=json.load(gzip.open(ROOT/'multilingual/votes.json.gz'))
    rows=data['rows']; languages=sorted(set(r['language'] for r in rows))
    metrics=summarize([(r['language'],r['target'],''.join('?' if v=='[invalid]' else v for v in r['votes'])) for r in rows])
    (HERE/'multilingual_assignment_results.json').write_text(json.dumps(metrics,indent=2)+'\n')
    figdir=HERE/'figures';figdir.mkdir(exist_ok=True)
    archive=json.loads((ROOT/'archive/results.json').read_text())['groups']
    cifar=json.loads((ROOT/'replication/cifar_results.json').read_text())['all_uniform_selections']
    with (ROOT/'frontier/results/frontier.csv').open() as f:front=list(csv.DictReader(f))
    items={};coverage={};summary={}
    for lang in languages:
        rr=sorted((r for r in rows if r['language']==lang),key=lambda x:(x['subject'],x['source_id']))
        items[lang]=[[r['source_id'],SUBJECTS.index(r['subject']),r['target'],''.join('?' if x=='[invalid]' else x for x in r['votes'])] for r in rr]
        coverage[lang]={}
        for layout in LAYOUTS:
            flags=[]
            for _,_,gold,ballot in items[lang]:
                gap,a,_,_=worst(ballot,layout)
                flags.append('0' if gap<=0 else '1' if a==gold else '2')
            coverage[lang][layout]=''.join(flags)
        summary[lang]={v:[len(s)-s.count('0'),s.count('2')] for v,s in coverage[lang].items()}
    (HERE/'atlas_counts.json').write_text(json.dumps(summary,indent=2)+'\n')
    for lang in languages:
        assert [x[0] for x in items['en']]==[x[0] for x in items[lang]]
    assert sum(summary[l]['0010111022'][0] for l in languages)==4137
    assert sum(summary[l]['0010112233'][0] for l in languages)==4879
    fig,axes=plt.subplots(2,5,figsize=(11.9,4.4))
    from matplotlib.colors import ListedColormap
    cmap=ListedColormap(['#c5cfc9',BLUE,ORANGE])
    for ax,l in zip(axes.flat,['en','ar','de','id','ja','ko','pt','ru','sw','zh']):
        f=coverage[l]['0010111022'];img=np.array(list(map(int,f))).reshape(21,28)
        ax.imshow(img,interpolation='nearest',vmin=0,vmax=2,cmap=cmap);ax.set_title(f'{l.upper()}    {588-f.count("0")}/588',fontsize=11,loc='left');ax.axis('off')
    fig.tight_layout()
    svg(fig,figdir/'atlas.svg','One cell per question-language panel, under the 4+4+2 repair. Blue is a certificate matching the key, orange differs, gray can tie or change.')
    replacements={
      'DATA':json.dumps({'models':data['models'],'subjects':SUBJECTS,'items':items,'coverage':coverage,'layouts':LAYOUTS},separators=(',',':')),
      'JS':(HERE/'interact.js').read_text(),
      'FRONTIER_FIG':frontier(front,figdir/'frontier.svg'),
      'SCOPE_FIG':scopes(figdir/'joint-faults.svg'),
      'COHORT_FIG':cohort(metrics,archive,cifar,figdir/'cohorts.svg'),
      'MATCHED_FIG':matched(figdir/'matched.svg'),
      'MULTI_FINDING':'The minimum two-move repair certified 4,137 of 5,880 panels (70.4%). English accounted for 438 certificates and Swahili for 319. In Swahili mathematics both GPT models returned blank responses on the same 68 questions. We kept those slots unresolved. Across all languages, 172 of the certified unanimous answers disagreed with the supplied key.',
      'TRANSFER':'Across all ten languages, the best single four-move placement certified 4,904 panels. Choosing placements separately after seeing each panel would inflate that count to 5,162. To test a deployable choice, we selected one placement using 292 English questions and reserved all translations of the other 296. On their 2,664 non-English panels, the learned placement certified 2,234 and the size-only rule certified 2,231. The difference was +0.11 percentage points. A paired bootstrap over source questions gave a 95% interval of −0.34 to +0.56 points. Balancing the routes captured nearly all the gain on held-out questions.',
      'LAYER_FINDING':'The joint-failure replay reflects that threshold. All 825 minimum-move five-route pairings certified the same 4,137 unanimous panels. The 20 nine-route layouts obtainable with seven moves certified 4,168–4,325. Ten singleton routes certified 4,824. These results allow one route and one developer to fail. Under a policy permitting any two events, the two events may both hit developers. Then even ten singleton routes again certify only the 4,137 unanimous panels.',
      'COHORT_FINDING':f'The 4+3+3 layout certified {100*metrics["all"]["layouts"][2]["coverage"]:.1f}% of multilingual panels on average, 30.9% of panels in the five-shot archive and 79.6% of human image panels. On the archive, 2,803 of 120,320 slots were unresolved after checking item identity, ordered options, subject and key. Removing duplicate question-and-option texts changed coverage by at most 0.064 percentage points across six layouts.',
      'AUDIT':'Independent programs checked the route thresholds across all 115,975 partitions of ten named slots and all ten lone-dissent positions. A separate counting method verified all 102 archive cohort-by-layout cells, including integer certificate counts and answer-key disagreements. For CIFAR-10H, a closed-form count integrates over all ten-rater draws without Monte Carlo sampling.',
      'SOURCE':'https://github.com/pgg898200-ship-it/cloture/tree/research/panel-route-certificates/research/panel-routes/expanded'
    }
    doc=(HERE/'template.html').read_text()
    for k,v in replacements.items(): doc=doc.replace('@@'+k+'@@',v)
    assert '@@' not in doc
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(doc)
    print('Article bytes',output.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'index.html')
    main(p.parse_args().output)
