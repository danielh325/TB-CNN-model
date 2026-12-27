"""Write docs/data.js from the measured numbers. usage: make_page_data.py web (reads results.json, page-checks.json, marks.json, controls.json, samples.json, normal.json, typical.json)"""
import json,math,os,sys
J=lambda f:json.load(open(f)); web=sys.argv[1]; R,K,M,C,N,T=J('results.json'),J('page-checks.json'),J('marks.json'),J('controls.json'),J('normal.json'),J('typical.json'); names=list(N['scores']); P,G=R[web]['places'],R['page']; START=50
W={'Shenzhen':'Shenzhen, China','Montgomery':'Montgomery, US','Delhi':'Delhi, India','Pakistan':'Pakistan *','Brazil':'Brazil *'}; HARD=('Shenzhen','Montgomery','Delhi'); pc=lambda v:round(100*v); mean=lambda c:sum(C[c][n]['auc'] for n in HARD)/3; acc=lambda c:pc(C[c]['all']['acc']); I=P['India']; h=K['hide']
rows=''.join(f"<tr><td>{w}, <span>{P[k]['n']:,} X-rays</span></td><td>{P[k]['auc']:.2f}</td>{''.join(f"<td>{P[k][m]:.2f}</td>" for m in('acc','prec','sens','f1'))}</tr>" for k,w in W.items()); ill=P['TBX11K, other illness']
about=f'''
<p>ChestRead gives an adult chest X-ray, taken from the front, a TB score from 0 to 100. A second model finds the lungs and looks for 18 other findings. Both run on your device.</p>
<h3>The TB score</h3>
<p>The model is <a href="https://huggingface.co/microsoft/rad-dino">RAD-DINO</a>, a large chest X-ray model from Microsoft. It was tuned for this page on 3,600 X-rays from <a href="https://mmcheng.net/tb/">TBX11K</a>, where doctors drew boxes around TB. It is shown only the area around the lungs, gives each of 144 spots a score, and the most suspicious spots set the total.</p>
<h3>Tested where it never trained</h3>
<table class="scores"><thead><tr><th>Place</th><th>AUC</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>{rows}</tbody></table>
<p>AUC is 1 when perfect and 0.5 when guessing. The other four use the cut-off of {START}, which was set on other X-rays. Accuracy is the share it gets right. Precision is the share of its alarms that are TB. Recall is the share of TB it finds. F1 combines those two. Precision is higher where more of the X-rays have TB.</p>
<h3>Expect worse in a real clinic</h3>
<ul style="padding-left:1.1rem;list-style:disc"><li>* Pakistan and Brazil are weaker evidence. Their sick and healthy X-rays were made in different ways, which can help a model guess.</li>
<li>In India’s national TB survey the X-rays are marked only normal or abnormal. Of {I['n']:,}, it flagged {pc(I['sens'])} of 100 abnormal ones and {pc(1-I['spec'])} of 100 normal ones. The marks do not say which had TB, so this cannot show how much TB it missed.</li>
<li>TB against other lung illness was tested on one source only, the one it trained on. The AUC was {ill['auc']:.2f} in {ill['n']:,} X-rays it had not seen. Expect less elsewhere.</li>
<li>Blur and noise hurt most. Shrunk to 112 pixels, the same X-rays from Shenzhen, Montgomery and Delhi gave {mean('blurred to 112 pixels'):.2f} instead of {mean('as it is'):.2f}, and accuracy fell from {acc('as it is')}% to {acc('blurred to 112 pixels')}%. Darker, brighter and low-contrast copies changed little.</li>
<li>With the lungs hidden the AUC drops to {mean('lungs hidden'):.2f}, which is guessing. So most of the score comes from the lungs, not from labels or film edges.</li>
<li>It is for people 15 and older. Results for children were not measured separately.</li></ul>
<h3>The marks, and how to check them</h3>
<p>Doctors had marked TB in 200 X-rays that the model never trained on. This is how often the strongest point fell inside a doctor’s box.</p>
<table><thead><tr><th>Map</th><th>Inside a box</th></tr></thead><tbody>
<tr><td><b>Evidence</b>, on this page. How suspicious each spot looks</td><td>{pc(K['evidence']['hit'])} of 100</td></tr>
<tr><td><b>Cover test</b>, on this page. Hides 25 spots in turn and scores again. Tried on 60 of the 200, where Evidence got {pc(K['evidence60']['hit'])} of 100</td><td>{pc(K['cover60']['hit'])} of 100</td></tr>
<tr><td>Always pointing at the most usual place for TB</td><td>{pc(M['usual place']['hit'])} of 100</td></tr>
<tr><td>A random point in the lungs</td><td>21 of 100</td></tr></tbody></table>
<ul style="padding-left:1.1rem;list-style:disc"><li>“Cover the marked area” hides the outline and scores again. In {h['far']} TB X-rays from Shenzhen the score fell by {round(h['marked'])} on average, and by {round(h['other'])} when the same shape hid the other side.</li>
<li>The outlines cover {pc(K['boxes_covered'])}% of the area doctors marked, so they can miss part of it.</li>
<li>Trust Evidence for where the TB is. The cover test shows what moves the score, and when TB is in two places, hiding one leaves the other.</li>
<li>A mark shows what the model reacted to. It is not proof of disease.</li></ul>
<h3>The other findings</h3>
<p>These come from <a href="https://github.com/mlmed/torchxrayvision">TorchXRayVision</a>. A finding stands out when it scores higher than 99% of {N['n']} healthy X-rays that model never saw. In those X-rays, 88% had nothing stand out. How often the findings are right has not been measured here.</p>
<h3>Sources</h3><p>Sample cases come from the <a href="https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset">TB Chest X-ray Database</a> (Rahman et al., 2020) and were kept out of training. The outside tests use the full <a href="https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayImageDataSets.html">Shenzhen and Montgomery sets</a> from the US National Library of Medicine, <a href="https://www.kaggle.com/datasets/vbookshelf/da-and-db-tb-chest-x-ray-datasets">two sets from Delhi</a>, <a href="https://www.kaggle.com/datasets/mohdabdulrahman1/indian-tb-and-normal-x-rays">X-rays from India’s survey</a>, <a href="https://data.mendeley.com/datasets/8j2g3csprk/2">a set from Pakistan</a> and <a href="https://www2.fc.unesp.br/~clayton.pereira/datasets/TICR/">TICR from Brazil</a>. WHO supports software like this for TB screening <a href="https://tbksp.who.int/en/node/1408">in people 15 and older</a>, but only for products it has reviewed. This is not one of them.</p>
<p>Made by <a href="https://eunchan.dev">Eunchan Hwang</a>. <a href="https://github.com/danielh325/TB-CNN-model">Code and full results on GitHub</a></p>'''
def answer(tb,score):
    high=round(100/(1+math.exp(-(score-G['mid'])/G['spread'])))>=START
    return ('Tuberculosis.' if high else 'Tuberculosis. The model misses this one, which is why a low score never rules out TB.') if tb else ('No TB. The model is wrong here: this is a false alarm.' if high else 'No TB.')
samples=[{'file':f'samples/case-{i}.jpg','name':f'Case {i}','answer':answer(i in(1,3,5),s['score'][0]),**s} for i,s in enumerate(J('samples.json'),1)]
j=lambda v:json.dumps(v,separators=(',',':'),ensure_ascii=False)
open(os.environ.get('OUT','../docs/data.js'),'w').write(f'''// Made by tools/make_page_data.py from the measured results. Do not edit by hand.
export const scale = {j({'mid':round(G['mid'],4),'spread':round(G['spread'],4)})};
export const start = {START};
export const test = {j({'n':G['n'],'place':'Shenzhen, Montgomery and Delhi','found':G['found'],'flagged':G['flagged']})};
export const samples = {j(samples)};
export const normal = {j({'n':N['n'],'at':N['at'],'names':names,'scores':[N['scores'][k] for k in names]})};
export const typical = {j(T)};
export const about = `{about}`;
''')
