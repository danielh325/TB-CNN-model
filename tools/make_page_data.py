"""Write the sample pictures and docs/data.js."""
import json
from PIL import Image
D='../docs/'; r='kaggle_tb/TB_Chest_Radiography_Database/'
S=[('Tuberculosis-450','Case 1','Tuberculosis.'),('Normal-357','Case 2','No TB.'),('Tuberculosis-671','Case 3','Tuberculosis.'),('Normal-78','Case 4','No TB.'),('Tuberculosis-528','Case 5','Tuberculosis. The model misses this one, which is why a low score never rules TB out.')]
for i,(f,_,_) in enumerate(S,1): Image.open(f"{r}{f.split('-')[0]}/{f}.png").convert('L').save(f'{D}samples/case-{i}.jpg',quality=92)
R=json.load(open('result-chest.json')); N=json.load(open('normal.json')); T=json.load(open('typical.json')); names=list(N['scores'])
about=f'''
<p>ChestRead gives an adult chest X-ray, taken from the front, a TB score from 0 to 100. A second model looks for 18 other findings. Both run on your device.</p>
<h3>The TB score</h3>
<p>The model is a DenseNet-121 with MixStyle, the design from <a href="https://sciforum.net/paper/33925">this paper</a>. It was retrained for this page, starting from weights that already know chest X-rays. During training, lungs were pasted onto other people’s backgrounds, so that labels and film edges give nothing away, and the model was marked down whenever its evidence fell outside the lungs. It never saw the X-rays from Pakistan it is tested on.</p>
<table><thead><tr><th>Test on {2494+514:,} X-rays from Pakistan</th><th>Result</th></tr></thead><tbody>
<tr><td>TB found, at a cut-off of 50</td><td>{R['found'][50]} of 100</td></tr><tr><td>Healthy people wrongly flagged</td><td>{R['flagged'][50]} of 100</td></tr>
<tr><td>AUC, where 1 is perfect and 0.5 is guessing</td><td>{R['pk_auc']:.3f} (95% range {R['ci'][0]:.3f} to {R['ci'][1]:.3f})</td></tr>
<tr><td>AUC when it sees only the lungs</td><td>0.93</td></tr><tr><td>AUC with the lungs hidden</td><td>0.78. Reading only lungs would give 0.5</td></tr></tbody></table>
<h3>Expect worse in a real clinic</h3>
<ul style="padding-left:1.1rem;list-style:disc"><li>The test compares TB with healthy lungs. Other lung diseases can also raise the score, and this has not been measured.</li>
<li>The sick and healthy X-rays were not taken the same way, and the model still picks up on some of that. This is why it scores 0.78 with the lungs hidden.</li>
<li>The cut-off of 50 was chosen on the same Pakistan X-rays, to find 90 of 100.</li>
<li>It is for people 15 and older. It has not been tested on children.</li></ul>
<h3>The other findings</h3>
<p>These come from <a href="https://github.com/mlmed/torchxrayvision">TorchXRayVision</a>. A finding stands out when it scores higher than 99% of {N['n']} healthy X-rays that model never saw. In those X-rays, 88% had nothing stand out. How often the findings are right has not been measured here.</p>
<h3>The outlines, and how to check them</h3>
<p>Grad-CAM is the usual way to show where a model looked. It <a href="https://www.medrxiv.org/content/10.1101/2021.02.28.21252634v4.full.pdf+html">placed findings best of seven methods on chest X-rays</a>, yet well below radiologists. It <a href="https://arxiv.org/abs/2011.08891">can also mark places the model did not use</a>. So seven methods were tried on this model. Each picked a tenth of the picture, that part was painted grey, and the X-ray was scored again. The further the score falls, the better the map found what mattered.</p>
<table><thead><tr><th>32 TB X-rays from Pakistan, average score 90</th><th>Score falls by</th></tr></thead><tbody>
<tr><td><b>Cover test</b>, on this page. Hides 49 spots in turn and scores each time. This table favours it, since both paint grey</td><td>38</td></tr>
<tr><td><b>Evidence</b>, on this page. Splits the score exactly over a 7 × 7 grid, as <a href="https://arxiv.org/abs/2011.08891">HiResCAM</a> does</td><td>31</td></tr>
<tr><td>LayerCAM</td><td>26</td></tr><tr><td>Integrated gradients</td><td>25</td></tr><tr><td>Grad-CAM++</td><td>24</td></tr><tr><td>RISE</td><td>19</td></tr><tr><td>Any part of the lungs, picked at random</td><td>14</td></tr><tr><td>Grad-CAM</td><td>13</td></tr></tbody></table>
<ul style="padding-left:1.1rem;list-style:disc"><li>“Cover the marked area” does the same check on the X-ray you are looking at. In 100 TB X-rays it lowered the score by 20 on average, and the same patch on the other side by 11. In 100 healthy X-rays the patch moved the score by about 9, up or down.</li>
<li>A mark is never the whole reason. With healthy lung pasted over it instead of grey, the score fell by only 3 to 9, because signs of TB outside the mark count too.</li>
<li>The strongest point fell on the lungs in more than 99 of 100 TB X-rays from Pakistan.</li>
<li>No map here has been compared with a radiologist’s marks. In <a href="https://pubs.rsna.org/doi/full/10.1148/ryai.2021200267">one study of eight methods</a>, every one failed at least one test of trust.</li></ul>
<h3>Sources</h3><p>Sample cases come from the test part of the <a href="https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset">TB Chest X-ray Database</a> (Rahman et al., 2020), and the outside test is the <a href="https://www.kaggle.com/datasets/yasserhessein/tuberculosis-chest-x-rays-images">Pakistan dataset</a>. WHO supports software like this for TB screening <a href="https://tbksp.who.int/en/node/1408">in people 15 and older</a>, but only for products it has reviewed. This is not one of them.</p>
<p>Made by <a href="https://eunchan.dev">Eunchan Hwang</a>. <a href="https://github.com/danielh325/TB-CNN-model">Code on GitHub</a></p>'''
j=lambda v:json.dumps(v,separators=(',',':'),ensure_ascii=False)
open(D+'data.js','w').write(f'''// Made by tools/make_page_data.py from the measured results. Do not edit by hand.
export const scale = {j({'mid':round(R['mid'],4),'spread':round(R['spread'],4)})};
export const start = 50;
export const test = {j({'n':3008,'place':'Pakistan','found':R['found'],'flagged':R['flagged']})};
export const samples = {j([{'file':f'samples/case-{i}.jpg','name':n,'answer':a} for i,(_,n,a) in enumerate(S,1)])};
export const normal = {j({'n':N['n'],'at':N['at'],'names':names,'scores':[N['scores'][k] for k in names]})};
export const typical = {j(T)};
export const about = `{about}`;
''')
