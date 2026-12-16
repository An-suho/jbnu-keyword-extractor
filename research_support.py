"""Conservative, local research-term and evidence utilities; no network calls."""
import re
import unicodedata
from collections import Counter


def norm(word):
    return ' '.join(unicodedata.normalize('NFKC', str(word)).casefold().split())

# Only map known inflections, not arbitrary final s (e.g. analysis, species, diabetes).
FORMS = dict(pair.split(':') for pair in '''cells:cell markers:marker pressures:pressure diseases:disease patients:patient participants:participant groups:group samples:sample methods:method models:model systems:system materials:material technologies:technology communities:community ecosystems:ecosystem fertilizers:fertilizer crops:crop plants:plant pollutants:pollutant emissions:emission resources:resource habitats:habitat forests:forest wetlands:wetland photocatalysts:photocatalyst efficiencies:efficiency batteries:battery electrodes:electrode membranes:membrane proteins:protein genes:gene students:student teachers:teacher schools:school outcomes:outcome policies:policy strategies:strategy interventions:intervention trials:trial treatments:treatment particles:particle nanoparticles:nanoparticle contaminants:contaminant concentrations:concentration adsorbents:adsorbent composites:composite alloys:alloy grains:grain defects:defect reactions:reaction catalysts:catalyst fruits:fruit vegetables:vegetable exercises:exercise strokes:stroke dropouts:dropout'''.split())

def canonical(word):
    tokens=norm(word).split()
    if tokens: tokens[-1]=FORMS.get(tokens[-1],tokens[-1])
    return ' '.join(tokens)

def sentence_ids(value):
    if isinstance(value,(list,tuple,set)): return {int(x) for x in value}
    return {int(n) for n in re.findall(r'\d+',str(value))}

# Context-sensitive terms: when context is weak, explicitly show alternatives.
CONTEXT_RULES = {
    'stroke': [(r'\b(?:patient|patients|ischemic|haemorrhagic|hemorrhagic|cerebral|hypertension|cardiovascular|neurological|brain)\b','뇌졸중'),(r'\b(?:piston|cylinder|crankshaft|actuator|engine|displacement)\b','행정(이동 거리)'),(r'\b(?:swimming|swimmer|freestyle|breaststroke)\b','영법')],
    'dropout': [(r'\b(?:trial|participants|patients|follow-up|randomized|clinical|withdrawal)\b','중도 탈락'),(r'\b(?:school|students|education|enrollment)\b','학업 중단·중퇴'),(r'\b(?:neural|network|regularization|layers|training)\b','드롭아웃(정규화 기법)')],
    'control': [(r'\b(?:patients|trial|placebo|participants|randomized)\b','대조·통제'),(r'\b(?:controller|feedback|actuator|automation)\b','제어')],
    'office': [(r'\b(?:blood pressure|hypertension|clinic|patients)\b','진료실'),(r'\b(?:employee|workplace|building|administration)\b','사무실')],
    'stress': [(r'\b(?:strain|tensile|compressive|yield strength|mechanical)\b','응력'),(r'\b(?:mental|psychological|anxiety|cortisol)\b','스트레스'),(r'\b(?:oxidative|reactive oxygen)\b','스트레스(생리적)')],
    'strain': [(r'\b(?:stress|tensile|deformation|elastic|mechanical)\b','변형률'),(r'\b(?:bacterial|virus|microbial|isolate|culture)\b','균주·계통')],
    'culture': [(r'\b(?:cells|cell|bacteria|medium|microbial)\b','배양'),(r'\b(?:society|social|heritage|organizational)\b','문화')],
    'cell': [(r'\b(?:solar|photovoltaic|battery|electrode|electrochemical)\b','전지·셀'),(r'\b(?:tissue|protein|gene|biological|cellular)\b','세포')],
    'yield': [(r'\b(?:crop|grain|rice|wheat|agriculture)\b','수확량'),(r'\b(?:reaction|synthesis|product|chemical)\b','수율'),(r'\b(?:bond|investment|financial)\b','수익률'),(r'\b(?:stress|strain|tensile|plastic)\b','항복')],
    'depression': [(r'\b(?:mental|patient|psychiatric|anxiety|symptoms)\b','우울증'),(r'\b(?:economic|economy|recession)\b','불황')],
}
CONTEXT_DEFAULT={'stroke':'뇌졸중·행정·영법 (문맥 확인)','dropout':'중도 탈락·학업 중단·드롭아웃 (문맥 확인)','control':'제어·통제·대조 (문맥 확인)','office':'사무실·진료실 (문맥 확인)','stress':'응력·스트레스 (문맥 확인)','strain':'변형률·균주·계통 (문맥 확인)','culture':'문화·배양 (문맥 확인)','cell':'세포·전지·셀 (문맥 확인)','yield':'수율·수확량·수익률·항복 (문맥 확인)','depression':'우울증·불황·함몰 (문맥 확인)'}

def contextual_meaning(word, contexts):
    key=canonical(word)
    if key not in CONTEXT_RULES: return None
    texts=[str(x) for x in contexts if x]
    scores=[sum(bool(re.search(p,t,re.I)) for t in texts) for p,_ in CONTEXT_RULES[key]]
    # Never guess when competing senses have evidence.
    winners=[i for i,v in enumerate(scores) if v]
    return CONTEXT_RULES[key][winners[0]][1] if len(winners)==1 else CONTEXT_DEFAULT[key]


def repeated_edge_lines(pages):
    """Find repeated short edge strings on multiple PDF pages, not body prose."""
    def edgekey(line):
        return re.sub(r'\b\d+\b','#',norm(line))
    edges=Counter(); interiors=Counter()
    for _, lines in pages:
        if len(lines)<9: continue
        edges.update({edgekey(x) for x in lines[:4]+lines[-4:] if len(x)<=160 and len(x.split())<=18})
        interiors.update({edgekey(x) for x in lines[4:-4]})
    return {k for k,n in edges.items() if n>=2 and n>=len(pages)*0.35 and not interiors[k]},edgekey


def filter_pdf_edges(pages, heading):
    if len(pages)<2: return pages
    repeated,key=repeated_edge_lines(pages)
    return [(p,[line for i,line in enumerate(lines) if not ((i<4 or i>=len(lines)-4) and not heading(line) and key(line) in repeated)]) for p,lines in pages]


def redundant_short(short,long):
    a,b=canonical(short).split(),canonical(long).split()
    return len(a)<len(b) and any(a==b[i:i+len(a)] for i in range(len(b)-len(a)+1))


def linked_goals(word, ids, evidence, context):
    """Require equivalent expression AND shared sentence IDs. Separate rule sources."""
    k=canonical(word); ids=sentence_ids(ids)
    official=set(); supplemental=set()
    for r in evidence:
        if canonical(r['본문 표현'])==k and ids & sentence_ids(r['문장 번호']):
            official.add(r['SDG'])
    for r in context:
        if canonical(r['본문 표현'])==k and ids & sentence_ids(r['문장 번호']):
            supplemental.add(r['SDG'])
    return official,supplemental
