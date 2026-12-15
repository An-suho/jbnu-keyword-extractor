import re
import hashlib
import base64
import io
from html import escape
from pathlib import Path
from sdg_context import context_candidates
from sdg_body import analyze as analyze_sdgs, NAMES, recommend, evidence_order
from collections import Counter, defaultdict
import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

HEADINGS = {
    'abstract': '초록', 'summary': '초록', '초록': '초록', '요약': '초록',
    'introduction': '서론', 'background': '서론', '서론': '서론',
    'materials and methods': '연구 방법', 'methods and materials': '연구 방법',
    'methods': '연구 방법', 'methodology': '연구 방법', 'experimental': '연구 방법', '연구 방법': '연구 방법', '재료 및 방법': '연구 방법',
    'results': '연구 결과', '연구 결과': '연구 결과', '결과': '연구 결과',
    'discussion': '고찰', '고찰': '고찰', 'results and discussion': '결과 및 고찰', '결과 및 고찰': '결과 및 고찰',
    'conclusion': '결론', 'conclusions': '결론', '결론': '결론',
    'references': '제외', 'bibliography': '제외', '참고문헌': '제외', 'acknowledgements': '제외', 'acknowledgments': '제외', 'author contributions': '제외', 'funding': '제외', 'declarations': '제외', 'supplementary information': '제외'
}
STOP = set(ENGLISH_STOP_WORDS) | set('study studies research paper article figure figures fig table tables et al result results findings shown using used investigated investigate hypothesized observed demonstrated revealed significantly significant respectively compared treatment treatments showed found increased decreased improved enhanced effect effects level levels different individual current previous present also analysis data values copyright author authors page pages open access 연구 논문 결과 분석 사용 이용 대한 위한 통해 따른 또한 경우 있다 있으며 하였다 한다 이러한 것으로 것이다 나타났다 관련 수행 확인 각각 그리고'.split())
TOKEN = re.compile(r'[A-Za-z][A-Za-z0-9]*(?:[-–][A-Za-z0-9]+)*|[가-힣]{2,}')
PURPOSE = re.compile(r'\b(?:aim(?:s|ed)?|objective|purpose|hypothesiz\w*|hypothesis|we expected|we sought|this study (?:investigat\w*|examin\w*|evaluat\w*)|to evaluate|to investigate)\b|연구\s*(?:목적|목표|가설)|알아보고자|규명하고자', re.I)
METHOD = re.compile(r'\b(?:method|microscopy|diffraction|chromatography|spectroscopy|sequencing|regression|survey|questionnaire|interview|ANOVA|PERMANOVA|assay|simulation|t-test|photometry|randomized complete block)\b|분석법|측정법|합성법|현미경|설문|회절', re.I)
CHANGE = re.compile(r'\b(?:increas\w*|decreas\w*|enhanc\w*|improv\w*|reduc\w*|higher|lower|boost\w*|elevat\w*|declin\w*|rose|fell)\b|증가|감소|향상|개선', re.I)
CITE = re.compile(r'\[\s*\d[^\]]*\]|\bet al\.', re.I)
NUM = r'[+\-−–]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
UNIT = r'(?:%|℃|°\s*[CF]|K\b|(?:nm|[μµ]m|mm|cm|km|m|kg|mg|g|[μµ]g|mL|L|MPa|GPa|kPa|Pa|mV|V|mA|A|eV|Hz|kHz|MHz|rpm|ppm|ppb|bp|h|min|s|t|M|N|days?|years?|hours?|minutes?|seconds?|fold)(?:\s*(?:[·/]\s*)?(?:kg|g|ha|cm|m|L)(?:\s*[−–-]?\s*[123]|[⁻¹²³]+))?(?![\w])|명|건|개|시간|일|년|배)'
NUMBER = re.compile(r'(?<![\w.])(?:[pP]\s*(?:<=|>=|[<≤=>≥])\s*'+NUM+r'|[nN]\s*=\s*\d+|(?:R²|R2|[Rr])\s*=\s*'+NUM+r'|'+NUM+r'(?:\s*(?:±|[–—−-]|\bto\b|~)\s*'+NUM+r')?\s*'+UNIT+r')')

def heading(line):
    key = re.sub(r'^\s*\d+(?:\.\d+)*[.)]?\s+', '', line.strip()).strip(': .').casefold()
    return HEADINGS.get(key)

def prepare(pages, exclude=True):
    # Exact repeated edge lines only, not arbitrary repeated body text.
    page_lines = [(p, [x.strip() for x in t.splitlines() if x.strip()]) for p,t in pages]
    edges = Counter(x for _, ls in page_lines for x in set(ls[:2]+ls[-2:]))
    has_intro = any(heading(l)=='서론' for _,ls in page_lines for l in ls)
    active = not (exclude and has_intro)
    section = '구역 미확인'; records=[]; buf=[]; start=None; end=None
    def flush():
        nonlocal buf,start,end
        if not buf: return
        raw='\n'.join(buf)
        # Join PDF line-break hyphenation for analysis, keep original extracted text separately.
        # Preserve possible genuine hyphens in the evidence.
        chunks=re.split(r'(?<=[!?。])\s+|(?<=\.)\s+(?=[A-Z가-힣])',raw)
        for chunk in chunks:
            chunk=chunk.strip()
            if not chunk: continue
            # Remove common abbreviation split by joining back below in future revisions.
            text=re.sub(r'(?<=[A-Za-z])\s*-\s*\n\s*(?=[a-z])','',chunk)
            text=re.sub(r'\s+',' ',text).strip()
            records.append({'id':len(records)+1,'section':section,'page':str(start) if start==end else f'{start}–{end}','text':text,'raw':chunk})
        buf=[]; start=end=None
    for page, lines in page_lines:
        for i,line in enumerate(lines):
            if (i<2 or i>=len(lines)-2) and (edges[line]>=2 or re.match(r'^Page\s+\d+\s+of\s+\d+$',line,re.I) or re.match(r'^.*\bet al\.\s+.*\(\d{4}\)\s*\d+:\d+\s*$',line,re.I) or re.fullmatch(r'\d+',line)):
                continue
            h=heading(line)
            if h:
                flush()
                if h=='제외': return records,has_intro
                section=h; active=not(exclude and h=='초록')
                continue
            if re.match(r'^(?:keywords?|주제어|핵심어|키워드)\s*[:：\s]',line,re.I):
                flush()
                if exclude: continue
            if not active: continue
            if not buf: start=page
            end=page; buf.append(line)
            # Keep a sentence crossing a page boundary together where possible.
            if re.search(r'[.!?。]\s*$',line) and not re.search(r'\b(?:Fig|et al|Dr|e\.g|i\.e)\.$',line,re.I): flush()
    flush()
    return records,has_intro

def keywords(records, limit, auto):
    counts=Counter(); evidence=defaultdict(set); display={}; weight=defaultdict(float)
    for r in records:
        text=CITE.sub(' ',r['text']); w={'연구 결과':2.0,'결론':2.3,'결과 및 고찰':1.5,'연구 방법':0.65,'고찰':0.8}.get(r['section'],1.0)
        if PURPOSE.search(text): w+=0.8
        for part in re.split(r'[,;:!?()./\[\]]',text):
            run=[]
            def add(run):
                for n in range(1,min(4,len(run))+1):
                    for i in range(len(run)-n+1):
                        phrase=' '.join(run[i:i+n]); k=phrase.casefold()
                        if not re.search(r'(?<!\w)'+re.escape(phrase)+r'(?!\w)',text,re.I): continue
                        if n==1 and (len(k)<3 or k.isupper()): continue
                        counts[k]+=1; evidence[k].add(r['id']); display.setdefault(k,phrase); weight[k]+=w
            for token in TOKEN.findall(part):
                if token.casefold() in STOP or len(token)<2 or re.fullmatch(r'[A-Z]{2,5}',token): add(run); run=[]
                else: run.append(token)
            add(run)
    scored=[]
    for k,c in counts.items():
        n=len(k.split()); method=bool(METHOD.search(k))
        if c<2 and not (method and n>1): continue
        score=(weight[k]**0.75)*(1+0.50*(n-1))
        if n==1: score*=0.75
        scored.append((score,k,method))
    scored.sort(reverse=True); selected=[]
    for score,k,method in scored:
        if auto and selected and score<scored[0][0]*0.17 and len(selected)>=8: break
        if any((' '+k+' ' in ' '+old+' ' or ' '+old+' ' in ' '+k+' ') and len(evidence[k]&evidence[old])/min(len(evidence[k]),len(evidence[old]))>=0.85 for _,old,_ in selected): continue
        selected.append((score,k,method))
        if len(selected)>=limit: break
    rows=[]; groups={}
    for score,k,m in selected: groups[m]=max(groups.get(m,0),score)
    for score,k,m in selected:
        rows.append({'키워드':display[k],'분류':'방법·분석기법 후보' if m else '연구 핵심용어 후보','출현 횟수':counts[k],'분류 내 상대점수':round(score/groups[m]*100,1),'근거 문장 수':len(evidence[k]),'ids':sorted(evidence[k])})
    return rows

def numbers(records):
    rows=[]
    for r in records:
        # Match against raw evidence with whitespace normalized only. Do not alter signs or join hyphenated words.
        text=re.sub(r'\s+',' ',r['raw'])
        for m in NUMBER.finditer(text):
            value=m.group().strip()
            # A fragment after a numeric sign/range operator must not be presented independently.
            prefix=text[:m.start()]
            if re.search(r'\d\s*(?:±|[−–—-]|\bto\b)\s*$',prefix): continue
            section=r['section']; cited=bool(CITE.search(text))
            kind={'연구 방법':'실험 조건·방법','서론':'배경·선행연구 후보','고찰':'고찰·인용 확인','연구 결과':'본 연구 결과 후보','결론':'결론 수치 후보','결과 및 고찰':'결과·고찰 구분 필요','초록':'기존 초록 수치'}.get(section,'구역 확인 필요')
            if cited and section in ('연구 결과','결론','결과 및 고찰'): kind+=' / 인용 확인'
            rows.append({'수치 및 단위':value,'분류':kind,'구역':section,'PDF 페이지':r['page'],'문장 번호':r['id'],'변화 표현 포함':'있음 — 대상 확인 필요' if CHANGE.search(text) else '미검출','원문 근거':text})
    return rows

def sections(records):
    return {'연구 목적·가설':[r for r in records if r['section'] in ('서론','구역 미확인') and PURPOSE.search(r['text'])], '연구 방법':[r for r in records if r['section']=='연구 방법' and (METHOD.search(r['text']) or re.search(r'\b(?:collected|measured|prepared|conducted|determined|extracted)\b|측정|실험|조사',r['text'],re.I))], '본 연구 결과 후보':[r for r in records if r['section']=='연구 결과' and (CHANGE.search(r['text']) or NUMBER.search(r['text']))], '결과·고찰 혼합 후보':[r for r in records if r['section']=='결과 및 고찰' and (CHANGE.search(r['text']) or NUMBER.search(r['text']))], '연구 결론':[r for r in records if r['section']=='결론']}

def main():
    import streamlit as st
    st.set_page_config(page_title='JBNU Research Keyword Explorer 5.6',page_icon='🔍',layout='wide')
    st.markdown("""
    <style>
    .block-container {max-width:1584px;padding-left:clamp(1rem,3vw,3rem);padding-right:clamp(1rem,3vw,3rem);padding-top:2.6rem;padding-bottom:3rem;}
    .jb-hero {background:linear-gradient(115deg,#004386,#163a68 68%,#742451);color:#fff;border-radius:18px;padding:32px 36px;display:flex;gap:24px;align-items:center;margin-bottom:20px;box-shadow:0 6px 20px #173b6015;}
    .jb-hero img {width:84px;height:84px;object-fit:contain;background:white;border-radius:50%;padding:4px;flex-shrink:0;}
    .jb-kicker {font-size:12px;letter-spacing:.14em;color:#c8dff6;font-weight:700;}
    .jb-title {font-size:clamp(23px,3vw,35px);font-weight:800;line-height:1.25;margin:8px 0;letter-spacing:-.035em;}
    .jb-sub {font-size:16px;color:#edf4ff;margin-top:6px;line-height:1.6;}
    .jb-version {display:inline-block;background:#ffffff19;color:#fff;font-size:12px;border:1px solid #ffffff50;padding:4px 11px;border-radius:20px;margin-top:12px;}
    .jb-features {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:0 0 24px;}
    .jb-feature {background:var(--background-color,#fff);color:var(--text-color,#172b45);border:1px solid #8294aa55;border-radius:12px;padding:19px;min-height:112px;box-shadow:0 3px 10px #173b6008;}
    .jb-feature b {display:block;font-size:17px;margin:8px 0 5px;}.jb-feature small {display:block;opacity:.84;font-size:14px;line-height:1.6;}.jb-index {color:#6487b1;font-size:12px;font-weight:800;letter-spacing:.1em;}
    .jb-guide {background:var(--background-color,#fff);border:1px solid #8294aa55;border-radius:14px;padding:19px 22px;margin:0 0 25px;}
    .jb-guide-title {font-size:16px;font-weight:750;margin-bottom:14px;}
    .jb-steps {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;}
    .jb-step {display:flex;align-items:flex-start;gap:10px;font-size:14px;line-height:1.5;}
    .jb-step span {background:#e6eff9;color:#004386;border-radius:50%;width:29px;height:29px;display:grid;place-items:center;font-weight:800;flex-shrink:0;}
    .jb-step b {display:block;font-size:15px;margin-bottom:4px;}.jb-step small {font-size:13px;opacity:.85;}
    [data-testid="stMetric"] {background:var(--background-color,#fff);border:1px solid #8294aa55;border-radius:12px;padding:16px;border-top:3px solid #004386;box-shadow:0 3px 10px #173b6008;}
    [data-testid="stMetricValue"] {font-weight:750;letter-spacing:-.04em;}
    [data-testid="stSidebar"] {border-right:1px solid #8294aa38;}
    .stButton button[kind="primary"] {background:#a6165f;border-color:#a6165f;color:white;font-weight:700;border-radius:9px;min-height:48px;}
    .stButton button[kind="primary"]:hover {background:#86124d;border-color:#86124d;}
    .stButton button,.stDownloadButton button {border-radius:9px;}
    [data-testid="stDataFrame"] {border-radius:10px;overflow:hidden;}
    [data-baseweb="tab-list"] {gap:6px;flex-wrap:wrap;}
    [data-baseweb="tab"] {padding:10px 12px;border-radius:8px 8px 0 0;}
    .jb-evidence {border:1px solid #8294aa55;border-left:4px solid #004386;border-radius:10px;background:var(--background-color,#fff);padding:17px 20px;margin:9px 0 14px;}
    .jb-meta {font-size:13px;opacity:.8;margin-bottom:8px;font-weight:650;}
    .jb-quote {font-size:15px;line-height:1.85;white-space:pre-wrap;overflow-wrap:anywhere;}
    .jb-sdgs {display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:10px;margin:14px 0 22px;}
    .jb-goal {border:1px solid #8294aa55;background:var(--background-color,#fff);border-radius:10px;padding:10px;text-align:center;min-width:0;}
    .jb-goal img {width:92px;max-width:100%;border-radius:6px;}.jb-goal small {display:block;font-size:12px;margin-top:5px;overflow-wrap:anywhere;}.jb-goal strong {display:block;font-size:13px;}
    .jb-scope {margin-top:28px;padding:22px;border:1px solid #8294aa55;border-radius:14px;background:var(--background-color,#fff);}
    .jb-scope-title {font-size:18px;font-weight:750;margin-bottom:4px;}.jb-scope-desc {font-size:13px;opacity:.84;}
    .jb-scope .jb-sdgs {margin-bottom:0;}
    .jb-footer {border-top:1px solid #8294aa55;margin-top:32px;padding-top:20px;font-size:13px;line-height:1.7;opacity:.85;}
    @media(max-width:800px){.jb-features{grid-template-columns:repeat(2,minmax(0,1fr));}.jb-sdgs{grid-template-columns:repeat(4,minmax(0,1fr));}.jb-hero{padding:20px;gap:12px;}.jb-hero img{width:56px;height:56px;}.jb-steps{grid-template-columns:1fr;}.jb-feature{min-height:0;}}
    @media(max-width:420px){.jb-features{grid-template-columns:1fr;}.jb-scope{padding:14px;}.jb-hero{align-items:flex-start;}.jb-hero img{width:45px;height:45px;}}
    /* Accessible custom cards independent of the native Streamlit theme. */
    .jb-feature,.jb-guide,.jb-scope,.jb-goal,.jb-evidence {background:#fff;color:#172b45;}
    .jb-feature b,.jb-guide-title,.jb-step b,.jb-scope-title,.jb-goal strong,.jb-quote {color:#172b45;}
    .jb-feature small,.jb-step small,.jb-scope-desc,.jb-goal small,.jb-meta {color:#465a73;opacity:1;}
    .jb-feature b {font-size:19px;}.jb-feature small {font-size:16px;}
    .jb-guide-title {font-size:19px;}.jb-step b {font-size:17px;}.jb-step small {font-size:15px;}
    .jb-scope-title {font-size:21px;}.jb-scope-desc {font-size:15px;}
    .jb-goal strong {font-size:15px;}.jb-goal small {font-size:14px;}
    .jb-meta {font-size:15px;}.jb-quote {font-size:17px;}
    .jb-index {color:#476b98;font-size:13px;}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    [data-testid="stSidebar"] label p {font-size:1rem;line-height:1.65;}
    [data-baseweb="tab"] p {font-size:1rem;font-weight:600;}
    .jb-footer {font-size:14px;}
    @media(max-width:1100px){.jb-sdgs{grid-template-columns:repeat(4,minmax(0,1fr));}}
    @media(max-width:800px){.jb-feature b{font-size:17px;}.jb-feature small{font-size:15px;}.jb-quote{font-size:16px;}.jb-goal img{width:76px;}}
    @media(max-width:420px){.jb-sdgs{grid-template-columns:repeat(2,minmax(0,1fr));}}
    </style>
    """,unsafe_allow_html=True)
    root=Path(__file__).resolve().parent
    def img_tag(path, alt):
        if not path.is_file(): return ''
        return '<img alt="'+escape(alt,quote=True)+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'
    def evidence_card(meta, raw):
        # Display-only whitespace normalization; the exported source remains unchanged.
        text=re.sub(r'\s+',' ',str(raw)).strip()
        st.markdown('<div class="jb-evidence"><div class="jb-meta">'+escape(str(meta))+'</div><div class="jb-quote">'+escape(text)+'</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="jb-hero">'+img_tag(root/'logo.png','전북대학교 로고')+'<div><div class="jb-kicker">JEONBUK NATIONAL UNIVERSITY · RESEARCH SUPPORT</div><div class="jb-title">JBNU Research Keyword Explorer</div><div class="jb-sub">논문 핵심 키워드 및 SDGs 관련 용어 자동 분석 시스템</div><span class="jb-version">RESEARCH SUPPORT · SDG 01–16</span></div></div>',unsafe_allow_html=True)
    features=[('01','SDGs 키워드 탐색','SDG 1~16 검색조건 분석'),('02','핵심 연구용어','논문 본문 기반 키워드 추출'),('03','원문 근거 추적','PDF 페이지 및 문장 확인'),('04','초록 작성 지원','연구 목적·결과·수치 검토')]
    st.markdown('<div class="jb-features">'+''.join('<div class="jb-feature"><span class="jb-index">'+n+'</span><b>'+title+'</b><small>'+desc+'</small></div>' for n,title,desc in features)+'</div>',unsafe_allow_html=True)
    st.markdown('<div class="jb-guide"><div class="jb-guide-title">이용 방법</div><div class="jb-steps">'+''.join(
        '<div class="jb-step"><span>'+str(i)+'</span><div><b>'+title+'</b><small>'+desc+'</small></div></div>'
        for i,(title,desc) in enumerate([('논문 입력','본문 붙여넣기 또는 PDF·TXT 업로드'),('자동 분석','핵심 연구용어 및 SDG 1~16 검색조건 분석'),('결과 검토','키워드와 원문 근거 확인 후 초록 작성')],1)
    )+'</div></div>',unsafe_allow_html=True)
    def footer():
        st.markdown('<div class="jb-footer"><b>JBNU Research Keyword Explorer · v5.6</b><br>전북대학교 연구지원용 검증 프로그램 · SDG 1~16 분석<br>공식 Scopus 분류 결과가 아니며, 추출된 내용은 원문 검증이 필요합니다.</div>',unsafe_allow_html=True)
    def scope_panel():
        cards=[]
        for n in range(1,17):
            cards.append('<div class="jb-goal">'+img_tag(root/f'logo-{n}_120x120_png.png',f'SDG {n}')+'<strong>SDG '+str(n)+'</strong><small>'+escape(NAMES[n-1])+'</small></div>')
        st.markdown('<div class="jb-scope"><div class="jb-scope-title">지속가능발전목표 분석 범위</div><div class="jb-scope-desc">SDG 1~16 관련 본문 표현을 탐색합니다. SDG 17은 이번 프로그램의 분석 범위에서 제외됩니다.</div><div class="jb-sdgs">'+''.join(cards)+'</div></div>',unsafe_allow_html=True)
    st.sidebar.header('분석 설정')
    st.sidebar.caption('JBNU RESEARCH SUPPORT · 5.6')
    auto=st.sidebar.radio('키워드 선정 방식',['자동 선별','개수 직접 설정'])=='자동 선별'
    limit=50 if auto else st.sidebar.slider('최대 키워드 개수',5,50,25)
    st.sidebar.caption('자동 선별: 상대점수 기준, 최대 50개 안전 제한. 정확도 보장 아님.')
    exclude=st.sidebar.checkbox('기존 초록·저자 키워드 제외',True)
    st.sidebar.divider()
    st.sidebar.markdown('**이용 안내**')
    st.sidebar.caption('공개 가능한 자료만 입력하세요. 자동 추출 후보는 반드시 원문과 대조하세요. SDG 17은 분석 범위에서 제외됩니다.')
    st.subheader('01  논문 입력')
    mode=st.radio('논문 입력 방식',['본문 직접 입력','PDF / TXT 업로드'],horizontal=True)
    pages=[]
    if mode=='본문 직접 입력':
        text=st.text_area('논문 본문',height=300); pages=[('-',text)] if text.strip() else []
    else:
        f=st.file_uploader('논문 파일',type=['pdf','txt'])
        if f:
            try:
                if f.name.lower().endswith('.pdf'):
                    file_bytes=f.getvalue()
                    file_key=hashlib.sha256(file_bytes).hexdigest()
                    cached=st.session_state.get('pdf55')
                    if cached and cached[0]==file_key:
                        pages=cached[1]
                    else:
                        with st.spinner('PDF 본문 읽는 중'):
                            reader=PdfReader(io.BytesIO(file_bytes)); pages=[(i+1,p.extract_text() or '') for i,p in enumerate(reader.pages)]
                        st.session_state['pdf55']=(file_key,pages)
                    missing=[str(p) for p,t in pages if not t.strip()]
                    if missing: st.warning('텍스트 미추출 페이지: '+', '.join(missing))
                else:
                    b=f.getvalue()
                    try: t=b.decode('utf-8-sig')
                    except UnicodeDecodeError: t=b.decode('cp949')
                    pages=[('-',t)]
            except Exception as e: st.error(f'파일 읽기 오류: {e}')
    st.caption('공개 가능한 자료만 입력하세요. 스캔 PDF, 표·그림, 복잡한 다단 편집은 누락 또는 순서 오류가 발생할 수 있습니다.')
    sig=hashlib.sha256(repr((pages,exclude,limit,auto)).encode()).hexdigest()
    a,b=st.columns(2)
    if b.button('분석 결과 초기화',use_container_width=True): st.session_state.pop('v56',None)
    if a.button('핵심 키워드 및 SDGs 분석',type='primary',use_container_width=True):
        st.session_state.pop('v56',None)
        if not any(t.strip() for _,t in pages): st.warning('본문을 입력하세요.')
        else:
            rec,intro=prepare(pages,exclude)
            if not rec: st.warning('분석 가능한 본문이 없습니다. 구역 및 파일을 확인하세요.')
            else:
                bar=st.progress(0,text='SDG 검색식 준비 중')
                def update(step,total,goal):
                    bar.progress(step/total,text=f'SDG {goal} 분석 완료 ({step}/{total})')
                with st.spinner('논문 및 SDGs 분석 중'):
                    sdg_result=analyze_sdgs(rec,progress=update)
                    st.session_state['v56']=(sig,rec,intro,keywords(rec,limit,auto),numbers(rec),sections(rec),sdg_result)
                bar.empty()
    result=st.session_state.get('v56')
    if not result:
        scope_panel(); footer(); return
    if result[0]!=sig:
        st.info('입력 또는 설정 변경: 다시 분석하세요.')
        scope_panel(); footer(); return
    _,rec,intro,keys,nums,sects,sdgs=result
    sdg_summary,sdg_evidence=sdgs
    suggestions=recommend(sdg_evidence,sdg_summary)
    context_rows=context_candidates(rec)
    if exclude and not intro: st.warning('서론 제목 미검출: 기존 초록 및 출판정보가 완전히 제외되었는지 확인하세요.')
    count=Counter(r['section'] for r in rec)
    if '연구 결과' not in count and '결과 및 고찰' not in count: st.warning('결과 구역 미검출: 연구성과 자동 분류에 제한이 있습니다.')
    st.divider()
    st.subheader('02  분석 결과 요약')
    cols=st.columns(5)
    hits=sum(r['상태']=='본문 검색조건 충족 후보' for r in sdg_summary)
    for col,label,val in zip(cols,['분석 단어','핵심 키워드','SDG 조건 충족 후보','분석 문장','수치 후보'],[sum(len(TOKEN.findall(r['text'])) for r in rec),len(keys),hits,len(rec),len(nums)]): col.metric(label,f'{val:,}')
    with st.expander('본문 구역 인식 현황'): st.dataframe(pd.DataFrame(list(count.items()),columns=['구역','문장 후보 수']),hide_index=True)
    ts,t1,t2,t3,t4,t5=st.tabs(['SDGs 키워드 분석','핵심 키워드','원문 추출 근거','초록 작성 지원','정량적 연구정보','통합 보고서'])
    lookup={r['id']:r for r in rec}
    def show(r):
        evidence_card(f"{r['section']} | PDF {r['page']} | 문장 {r['id']}",r['raw'])
    keydf=pd.DataFrame([{k:v for k,v in x.items() if k!='ids'} for x in keys]); numdf=pd.DataFrame(nums)
    with ts:
        st.subheader('SDG 1~16 본문 검색조건 분석')
        st.info('기존 검색식의 제목·초록·저자키워드 검색 범위를 본문으로 바꾼 후보 분석입니다. Scopus 공식 분류가 아니며, 연구분야 조건은 입력되지 않아 판정 보류될 수 있습니다.')
        goal_cards=[]
        for goal in sdg_summary:
            n=goal['SDG']; status=goal['상태']
            label='충족 후보' if status=='본문 검색조건 충족 후보' else ('미충족' if status=='본문 조건 미충족' else '확인 필요')
            goal_cards.append('<div class="jb-goal">'+img_tag(root/f'logo-{n}_120x120_png.png',f'SDG {n}')+'<strong>SDG '+str(n)+'</strong><small>'+label+' · '+str(goal['표현 종류 수'])+'개</small></div>')
        st.markdown('<div class="jb-sdgs">'+''.join(goal_cards)+'</div>',unsafe_allow_html=True)
        st.subheader('한·영 보완 검색 결과')
        st.info('자체 용어집 기반의 별도 후보입니다. Elsevier 검색식 충족 또는 실제 연구성과를 의미하지 않습니다. 영문 대응 표현은 번역 참고용이며 원문에 없는 표현일 수 있습니다.')
        if context_rows:
            counts_context=Counter(r['SDG'] for r in context_rows)
            st.write('보완 검색 후보: '+', '.join(f'SDG {g} ({n}건)' for g,n in sorted(counts_context.items())))
            cgoal=st.selectbox('보완 검색 상세 SDG',sorted(counts_context),format_func=lambda g:f'SDG {g}. {NAMES[g-1]}',key='context_goal')
            selected_context=[r for r in context_rows if r['SDG']==cgoal]
            st.dataframe(pd.DataFrame(selected_context).drop(columns='원문 근거'),hide_index=True,use_container_width=True)
            for row in selected_context:
                with st.expander(f"{row['본문 표현']} | {row['근거 구분']} | PDF {row['PDF 페이지']}"):
                    st.write(row['원문 근거'])
            st.download_button('한·영 보완 검색 CSV',pd.DataFrame(context_rows).to_csv(index=False).encode('utf-8-sig'),'JBNU_SDG_Context.csv','text/csv')
        else: st.caption('등록된 보완 용어가 발견되지 않았습니다. SDG 관련성 부재를 의미하지 않습니다.')
        with st.expander('SDG 1~16 전체 검색조건 상세표',expanded=True):
            st.dataframe(pd.DataFrame(sdg_summary),hide_index=True,use_container_width=True)
        choice=st.selectbox('상세 확인할 SDG',range(1,17),format_func=lambda i:f'SDG {i}. {NAMES[i-1]}')
        icon=Path(__file__).resolve().parent/f'logo-{choice}_120x120_png.png'
        cicon,ctitle=st.columns([1,9])
        if icon.exists(): cicon.image(str(icon),width=110)
        ctitle.subheader(f'SDG {choice}. {NAMES[choice-1]}')
        ctitle.caption('본문 표현 · 추천 구분 · 원문 근거')
        rows=[r for r in sdg_evidence if r['SDG']==choice]
        if rows:
            df=pd.DataFrame(rows)
            grouped=pd.DataFrame([r for r in suggestions if r['SDG']==choice]).drop(columns='SDG')
            st.caption('추천 구분은 구역·표현의 구체성에 따른 검토 순서이며 실제 SDG 관련성을 확정하지 않습니다.')
            st.dataframe(grouped,hide_index=True,use_container_width=True,column_config={'본문 표현':st.column_config.TextColumn(width='medium'),'추천 구분':st.column_config.TextColumn(width='medium'),'쿼리 조건':st.column_config.TextColumn(width='medium')})
            st.markdown('**초록 작성용 우선 검토 표현**')
            priority=grouped.loc[grouped['추천 구분']=='우선 검토 후보','본문 표현'].tolist()
            eligible=grouped.loc[grouped['추천 구분']!='문맥 근거용','본문 표현'].tolist()
            chosen=st.multiselect('원문 검증 후 사용할 표현 선택',eligible,default=priority,key=f'pick56_{sig}_{choice}')
            if chosen:
                st.code('; '.join(chosen),language=None)
                st.caption('코드 상자의 복사 버튼을 이용하세요. 선택은 실제 SDG 관련성을 확정하지 않습니다.')
            else: st.caption('선택된 표현 없음 — 원문 검토 후 직접 선택하세요.')
            st.caption('한글 의미는 제한된 내장 용어집이며 미등록 표현은 직접 확인해야 합니다.')
            word=st.selectbox('원문 확인할 표현',grouped['본문 표현'].unique())
            for r in sorted(rows,key=evidence_order):
                if r['본문 표현']==word:
                    evidence_card(f"{r['구역']} | PDF {r['PDF 페이지']} | 문장 {r['문장 번호']} | {r['쿼리 조건']}",r['원문 근거'])
            st.download_button('선택 SDG 추천 후보 CSV',grouped.to_csv(index=False).encode('utf-8-sig'),f'SDG{choice:02d}_Candidates.csv','text/csv')
        else: st.caption('충족한 검색조건의 근거가 없습니다. 미충족과 오류는 위 상태표에서 구분하세요.')
        if sdg_evidence:
            st.download_button('SDGs 전체 근거 CSV 다운로드',pd.DataFrame(sdg_evidence).to_csv(index=False).encode('utf-8-sig'),'JBNU_SDG_Evidence.csv','text/csv')
        st.warning('본문에 있는 표현만 참고하세요. 서론의 선행연구나 부정적 결과가 포함될 수 있으므로 실제 연구의 기여 여부를 확인해야 합니다.')
    with t1:
        for group in ['연구 핵심용어 후보','방법·분석기법 후보']:
            st.subheader(group)
            if not keydf.empty: st.dataframe(keydf[keydf['분류']==group],hide_index=True,use_container_width=True)
        st.caption('상대점수는 빈도·구역·구문 길이 기반이며 정확도가 아닙니다.')
        st.download_button('키워드 CSV 다운로드',keydf.to_csv(index=False).encode('utf-8-sig'),'JBNU_Keywords.csv','text/csv')
    with t2:
        for x in keys:
            with st.expander(x['키워드']+f" | 근거 {len(x['ids'])}건"):
                for i in x['ids']: show(lookup[i])
    with t3:
        st.warning('후보 문장만 제공하며 선행연구 인용·가설·부정 표현을 반드시 원문에서 검증하세요.')
        for name,items in sects.items():
            st.subheader(name)
            if not items: st.caption('후보 미검출 — 원문 확인 필요')
            for r in items: show(r)
    with t4:
        st.warning('여러 수치와 연구 대상의 대응관계는 자동 확정하지 않습니다. 원문에서 직접 확인하세요.')
        if nums:
            choices=['전체']+list(dict.fromkeys(n['분류'] for n in nums))
            choice=st.selectbox('수치 분류',choices)
            filtered=numdf if choice=='전체' else numdf[numdf['분류']==choice]
            st.dataframe(filtered,hide_index=True,use_container_width=True)
            st.download_button('전체 수치 CSV 다운로드',numdf.to_csv(index=False).encode('utf-8-sig'),'JBNU_Numbers.csv','text/csv')
        else: st.caption('지원 형식의 수치 미검출')
    with t5:
        report=['JBNU Research Keyword Explorer 5.6','자동 추출 후보 — 원문 검증 필수','[구역 인식]',str(dict(count)),'[키워드]']
        for x in keys:
            report.append(f"{x['키워드']} | {x['분류']}")
            for i in x['ids']:
                r=lookup[i]; report.append(f"PDF {r['page']} / 문장 {i}: {r['raw']}")
        for name,items in sects.items():
            report.append('\n['+name+']')
            for r in items: report.append(f"PDF {r['page']} / 문장 {r['id']}: {r['raw']}")
        report.append('\n[수치 후보]')
        for n in nums: report.append(' | '.join(f'{k}: {v}' for k,v in n.items()))
        report.append('\n[SDG 1~16 본문 검색조건 후보 — 공식 분류 아님]')
        for row in sdg_summary+suggestions+sdg_evidence: report.append(' | '.join(f'{k}: {v}' for k,v in row.items()))
        report.append('\n[한·영 보완 검색 후보 — 공식 분류 아님]')
        for row in context_rows: report.append(' | '.join(f'{k}: {v}' for k,v in row.items()))
        out='\n'.join(report); st.text_area('통합 보고서 미리보기',out,height=400,disabled=True)
        st.download_button('통합 보고서 TXT 다운로드',out.encode('utf-8-sig'),'JBNU_Research_Report.txt','text/plain')
    footer()

if __name__=='__main__': main()
