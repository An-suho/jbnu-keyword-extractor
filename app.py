import re
import hashlib
from pathlib import Path
from sdg_body import analyze as analyze_sdgs, NAMES, recommend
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
    st.set_page_config(page_title='JBNU Research Keyword Explorer 5.1',page_icon='🔍',layout='wide')
    st.title('JBNU Research Keyword Explorer 5.1')
    st.subheader('전북대학교 논문 핵심 키워드 자동 추출 시스템')
    st.info('논문 구역별 핵심정보와 원문 근거를 제공하는 규칙 기반 검증용 프로그램입니다.')
    auto=st.sidebar.radio('키워드 선정 방식',['자동 선별','개수 직접 설정'])=='자동 선별'
    limit=50 if auto else st.sidebar.slider('최대 키워드 개수',5,50,25)
    st.sidebar.caption('자동 선별: 상대점수 기준, 최대 50개 안전 제한. 정확도 보장 아님.')
    exclude=st.sidebar.checkbox('기존 초록·저자 키워드 제외',True)
    mode=st.radio('논문 입력 방식',['본문 직접 입력','PDF / TXT 업로드'],horizontal=True)
    pages=[]
    if mode=='본문 직접 입력':
        text=st.text_area('논문 본문',height=300); pages=[('-',text)] if text.strip() else []
    else:
        f=st.file_uploader('논문 파일',type=['pdf','txt'])
        if f:
            try:
                if f.name.lower().endswith('.pdf'):
                    reader=PdfReader(f); pages=[(i+1,p.extract_text() or '') for i,p in enumerate(reader.pages)]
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
    if b.button('분석 결과 초기화'): st.session_state.pop('v51',None)
    if a.button('핵심 키워드 분석',type='primary'):
        st.session_state.pop('v51',None)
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
                    st.session_state['v51']=(sig,rec,intro,keywords(rec,limit,auto),numbers(rec),sections(rec),sdg_result)
                bar.empty()
    result=st.session_state.get('v51')
    if not result: return
    if result[0]!=sig: st.info('입력 또는 설정 변경: 다시 분석하세요.'); return
    _,rec,intro,keys,nums,sects,sdgs=result
    sdg_summary,sdg_evidence=sdgs
    suggestions=recommend(sdg_evidence,sdg_summary)
    if exclude and not intro: st.warning('서론 제목 미검출: 기존 초록 및 출판정보가 완전히 제외되었는지 확인하세요.')
    count=Counter(r['section'] for r in rec)
    if '연구 결과' not in count and '결과 및 고찰' not in count: st.warning('결과 구역 미검출: 연구성과 자동 분류에 제한이 있습니다.')
    cols=st.columns(4)
    for col,label,val in zip(cols,['분석 단어 수','핵심 키워드','분석 문장 후보','수치 후보'],[sum(len(TOKEN.findall(r['text'])) for r in rec),len(keys),len(rec),len(nums)]): col.metric(label,val)
    with st.expander('본문 구역 인식 현황'): st.dataframe(pd.DataFrame(list(count.items()),columns=['구역','문장 후보 수']),hide_index=True)
    ts,t1,t2,t3,t4,t5=st.tabs(['SDGs 키워드 분석','핵심 키워드','원문 추출 근거','초록 작성 지원','정량적 연구정보','통합 보고서'])
    lookup={r['id']:r for r in rec}
    def show(r):
        st.caption(f"{r['section']} | PDF {r['page']} | 문장 {r['id']}"); st.text(r['raw'])
    keydf=pd.DataFrame([{k:v for k,v in x.items() if k!='ids'} for x in keys]); numdf=pd.DataFrame(nums)
    with ts:
        st.subheader('SDG 1~16 본문 검색조건 분석')
        st.info('기존 검색식의 제목·초록·저자키워드 검색 범위를 본문으로 바꾼 후보 분석입니다. Scopus 공식 분류가 아니며, 연구분야 조건은 입력되지 않아 판정 보류될 수 있습니다.')
        st.dataframe(pd.DataFrame(sdg_summary),hide_index=True,use_container_width=True)
        choice=st.selectbox('상세 확인할 SDG',range(1,17),format_func=lambda i:f'SDG {i}. {NAMES[i-1]}')
        icon=Path(__file__).resolve().parent/f'logo-{choice}_120x120_png.png'
        if icon.exists(): st.image(str(icon),width=90)
        rows=[r for r in sdg_evidence if r['SDG']==choice]
        if rows:
            df=pd.DataFrame(rows)
            grouped=pd.DataFrame([r for r in suggestions if r['SDG']==choice]).drop(columns='SDG')
            st.caption('추천 구분은 구역·표현의 구체성에 따른 검토 순서이며 실제 SDG 관련성을 확정하지 않습니다.')
            st.dataframe(grouped,hide_index=True,use_container_width=True)
            priority=grouped.loc[grouped['추천 구분']=='우선 검토 후보','본문 표현'].tolist()
            if priority:
                st.code('; '.join(priority),language=None)
                st.caption('위 코드 상자의 복사 버튼을 이용하세요. 초록 사용 전 원문 검증 필수.')
            else: st.caption('우선 검토 후보 없음 — 관련 후보 및 검토 필요 표현을 확인하세요.')
            word=st.selectbox('원문 확인할 표현',grouped['본문 표현'].unique())
            for r in rows:
                if r['본문 표현']==word:
                    st.caption(f"{r['구역']} | PDF {r['PDF 페이지']} | 문장 {r['문장 번호']} | {r['쿼리 조건']}")
                    st.text(r['원문 근거'])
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
        report=['JBNU Research Keyword Explorer 5.1','자동 추출 후보 — 원문 검증 필수','[구역 인식]',str(dict(count)),'[키워드]']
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
        out='\n'.join(report); st.text_area('통합 보고서 미리보기',out,height=400,disabled=True)
        st.download_button('통합 보고서 TXT 다운로드',out.encode('utf-8-sig'),'JBNU_Research_Report.txt','text/plain')
    st.caption('SDG 17 제외 | 본문 검색조건 분석은 공식 Scopus 분류와 다릅니다.')

if __name__=='__main__': main()
