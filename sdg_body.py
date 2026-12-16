from pathlib import Path
from collections import defaultdict
from bisect import bisect_right
from functools import lru_cache
import re
import json
import boolean_engine as be
from research_support import canonical, contextual_meaning, norm

NAMES = ['빈곤퇴치','기아종식','건강과 웰빙','양질의 교육','성평등','깨끗한 물과 위생','깨끗한 에너지','양질의 일자리와 경제성장','산업·혁신·인프라','불평등 감소','지속가능한 도시와 공동체','책임 있는 소비와 생산','기후행동','해양생태계 보전','육상생태계 보전','평화·정의·제도']
ROOT = Path(__file__).resolve().parent
@lru_cache(maxsize=1)
def load_english_dictionary():
    try:
        with (ROOT / "words.json").open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}
def get_korean_meaning(word, contexts=()):
    word = norm(word)
    special = contextual_meaning(word, contexts)
    if special: return special
    base = canonical(word)
    for term in (word, base):
        if term in KOREAN: return KOREAN[term]
    dictionary = load_english_dictionary()
    for term in (word, base):
        entry = dictionary.get(term, {}) if isinstance(dictionary, dict) else {}
        meaning = entry.get('meaning_ko') if isinstance(entry, dict) else None
        if isinstance(meaning, str) and meaning.strip():
            return meaning + ' (사전 참고)'
    if re.fullmatch(r'[가-힣\s]+',word): return word
    # Offer component glosses only as references, never as a verified phrase translation.
    parts=word.split()
    if 1 < len(parts) <= 6:
        glosses=[]
        for part in parts:
            if part in {'of','the','and','in','to','for','with'}: continue
            sense=contextual_meaning(part,contexts)
            entry=dictionary.get(part,{}) if isinstance(dictionary,dict) else {}
            meaning=sense or KOREAN.get(part) or (entry.get('meaning_ko') if isinstance(entry,dict) else None)
            if not isinstance(meaning,str) or not meaning.strip(): break
            glosses.append(f'{part}: {meaning}')
        else:
            if glosses: return '단어별 참고(구문 확인): ' + ' / '.join(glosses)
    return '한글 의미 미등록 — 원문 확인'

class BodyEvaluator(be.Evaluator):
    def __init__(self, text):
        super().__init__(be.Paper(abstract=text))
        self.positions = defaultdict(list)
        self.start_cache = {}
        for i, token in enumerate(self.index.data['abstract'].tokens):
            self.positions[token].append(i)

    def _eval(self, node, components):
        if node.kind == 'FIELD':
            return self._eval(node.children[0], ('subject_area',) if node.value == 'SUBJAREA' else ('abstract',))
        return super()._eval(node, components)

    def _eval_term(self, kind, query, components):
        if components != ('abstract',) or kind == 'EXACT':
            return super()._eval_term(kind, query, components)
        key = (kind, query, 'abstract')
        if key not in self.term_cache:
            idx = self.index.data['abstract']; q = be._query_tokens(query); hits = []
            if q:
                pats = [be._compile_token_pattern(x) for x in q]
                if q[0] not in self.start_cache:
                    self.start_cache[q[0]] = self.positions.get(q[0], []) if not any(x in q[0] for x in '*?') else [i for token, pos in self.positions.items() if pats[0].fullmatch(token) for i in pos]
                starts = self.start_cache[q[0]]
                for i in starts:
                    j = i+len(q)-1
                    if j < len(idx.tokens) and all(p.fullmatch(idx.tokens[i+k]) for k,p in enumerate(pats)):
                        hits.append(be.Span('abstract',i,j,query,idx.token_slice_text(i,j)))
            self.term_cache[key] = hits
        hits = self.term_cache[key]
        return be.EvalResult(be.Truth.TRUE if hits else be.Truth.FALSE,hits,[])

@lru_cache(maxsize=16)
def load_ast(path):
    return be.parse_query_file(str(path))

def analyze(records, goals=range(1,17), progress=None):
    # Match the complete preprocessed body, not the top-N general keywords.
    texts = [r['text'] for r in records]
    starts=[]; total=0
    for t in texts:
        starts.append(total); total += len(be.IndexedText.build(t).tokens)
    evaluator=BodyEvaluator('\n'.join(texts))
    summary=[]; evidence=[]
    goals = [g for g in goals if 1 <= g <= 16]
    for step, goal in enumerate(goals, 1):
        if not 1 <= goal <= 16: continue
        try:
            ast=load_ast(ROOT/'queries'/f'SDG{goal:02d}.txt')
            result=evaluator._eval(ast,('abstract',))
            seen=set(); terms=set()
            for s in result.spans:
                if s.field!='abstract' or not starts: continue
                a=bisect_right(starts,s.start_token)-1; b=bisect_right(starts,s.end_token)-1
                if a<0 or b>=len(records): continue
                ids=tuple(r['id'] for r in records[a:b+1]); key=(s.start_token,s.end_token,s.query)
                if key in seen: continue
                seen.add(key); terms.add(s.matched_text.casefold())
                evidence.append({'SDG':goal,'목표':NAMES[goal-1],'본문 표현':s.matched_text,'쿼리 조건':s.query,'구역':' / '.join(dict.fromkeys(r['section'] for r in records[a:b+1])),'PDF 페이지':' / '.join(dict.fromkeys(r['page'] for r in records[a:b+1])),'문장 번호':', '.join(map(str,ids)),'원문 근거':'\n'.join(r['raw'] for r in records[a:b+1])})
            status={be.Truth.TRUE:'본문 검색조건 충족 후보',be.Truth.FALSE:'본문 조건 미충족',be.Truth.UNKNOWN:'판정 보류'}[result.truth]
            summary.append({'SDG':goal,'목표':NAMES[goal-1],'상태':status,'표현 종류 수':len(terms),'근거 건수':len(seen)})
        except Exception as exc:
            summary.append({'SDG':goal,'목표':NAMES[goal-1],'상태':'분석 오류: '+str(exc),'표현 종류 수':0,'근거 건수':0})
        if progress: progress(step, len(goals), goal)
    return summarize(summary, evidence)


# Keep all Boolean matches; recommendations are a separate conservative heuristic.
GENERIC = set("energy supplies agriculture agricultural production development system systems species material materials process analysis research study technology technologies biomass biochar policy management impact effects result results water soil plant crops crop yield performance".split())
PURPOSE = re.compile(r"\b(?:hypothesiz\w*|aim\w*|objective|purpose|we expected|this study (?:investigat\w*|examin\w*))\b|연구 목적|연구 가설", re.I)
CITED = re.compile(r"\[\s*\d|\bet al\.", re.I)

def summarize(summary, evidence):
    grouped = {}
    for r in evidence:
        word = ' '.join(r['본문 표현'].split()).casefold()
        key = (r['SDG'], word, r['문장 번호'])
        if key not in grouped:
            grouped[key] = dict(r, **{'본문 표현':word, '조건 목록':set()})
        grouped[key]['조건 목록'].add(r['쿼리 조건'])
    rows = []
    for r in grouped.values():
        r['쿼리 조건'] = ' | '.join(sorted(r.pop('조건 목록')))
        rows.append(r)
    for row in summary:
        subset = [r for r in rows if r['SDG']==row['SDG']]
        row['표현 종류 수'] = len({r['본문 표현'] for r in subset})
        row['근거 건수'] = len(subset)
    return summary, rows

def recommend(evidence, summary):
    groups = defaultdict(list)
    goalsets = defaultdict(set)
    statuses = {s['SDG']:s['상태'] for s in summary}
    for r in evidence:
        groups[(r['SDG'],r['본문 표현'])].append(r)
        goalsets[r['본문 표현']].add(r['SDG'])
    output=[]
    for (goal,word),rows in groups.items():
        core=[r for r in rows if (r['구역'] in ('연구 방법','연구 결과','결론','결과 및 고찰') or (r['구역']=='서론' and PURPOSE.search(r['원문 근거']))) and not CITED.search(r['원문 근거'])]
        ambiguous = word in GENERIC or (len(word.split()) == 1 and len(core) < 2) or (len(goalsets[word]) > 1 and len(core) < 2)
        prox = any(re.search(r'\b(?:W|PRE)/\d+', r['쿼리 조건'], re.I) for r in rows)
        fragment = prox or len(word.split()) > 6 or bool(re.search(r'\b(?:these|those|this|which|that|of the|in the)\b', word))
        if fragment:
            tier='문맥 근거용'; reason='근접검색 구간 또는 문장 조각 — 키워드 복사 제외'
        elif statuses.get(goal) != '본문 검색조건 충족 후보' or ambiguous:
            tier='검토 필요'
            reason='단일어·일반어·복수 SDG 또는 조건 판정 보류'
        elif core and len(rows) >= 2:
            tier='우선 검토 후보'; reason='목적·방법·결과·결론 구역 근거 있음'
        else:
            tier='관련 후보'; reason='배경·방법·고찰 등 근거 중심'
        output.append({'SDG':goal,'본문 표현':word,'한글 의미':get_korean_meaning(word, [r['원문 근거'] for r in rows]),'추천 구분':tier,'판단 근거':reason,'핵심 구역 근거':len(core),'근거 건수':len(rows),'쿼리 조건':' | '.join(sorted({q for r in rows for q in r['쿼리 조건'].split(' | ')}))})
    order={'우선 검토 후보':0,'관련 후보':1,'검토 필요':2,'문맥 근거용':3}
    return sorted(output,key=lambda r:(r['SDG'],order[r['추천 구분']],-r['핵심 구역 근거'],-r['근거 건수'],r['본문 표현']))


KOREAN = dict(line.split('|',1) for line in """soil fertility|토양 비옥도
industrial wastewater|산업폐수
industrial effluents|산업방류수
lead contamination|납 오염
lead removal|납 제거
safe drinking water|안전한 식수
ground water|지하수
groundwater contamination|지하수 오염
polluted water|오염된 물
contamination of water|수질 오염
heavy metal removal|중금속 제거
adsorption|흡착
adsorbent|흡착제
nanocomposite|나노복합소재
air quality|대기질
cardiovascular diseases|심혈관 질환
particulate matter|입자상 물질
health and the environment|건강과 환경
crop yield|작물 수확량
sustainable agriculture|지속가능한 농업
food security|식량 안보
fertilizers|비료
fertilizer|비료
organic material|유기물질
organic matter|유기물
agriculture|농업
agricultural intensification|농업 집약화
biochar|바이오차
biomass|바이오매스
energy|에너지
pyrolysis|열분해
carbon neutrality|탄소중립
renewable energy|재생에너지
hydrogen production|수소 생산
water splitting|물 분해
clean energy|청정에너지
climate change|기후변화
greenhouse gas emissions|온실가스 배출
soil health|토양 건강
microbial communities|미생물 군집
biodiversity|생물다양성
water quality|수질
poverty|빈곤
gender equality|성평등
public health|공중보건
educational infrastructure|교육 인프라
sustainable development|지속가능발전
waste management|폐기물 관리
marine conservation|해양 보전
forest management|산림 관리
human rights|인권
labor law|노동법
income inequality|소득 불평등
urban planning|도시 계획
energy efficiency|에너지 효율
water pollution|수질오염
food waste|음식물 쓰레기""".splitlines())

KOREAN.update(dict(line.split('|',1) for line in """water|물
waters|수역
ecosystem|생태계
ecosystems|생태계
conservation|보전
agricultural productivity|농업 생산성
supplies|공급품·공급(문맥 확인)
food|식량·식품
soil|토양
plant|식물
plants|식물
crop|작물
crops|작물
species|종
habitat|서식지
habitats|서식지
forest|산림
forests|산림
wetland|습지
wetlands|습지
pollution|오염
pollutant|오염물질
pollutants|오염물질
wastewater|폐수
wastewater treatment|폐수 처리
water resources|수자원
water conservation|물 보전
water use efficiency|물 이용 효율
irrigation|관개
freshwater|담수
groundwater|지하수
surface water|지표수
resource|자원
resources|자원
resource efficiency|자원 효율
material|소재·물질
materials|소재·물질
technology|기술
technologies|기술
community|군집·공동체
communities|군집·공동체
emission|배출
emissions|배출
carbon emissions|탄소 배출
carbon dioxide|이산화탄소
co2 emission reduction|이산화탄소 배출 감소
solar energy|태양에너지
photocatalyst|광촉매
photocatalysts|광촉매
fuel efficiency|연료 효율
energy conversion efficiency|에너지 전환 효율
nitrogen|질소
phosphorus|인
soil organic carbon|토양 유기탄소
nutrient cycling|양분 순환
recycling|재활용
renewable resources|재생가능 자원
sustainable agriculture|지속가능한 농업
sustainable manufacturing|지속가능한 제조""".splitlines()))

KOREAN.update(dict(line.split('|',1) for line in """obesity|비만
hypertension|고혈압
blood pressure|혈압
systolic blood pressure|수축기 혈압
diastolic blood pressure|이완기 혈압
ambulatory blood pressure|활동혈압
inflammatory marker|염증 지표
exercise|운동
aerobic exercise|유산소 운동
dietary intervention|식이 중재
control group|대조군
randomized controlled trial|무작위 대조시험
diabetes|당뇨병
fruit|과일
fruits|과일
vegetable|채소
vegetables|채소
access|접근·접근성
solar cell|태양전지
solar cells|태양전지
photovoltaics|태양광 발전
open circuit voltage|개방회로전압
short circuit current|단락전류
power conversion efficiency|전력 변환 효율
solar energy conversion|태양에너지 변환
full inclusion|완전 통합·포용 (문맥 확인)
p-value|p값
confidence interval|신뢰구간
standard deviation|표준편차
regression|회귀분석
machine learning|기계학습
neural network|신경망
x-ray diffraction|X선 회절
scanning electron microscopy|주사전자현미경법
crystal structure|결정 구조
phase transition|상전이
grain size|결정립 크기
tensile strength|인장강도
yield strength|항복강도
thermal conductivity|열전도도
particle size|입자 크기
lithium ion battery|리튬이온전지
learning outcome|학습 성과
educational attainment|교육 성취도
student engagement|학생 참여
social inclusion|사회적 포용
income inequality|소득 불평등
employment rate|고용률
carbon capture|탄소 포집
life cycle assessment|전과정 평가
greenhouse gas emission|온실가스 배출
marine pollution|해양 오염
forest restoration|산림 복원""".splitlines()))

def evidence_order(row):
    section = row['구역']
    if section == '서론' and PURPOSE.search(row['원문 근거']): return 0
    return {'연구 결과':1,'결론':2,'결과 및 고찰':3,'연구 방법':4,'고찰':5,'서론':6}.get(section,7)
