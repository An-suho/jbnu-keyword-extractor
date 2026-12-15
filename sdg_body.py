from pathlib import Path
from collections import defaultdict
from bisect import bisect_right
from functools import lru_cache
import re
import boolean_engine as be

NAMES = ['빈곤퇴치','기아종식','건강과 웰빙','양질의 교육','성평등','깨끗한 물과 위생','깨끗한 에너지','양질의 일자리와 경제성장','산업·혁신·인프라','불평등 감소','지속가능한 도시와 공동체','책임 있는 소비와 생산','기후행동','해양생태계 보전','육상생태계 보전','평화·정의·제도']
ROOT = Path(__file__).resolve().parent

class BodyEvaluator(be.Evaluator):
    def __init__(self, text):
        super().__init__(be.Paper(abstract=text))
        self.positions = defaultdict(list)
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
                starts = self.positions.get(q[0], []) if not any(x in q[0] for x in '*?') else [i for token, pos in self.positions.items() if pats[0].fullmatch(token) for i in pos]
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
        core=[r for r in rows if (r['구역'] in ('연구 결과','결론','결과 및 고찰') or (r['구역']=='서론' and PURPOSE.search(r['원문 근거']))) and not CITED.search(r['원문 근거'])]
        ambiguous = word in GENERIC or len(word.split()) == 1 or len(goalsets[word])>1
        if statuses.get(goal) != '본문 검색조건 충족 후보' or ambiguous:
            tier='검토 필요'
            reason='단일어·일반어·복수 SDG 또는 조건 판정 보류'
        elif core:
            tier='우선 검토 후보'; reason='목적·결과·결론 구역 근거 있음'
        else:
            tier='관련 후보'; reason='배경·방법·고찰 등 근거 중심'
        output.append({'SDG':goal,'본문 표현':word,'추천 구분':tier,'판단 근거':reason,'핵심 구역 근거':len(core),'근거 건수':len(rows),'쿼리 조건':' | '.join(sorted({q for r in rows for q in r['쿼리 조건'].split(' | ')}))})
    order={'우선 검토 후보':0,'관련 후보':1,'검토 필요':2}
    return sorted(output,key=lambda r:(r['SDG'],order[r['추천 구분']],-r['핵심 구역 근거'],-r['근거 건수'],r['본문 표현']))
