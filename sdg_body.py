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

def analyze(records, goals=range(1,17)):
    # Match the complete preprocessed body, not the top-N general keywords.
    texts = [r['text'] for r in records]
    starts=[]; total=0
    for t in texts:
        starts.append(total); total += len(be.IndexedText.build(t).tokens)
    evaluator=BodyEvaluator('\n'.join(texts))
    summary=[]; evidence=[]
    for goal in goals:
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
    return summary,evidence
