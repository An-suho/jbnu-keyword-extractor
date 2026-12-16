"""Local bilingual supplementary rules; not Elsevier classification."""
import re
from collections import Counter
from sdg_body import KOREAN, get_korean_meaning
from research_support import canonical, redundant_short, sentence_ids
RULES = [
(1,'빈곤 감소','poverty reduction',r'빈곤\s*(?:감소|완화|퇴치)|poverty reduction|poverty alleviation'),
(2,'식량 안보','food security',r'식량\s*안보|food security'),(2,'작물 수확량','crop yield',r'작물\s*(?:수확량|생산성)|벼\s*(?:수확량|생산성)|crop yields?|rice (?:yield|productivity)'),(2,'토양 비옥도','soil fertility',r'토양\s*비옥도|soil fertility'),(2,'지속가능한 농업','sustainable agriculture',r'지속\s*가능한\s*농업|sustainable agriculture'),
(3,'공중보건','public health',r'공중\s*보건|public health'),(3,'질병 예방','disease prevention',r'질병\s*예방|disease prevention'),
(4,'교육 접근성','access to education',r'교육\s*접근성|access to education'),(4,'학습 성과','learning outcomes',r'학습\s*성과|learning outcomes?'),
(5,'성평등','gender equality',r'성\s*평등|gender equality'),(5,'성차별','gender discrimination',r'성\s*차별|gender discrimination'),
(6,'수질 개선','water quality improvement',r'수질\s*개선|water quality improvement'),(6,'폐수 처리','wastewater treatment',r'폐수\s*처리|하수\s*처리|wastewater treatment'),
(7,'연비 향상','fuel efficiency improvement',r'연비(?:\s*(?:를|의|가))?\s*(?:향상|개선)|fuel efficiency improvement|improv\w* fuel efficiency'),(7,'에너지 효율','energy efficiency',r'에너지\s*효율|energy efficiency'),(7,'재생에너지','renewable energy',r'재생\s*에너지|renewable energy'),(7,'수소 생산','hydrogen production',r'수소\s*(?:생산|제조)|hydrogen production'),
(8,'양질의 일자리','decent work',r'양질의\s*일자리|decent work'),(8,'고용 창출','employment creation',r'고용\s*창출|employment creation|job creation'),
(9,'차체 경량화','vehicle lightweighting',r'(?:자동차|차체|차량)(?:\s*의)?\s*경량화|vehicle lightweighting|vehicle weight reduction'),(9,'이종 금속 접합','dissimilar metal joining',r'이종\s*(?:금속|소재|재료)(?:\s*의|\s*간)?\s*접합|dissimilar metal joining'),(9,'마찰교반점용접','friction stir spot welding',r'마찰\s*교반\s*점\s*용접|friction stir spot welding'),(9,'지속가능한 제조','sustainable manufacturing',r'지속\s*가능한\s*제조|sustainable manufacturing'),
(10,'소득 불평등','income inequality',r'소득\s*불평등|income inequality'),(10,'사회적 포용','social inclusion',r'사회적\s*포용|social inclusion'),
(11,'지속가능한 도시','sustainable cities',r'지속\s*가능한\s*도시|sustainable cit(?:y|ies)'),(11,'대중교통','public transport',r'대중\s*교통|public transport(?:ation)?'),
(12,'자원 효율','resource efficiency',r'자원\s*(?:이용\s*)?효율|resource efficiency'),(12,'폐기물 재활용','waste recycling',r'폐기물\s*재활용|waste recycling'),(12,'전과정 평가','life cycle assessment',r'전\s*과정\s*평가|life cycle assessment'),
(13,'이산화탄소 배출 감소','CO2 emission reduction',r'(?:이산화\s*탄소|CO[₂2])\s*배출(?:량)?(?:\s*(?:을|의|이))?\s*(?:감소|저감|절감|감축)|(?:CO[₂2]|carbon dioxide) emissions? reduction|reduc\w* (?:CO[₂2]|carbon dioxide) emissions?'),(13,'온실가스 감축','greenhouse gas mitigation',r'온실\s*가스\s*(?:배출\s*)?(?:감축|저감)|greenhouse gas mitigation'),(13,'기후변화','climate change',r'기후\s*변화|climate change'),(13,'탄소중립','carbon neutrality',r'탄소\s*중립|carbon neutrality'),
(14,'해양 보전','marine conservation',r'해양\s*(?:생태계\s*)?보전|marine conservation'),(14,'해양 오염','marine pollution',r'해양\s*오염|marine pollution'),
(15,'생물다양성','biodiversity',r'생물\s*다양성|biodiversity'),(15,'토양 건강','soil health',r'토양\s*건강|soil health'),(15,'산림 복원','forest restoration',r'산림\s*복원|forest restoration'),
(16,'인권','human rights',r'인권|human rights'),(16,'부패 방지','anti-corruption',r'부패\s*방지|anti[- ]corruption')]
PATTERNS=[(g,k,e,re.compile(p,re.I)) for g,k,e,p in RULES]
CAUTION=re.compile(r'기대|가능성|기여할|수\s*있|목적|선행\s*연구|\[\s*\d|\bet al\.|\b(?:may|could|potential|expected|aim|hypothesis)\b',re.I)
NEG=re.compile(r'않[았는]|없[었는]|미미|유의하지|\b(?:not|no significant|failed to)\b',re.I)

def context_candidates(records):
    rows=[]; seen=set()
    for r in records:
        for g,ko,en,pat in PATTERNS:
            for m in pat.finditer(r['text']):
                key=(g,ko,r['id'])
                if key in seen: continue
                seen.add(key)
                section=r['section']
                if NEG.search(r['text']): status='부정 표현 확인 필요'
                elif section=='서론' or CAUTION.search(r['text']): status='배경·목적·기대효과 후보'
                elif section in ('연구 결과','결론','결과 및 고찰'): status='결과·결론 구역 후보 — 실측 여부 확인'
                else: status='방법·기타 문맥 후보'
                rows.append({'SDG':g,'본문 표현':m.group(),'한글 의미':ko,'영문 대응 표현':en,'근거 구분':status,'구역':section,'PDF 페이지':r['page'],'문장 번호':r['id'],'원문 근거':r['raw']})
    return sorted(rows,key=lambda x:(x['SDG'],x['문장 번호'],x['본문 표현']))

# Energy-specific additions: technical terms remain candidates, not evidence of SDG contribution.
EXTRA_RULES = [
(7,'태양에너지','solar energy',r'태양\s*(?:광|에너지)|\bsolar (?:energy|light|radiation)\b|\bsunlight\b'),
(7,'물 분해','water splitting',r'물\s*분해|수분해|\bwater[- ]splitting\b'),
(7,'광촉매','photocatalyst',r'광\s*촉매|\bphotocatalysts?\b|\bphotocatalysis\b'),
(7,'에너지 전환 효율','energy conversion efficiency',r'에너지\s*전환\s*효율|\benergy conversion efficienc(?:y|ies)\b'),
(7,'광전기화학','photoelectrochemistry',r'광\s*전기\s*화학|\bphotoelectrochem\w*\b'),
(7,'태양광 수소 생산','solar hydrogen production',r'태양광\s*(?:기반\s*|이용\s*)?수소\s*생산|\bsolar hydrogen production\b'),
]
PATTERNS.extend((g,k,e,re.compile(p,re.I)) for g,k,e,p in EXTRA_RULES)
# Generic technical terms are supplementary candidates, not automatic recommendations.
TECHNICAL={'photocatalyst','water splitting','photoelectrochemistry'}

def group_candidates(goal, suggestions, evidence, context):
    groups={}
    def sentence_key(value):
        # Existing search evidence uses comma-separated strings; context uses integers.
        return tuple(int(n) for n in re.findall(r'\d+', str(value)))
    def norm(word): return re.sub(r'\s+',' ',word.strip().casefold())
    plurals={'ecosystems':'ecosystem','fertilizers':'fertilizer','materials':'material','technologies':'technology','communities':'community','species':'species','crops':'crop','plants':'plant','pollutants':'pollutant','emissions':'emission','resources':'resource','habitats':'habitat','forests':'forest','wetlands':'wetland','photocatalysts':'photocatalyst'}
    def canonical_word(word):
        parts=norm(word).split()
        if parts: parts[-1]=plurals.get(parts[-1],parts[-1])
        return ' '.join(parts)
    aliases={}
    for r in context:
        if r['SDG']==goal:
            canonical_alias=norm(r['영문 대응 표현'])
            for w in (r['본문 표현'],r['한글 의미'],r['영문 대응 표현']): aliases[norm(w)]=canonical_alias
    def get(word,ko):
        k=canonical(aliases.get(norm(word),norm(word)))
        if not ko or '미등록' in ko: ko=get_korean_meaning(k)
        if k not in groups: groups[k]={'키워드 후보':k,'한글 의미':ko,'sources':set(),'tiers':set(),'evidence':{},'eligible':False}
        g=groups[k]
        if not g['한글 의미'] or '미등록' in g['한글 의미']: g['한글 의미']=ko
        return g
    for r in suggestions:
        if r['SDG']!=goal: continue
        g=get(r['본문 표현'],r['한글 의미']); g['sources'].add('기존 검색식'); g['tiers'].add(r['추천 구분']); g['eligible'] |= r['추천 구분']!='문맥 근거용'
        for e in evidence:
            if e['SDG']==goal and e['본문 표현']==r['본문 표현']: g['evidence'][sentence_key(e['문장 번호'])]=e
    for r in context:
        if r['SDG']!=goal: continue
        g=get(r['영문 대응 표현'],r['한글 의미']); g['sources'].add('국문·영문 확장 검색'); g['tiers'].add('관련 문맥 확인' if norm(r['영문 대응 표현']) in TECHNICAL else '추가 관련 키워드'); g['eligible']=True
        g['evidence'].setdefault(sentence_key(r['문장 번호']),r)
    out=[]
    for g in groups.values():
        ev=sorted(g['evidence'].values(),key=lambda r:({'연구 결과':0,'결론':1,'결과 및 고찰':2,'서론':3}.get(r['구역'],4),sentence_key(r['문장 번호'])))
        meaning=get_korean_meaning(g['키워드 후보'], [r['원문 근거'] for r in ev])
        if '미등록' in meaning or ('사전 참고' in meaning and g['한글 의미'] and '미등록' not in g['한글 의미']): meaning=g['한글 의미']
        out.append({'키워드 후보':g['키워드 후보'],'한글 의미':meaning,'검색 출처':' · '.join(sorted(g['sources'])),'검토 구분':' · '.join(sorted(g['tiers'])),'근거 문장 수':len(set().union(*(sentence_ids(r['문장 번호']) for r in ev))),'eligible':g['eligible'],'evidence':ev})
    for short in out:
        short_ids=set().union(*(sentence_ids(r['문장 번호']) for r in short['evidence']))
        short['duplicate_of']=''
        for long in out:
            if (short is not long and short_ids and redundant_short(short['키워드 후보'],long['키워드 후보'])
                and short['검색 출처']==long['검색 출처'] and short['검토 구분']==long['검토 구분']
                and short_ids==set().union(*(sentence_ids(r['문장 번호']) for r in long['evidence']))):
                short['duplicate_of']=long['키워드 후보']; break
    return sorted(out,key=lambda r:(not r['eligible'], '우선 검토 후보' not in r['검토 구분'], '검토 필요' in r['검토 구분'], -len(r['키워드 후보'].split()),-r['근거 문장 수'],r['키워드 후보']))
