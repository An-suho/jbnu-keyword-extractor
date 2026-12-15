import streamlit as st
import pandas as pd
import re
import hashlib
from collections import Counter, defaultdict
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(
    page_title="JBNU Research Keyword Explorer",
    page_icon="🔍",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
}
.stButton > button {
    background-color: #174734;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("JBNU Research Keyword Explorer 3.0")
st.subheader("전북대학교 논문 핵심 키워드 자동 추출 시스템")

st.info(
    "논문 본문을 기반으로 핵심 연구용어, 연구 방법, "
    "실험 조건, 연구성과 및 초록 작성 참고자료를 제공합니다."
)

STOP = set(ENGLISH_STOP_WORDS) | set("""
study studies research paper article
figure figures table tables using used
however therefore also et al obtained
present previous respectively different
results result findings demonstrated
suggest evidence compared reference
sample samples potential applications
contribute increased decreased increasing
decreasing investigate investigated
evaluated characterized synthesized
prepared measured achieved improved
revealed aim aimed objective purpose
based conducted performed collected
analyzed analysed examined showed
found observed significant indicated
may might could would high low higher lower
연구 논문 결과 분석 사용 이용
대한 위한 통해 따른 또한 경우
있다 있으며 하였다 한다 이러한
것으로 것이다 나타났다 관련 수행
확인 비교 각각 매우 그리고 특히
""".split())

GENERIC = set("""
production activity performance size
structure morphology development
effect effects data value values
method methods analysis system
process properties application
light energy concentration
증가 감소 향상 방법 효과 특성
구조 성능 수치 결과
""".split())

TOKEN = re.compile(
    r"[A-Za-z][A-Za-z0-9]*"
    r"(?:[-–][A-Za-z0-9]+)*"
    r"|[가-힣]{2,}"
)

METHOD = (
    r"\b(?:method|technique|microscopy|"
    r"diffraction|chromatography|spectroscopy|"
    r"simulation|regression|survey|interview|"
    r"sequencing|assay|modeling|modelling|"
    r"measurement|randomized trial|"
    r"questionnaire|meta-analysis)\b"
    r"|분석법|측정법|합성법|실험법|"
    r"현미경|회절|분광|설문|인터뷰"
)

CONDITION = (
    r"\b(?:irradiation|temperature|pressure|"
    r"humidity|incubation|exposure|"
    r"experimental condition|treatment condition)\b"
    r"|온도|압력|습도|조사조건|배양조건"
)

MATERIAL = (
    r"\b(?:nanoparticles?|nanomaterials?|"
    r"alloys?|composites?|polymers?|"
    r"ceramics?|catalysts?|electrodes?|"
    r"membranes?|specimens?)\b"
    r"|나노입자|합금|복합재|촉매|전극"
)

IMPLICATION = (
    r"\b(?:carbon neutrality|renewable energy|"
    r"clean energy|sustainable development|"
    r"sustainable hydrogen|climate change|"
    r"public health|policy implications|"
    r"energy efficiency|environmental protection)\b"
    r"|탄소중립|재생에너지|지속가능|"
    r"기후변화|정책적 시사점"
)

SECTION_PATTERNS = {
    "연구 목적": (
        r"\b(?:aim|aimed|objective|purpose|"
        r"investigate|seek|examines)\b"
        r"|연구 목적|연구 목표|규명|알아보고자"
    ),
    "연구 방법": (
        r"\b(?:method|methods|prepared|"
        r"synthesized|measured|fabricated|"
        r"characterized|evaluated|conducted|"
        r"collected|analyzed|analysed|"
        r"surveyed|interviewed)\b"
        r"|실험|측정|합성|제조|분석하였|"
        r"조사하였|수집하였"
    ),
    "연구 결과": (
        r"\b(?:results|revealed|demonstrated|"
        r"increased|decreased|achieved|"
        r"improved|observed|showed|found|"
        r"reduced|significant)\b"
        r"|결과|증가|감소|향상|확인되었|"
        r"나타났다|유의한"
    ),
    "연구 결론 및 시사점": (
        r"\b(?:conclusion|concluded|"
        r"findings suggest|implications|"
        r"potential applications|"
        r"may contribute|indicate that|"
        r"future research)\b"
        r"|결론|시사점|기대된다|"
        r"가능성을|기여할|제안한다"
    )
}

NUMBER = re.compile(
    r"(?<!\w)[+-]?\d+(?:[.,]\d+)*\s*"
    r"(?:%|℃|°C|°F|K\b|nm\b|μm\b|µm\b|"
    r"mm\b|cm\b|kg\b|mg\b|g\b|"
    r"mL\b|L\b|MPa\b|GPa\b|kPa\b|"
    r"mV\b|V\b|mA\b|A\b|eV\b|"
    r"Hz\b|kHz\b|MHz\b|rpm\b|ppm\b|ppb\b|"
    r"hours?\b|minutes?\b|seconds?\b|"
    r"days?\b|years?\b|fold\b|"
    r"배|명|건|개|시간|일|년)"
    r"|\b[pP]\s*[<≤=>≥]\s*\d*\.?\d+"
    r"|\b[nN]\s*=\s*\d+"
    r"|\b(?:R²|R2|r)\s*=\s*[+-]?\d+(?:\.\d+)?"
)


def prepare_sentences(pages):

    records = []

    for page_no, text in pages:

        parts = re.split(
            r"(?im)^\s*(?:\d+\.?\s*)?"
            r"(?:references|bibliography|참고문헌)"
            r"\s*:?\s*$",
            text,
            maxsplit=1
        )

        cleaned = parts[0].replace("\u00ad", "")
        cleaned = re.sub(
            r"\s+", " ", cleaned
        ).strip()

        sentences = re.split(
            r"(?<=[.!?。])\s+",
            cleaned
        )

        for sentence in sentences:

            if sentence.strip():

                records.append({
                    "id": len(records) + 1,
                    "page": page_no,
                    "text": sentence.strip()
                })

        if len(parts) > 1:
            break

    return records


def valid(word):

    return (
        len(word) >= 2
        and word.lower() not in STOP
    )


def classify(keyword):

    if re.search(
        METHOD, keyword, re.I
    ):
        return "연구 방법·분석기법"

    if re.search(
        CONDITION, keyword, re.I
    ):
        return "실험 조건"

    if re.search(
        MATERIAL, keyword, re.I
    ):
        return "연구 소재"

    if re.search(
        IMPLICATION, keyword, re.I
    ):
        return "연구 시사점"

    return "핵심 연구 주제"


def find_abbreviations(records):

    aliases = {}

    pattern = (
        r"\b([A-Za-z][A-Za-z0-9-]*"
        r"(?:\s+[A-Za-z][A-Za-z0-9-]*){0,5})"
        r"\s*\(([A-Z][A-Z0-9-]{1,9})\)"
    )

    for record in records:

        for match in re.finditer(
            pattern, record["text"]
        ):

            words = match.group(1).split()
            short = match.group(2)

            for size in range(
                1, len(words) + 1
            ):

                phrase = words[-size:]

                initials = "".join(
                    part[0].upper()
                    for word in phrase
                    for part in word.split("-")
                    if part
                )

                if initials == short:

                    full = " ".join(phrase)

                    aliases[full.lower()] = (
                        full + " (" + short + ")"
                    )

                    break

    return aliases


def extract_keywords(records, limit):

    counts = Counter()
    maximal = Counter()
    evidence = defaultdict(set)
    originals = {}

    aliases = find_abbreviations(records)

    for record in records:

        text = record["text"]
        idx = record["id"]

        chunks = re.split(
            r"[,;:!?()./\[\]\n]",
            text
        )

        for chunk in chunks:

            runs = []
            current = []

            for word in TOKEN.findall(chunk):

                if valid(word):
                    current.append(word)

                else:

                    if current:
                        runs.append(current)

                    current = []

            if current:
                runs.append(current)

            for run in runs:

                if 1 <= len(run) <= 5:

                    maximal[
                        " ".join(run).lower()
                    ] += 1

                for size in range(
                    1, min(5, len(run)) + 1
                ):

                    for i in range(
                        len(run) - size + 1
                    ):

                        phrase = " ".join(
                            run[i:i+size]
                        )

                        key = phrase.lower()

                        if (
                            size == 1
                            and key in GENERIC
                        ):
                            continue

                        if not re.search(
                            r"(?<!\w)"
                            + re.escape(phrase)
                            + r"(?!\w)",
                            text,
                            re.I
                        ):
                            continue

                        counts[key] += 1
                        evidence[key].add(idx)

                        originals.setdefault(
                            key, phrase
                        )

    candidates = []

    record_map = {
        r["id"]: r for r in records
    }

    for key, count in counts.items():

        length = len(key.split())
        category = classify(key)

        acronym = bool(
            re.fullmatch(
                r"[A-Z][A-Z0-9-]{1,9}",
                originals[key]
            )
        )

        recognized = (
            category != "핵심 연구 주제"
            or key in aliases
        )

        if length == 1:

            if count < 2 and not acronym:
                continue

        elif count == 1:

            if not (
                maximal[key] or recognized
            ):
                continue

        score = (
            count ** 0.8
            * (1 + 0.55 * (length - 1))
        )

        if maximal[key]:
            score += 1.0

        if recognized:
            score += 0.8

        if key in aliases:
            score += 1.0

        if length == 1:
            score *= 0.55

        purpose_hits = sum(
            bool(
                re.search(
                    SECTION_PATTERNS["연구 목적"],
                    record_map[i]["text"],
                    re.I
                )
            )
            for i in evidence[key]
        )

        if category in (
            "연구 소재",
            "핵심 연구 주제"
        ):
            score += min(purpose_hits, 2) * 1.5

        if category == "연구 시사점":
            score += 0.8

        candidates.append({
            "key": key,
            "display": aliases.get(
                key, originals[key]
            ),
            "count": count,
            "score": score,
            "category": category,
            "ids": sorted(evidence[key])
        })

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    unique = []

    for candidate in candidates:

        key = candidate["key"]
        duplicate = False

        for old in unique:

            previous = old["key"]

            nested = (
                " " + key + " "
                in " " + previous + " "
                or
                " " + previous + " "
                in " " + key + " "
            )

            shared = len(
                set(candidate["ids"])
                & set(old["ids"])
            )

            overlap = shared / max(
                1,
                min(
                    len(candidate["ids"]),
                    len(old["ids"])
                )
            )

            if nested and overlap >= 0.8:

                duplicate = True
                break

            alias_match = re.search(
                r"\(([A-Z0-9-]+)\)$",
                old["display"]
            )

            if (
                alias_match
                and key == alias_match.group(1).lower()
            ):

                duplicate = True
                break

        if not duplicate:
            unique.append(candidate)

    # 각 분류의 상위 후보를 우선 확보
    categories = [
        "연구 소재",
        "핵심 연구 주제",
        "연구 방법·분석기법",
        "실험 조건",
        "연구 시사점"
    ]

    selected = []

    for category in categories:

        group = [
            x for x in unique
            if x["category"] == category
        ]

        if group:
            selected.append(group[0])

    for item in unique:

        if len(selected) >= limit:
            break

        if item not in selected:
            selected.append(item)

    selected = selected[:limit]

    group_max = {}

    for item in selected:

        category = item["category"]

        group_max[category] = max(
            group_max.get(category, 0),
            item["score"]
        )

    rows = []

    for item in selected:

        relative = round(
            item["score"]
            / group_max[item["category"]]
            * 100,
            1
        )

        rows.append({
            "핵심 키워드": item["display"],
            "분류": item["category"],
            "출현 횟수": item["count"],
            "분류 내 중요도": relative
        })

    df = pd.DataFrame(
        rows,
        columns=[
            "핵심 키워드",
            "분류",
            "출현 횟수",
            "분류 내 중요도"
        ]
    )

    if not df.empty:

        order = {
            name: i
            for i, name in enumerate(categories)
        }

        df["_order"] = df["분류"].map(order)

        df = df.sort_values(
            ["_order", "분류 내 중요도"],
            ascending=[True, False]
        ).drop(columns="_order")

    return df, selected


def extract_sections(records):

    sections = {}

    for name, pattern in SECTION_PATTERNS.items():

        sections[name] = [
            record
            for record in records
            if re.search(
                pattern,
                record["text"],
                re.I
            )
        ]

    return sections


def extract_numbers(records):

    rows = []

    for record in records:

        text = record["text"]

        for match in NUMBER.finditer(text):

            value = match.group().strip()

            direction = "확인 필요"
            target = "확인 필요"
            baseline = "명시적 표현 미검출"

            # 수치 바로 앞의 변화 표현만 인식
            prefix = text[:match.start()]

            change = re.search(
                r"(?P<verb>increased|decreased|"
                r"improved|reduced|rose|fell)"
                r"\s+"
                r"(?:by\s+|to\s+)?$",
                prefix,
                re.I
            )

            if change:

                verb = change.group(
                    "verb"
                ).lower()

                direction = {
                    "increased": "증가",
                    "rose": "증가",
                    "decreased": "감소",
                    "reduced": "감소",
                    "fell": "감소",
                    "improved": "향상"
                }.get(verb, "확인 필요")

                before = prefix[
                    :change.start()
                ].strip()

                if before:

                    target = re.split(
                        r"[,;:]",
                        before
                    )[-1].strip()

            suffix = text[match.end():]

            comparison = re.match(
                r"\s*(?:compared with|"
                r"compared to|relative to|"
                r"versus|vs\.?)\s+"
                r"([^.;,]+)",
                suffix,
                re.I
            )

            if comparison:

                baseline = comparison.group(
                    1
                ).strip()

            result_type = (
                "결과 후보"
                if re.search(
                    SECTION_PATTERNS["연구 결과"],
                    text,
                    re.I
                )
                else "실험 조건·기타 수치"
            )

            rows.append({
                "수치 및 단위": value,
                "변화 방향 후보": direction,
                "연구 대상 후보": target,
                "비교 기준 후보": baseline,
                "분류": result_type,
                "문장 번호": record["id"],
                "PDF 페이지": record["page"],
                "원문 근거": text
            })

    return pd.DataFrame(
        rows,
        columns=[
            "수치 및 단위",
            "변화 방향 후보",
            "연구 대상 후보",
            "비교 기준 후보",
            "분류",
            "문장 번호",
            "PDF 페이지",
            "원문 근거"
        ]
    )


def location(record):

    output = (
        "본문 문장 "
        + str(record["id"])
    )

    if record["page"] != "-":

        output += (
            " | PDF "
            + str(record["page"])
            + "페이지"
        )

    return output


def csv_download(label, df, filename):

    st.download_button(
        label,
        df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv"
    )


st.sidebar.header("분석 설정")

limit = st.sidebar.slider(
    "추출할 키워드 최대 개수",
    5, 50, 25
)

st.sidebar.caption(
    "중복 제거 및 분류별 후보 확보를 적용합니다."
)

st.sidebar.info(
    "별도의 유료 AI API를 사용하지 않는 "
    "규칙 기반 분석 프로그램입니다."
)

mode = st.radio(
    "논문 입력 방식",
    ["본문 직접 입력", "PDF / TXT 업로드"],
    horizontal=True
)

pages = []

if mode == "본문 직접 입력":

    text = st.text_area(
        "논문 본문",
        height=350,
        placeholder="논문 본문을 입력해 주세요."
    )

    if text.strip():
        pages = [("-", text)]

else:

    uploaded = st.file_uploader(
        "논문 파일 업로드",
        type=["pdf", "txt"]
    )

    if uploaded is not None:

        try:

            if uploaded.name.lower().endswith(".pdf"):

                reader = PdfReader(uploaded)

                pages = [
                    (i + 1, page.extract_text() or "")
                    for i, page in enumerate(reader.pages)
                ]

                empty_pages = [
                    p for p, text in pages
                    if not text.strip()
                ]

                if empty_pages:

                    st.warning(
                        "텍스트 추출 불가 페이지: "
                        + ", ".join(
                            map(str, empty_pages)
                        )
                    )

            else:

                data = uploaded.getvalue()

                try:
                    text = data.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = data.decode("cp949")

                pages = [("-", text)]

            if any(
                text.strip() for _, text in pages
            ):

                st.success("논문을 불러왔습니다.")

                with st.expander(
                    "추출된 본문 미리보기"
                ):

                    st.text(
                        "\n".join(
                            text for _, text in pages
                        )[:15000]
                    )

            else:

                st.warning(
                    "텍스트를 추출하지 못했습니다. "
                    "이미지형 PDF는 지원하지 않습니다."
                )

        except Exception as e:

            pages = []
            st.error(f"파일 읽기 오류: {e}")


st.caption(
    "공개 가능한 논문만 입력하세요. "
    "미공개 연구자료 및 개인정보 입력에 주의하세요."
)

signature = hashlib.sha256(
    repr(
        (mode, pages, limit)
    ).encode("utf-8")
).hexdigest()

c1, c2 = st.columns(2)

with c1:

    analyze = st.button(
        "핵심 키워드 분석",
        type="primary",
        use_container_width=True
    )

with c2:

    if st.button(
        "분석 결과 초기화",
        use_container_width=True
    ):

        st.session_state.pop(
            "result", None
        )


if analyze:

    st.session_state.pop(
        "result", None
    )

    if not any(
        text.strip() for _, text in pages
    ):

        st.warning(
            "논문 본문을 입력해 주세요."
        )

    else:

        records = prepare_sentences(pages)

        with st.spinner("논문 본문 분석 중..."):

            df, selected = extract_keywords(
                records, limit
            )

            sections = extract_sections(records)
            numbers = extract_numbers(records)

        st.session_state["result"] = {
            "signature": signature,
            "records": records,
            "df": df,
            "selected": selected,
            "sections": sections,
            "numbers": numbers
        }


result = st.session_state.get("result")

if result and result["signature"] != signature:

    st.info(
        "입력 내용이 변경되었습니다. "
        "다시 분석해 주세요."
    )

    result = None


if result:

    df = result["df"]
    records = result["records"]
    selected = result["selected"]
    sections = result["sections"]
    numbers = result["numbers"]

    record_map = {
        record["id"]: record
        for record in records
    }

    st.divider()
    st.success("논문 본문 분석 완료")

    cols = st.columns(4)

    cols[0].metric(
        "분석 단어 수",
        sum(
            len(
                TOKEN.findall(r["text"])
            )
            for r in records
        )
    )

    cols[1].metric(
        "핵심 키워드", len(df)
    )

    cols[2].metric(
        "분석 문장 수", len(records)
    )

    cols[3].metric(
        "수치 추출 건수", len(numbers)
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "핵심 키워드",
        "원문 추출 근거",
        "초록 작성 지원",
        "정량적 연구정보",
        "통합 보고서"
    ])

    with tab1:

        st.subheader("분류별 핵심 키워드")

        categories = [
            "연구 소재",
            "핵심 연구 주제",
            "연구 방법·분석기법",
            "실험 조건",
            "연구 시사점"
        ]

        for category in categories:

            group = df[
                df["분류"] == category
            ]

            st.markdown("### " + category)

            if group.empty:

                st.caption(
                    "해당 분류의 후보가 없습니다."
                )

            else:

                st.dataframe(
                    group.drop(columns="분류"),
                    hide_index=True,
                    use_container_width=True
                )

        st.caption(
            "중요도는 각 분류 내 상대점수입니다. "
            "분류 간 직접 비교는 적절하지 않으며, "
            "정확도를 의미하지 않습니다."
        )

        csv_download(
            "전체 키워드 CSV 다운로드",
            df,
            "JBNU_Keywords.csv"
        )

    with tab2:

        st.subheader("키워드별 원문 근거")

        evidence_rows = []

        for item in selected:

            with st.expander(
                item["display"]
                + " | 근거 "
                + str(len(item["ids"]))
                + "건"
            ):

                for idx in item["ids"]:

                    record = record_map[idx]

                    st.caption(location(record))
                    st.write(record["text"])

                    evidence_rows.append({
                        "키워드": item["display"],
                        "분류": item["category"],
                        "문장 번호": idx,
                        "PDF 페이지": record["page"],
                        "원문 근거": record["text"]
                    })

        if evidence_rows:

            csv_download(
                "원문 근거 CSV 다운로드",
                pd.DataFrame(evidence_rows),
                "JBNU_Evidence.csv"
            )

    with tab3:

        st.subheader("초록 작성 참고자료")

        for name, items in sections.items():

            st.markdown("### " + name)

            if not items:

                st.caption(
                    "관련 문장을 자동으로 "
                    "찾지 못했습니다."
                )

            else:

                for record in items:

                    st.caption(location(record))
                    st.write(record["text"])

        st.warning(
            "원문에서 자동 분류한 후보 문장입니다. "
            "연구 목적, 실험 조건, 수치 및 결론을 "
            "반드시 원문과 대조해 주세요."
        )

    with tab4:

        st.subheader("정량적 연구정보 분석")

        if numbers.empty:

            st.caption(
                "지원하는 형식의 수치를 "
                "찾지 못했습니다."
            )

        else:

            st.dataframe(
                numbers,
                hide_index=True,
                use_container_width=True
            )

            for _, row in numbers.iterrows():

                with st.expander(
                    str(row["수치 및 단위"])
                    + " | 문장 "
                    + str(row["문장 번호"])
                ):

                    st.write(
                        "연구 대상 후보:",
                        row["연구 대상 후보"]
                    )

                    st.write(
                        "변화 방향 후보:",
                        row["변화 방향 후보"]
                    )

                    st.write(
                        "비교 기준 후보:",
                        row["비교 기준 후보"]
                    )

                    st.write(
                        "분류:",
                        row["분류"]
                    )

                    st.write(
                        "원문 근거:",
                        row["원문 근거"]
                    )

            csv_download(
                "정량적 연구정보 CSV 다운로드",
                numbers,
                "JBNU_Numerical_Results.csv"
            )

        st.warning(
            "변화 방향과 비교 기준은 자동 인식 "
            "후보입니다. 증가량과 최종값의 차이, "
            "부정 표현 및 통계적 유의성 등을 "
            "반드시 원문에서 확인해야 합니다."
        )

    with tab5:

        st.subheader("논문 분석 통합 보고서")

        report = [
            "JBNU Research Keyword Explorer 3.0",
            "논문 핵심정보 분석 보고서",
            "",
            "[핵심 키워드]"
        ]

        for category in categories:

            report.append("")
            report.append(category)

            group = df[
                df["분류"] == category
            ]

            for keyword in group["핵심 키워드"]:

                report.append("- " + keyword)

        for name, items in sections.items():

            report.append("")
            report.append("[" + name + "]")

            for record in items:

                report.append(
                    location(record)
                    + ": "
                    + record["text"]
                )

        report.append("")
        report.append("[정량적 연구정보]")

        for _, row in numbers.iterrows():

            report.append("")

            for key, value in row.items():

                report.append(
                    str(key) + ": " + str(value)
                )

        report.append("")
        report.append("[키워드별 원문 근거]")

        for item in selected:

            report.append("")
            report.append(item["display"])

            for idx in item["ids"]:

                record = record_map[idx]

                report.append(
                    location(record)
                    + ": "
                    + record["text"]
                )

        report.append("")
        report.append(
            "※ 자동 추출 결과이므로 "
            "초록 작성 전 원문 검증이 필요합니다."
        )

        report_text = "\n".join(report)

        st.text_area(
            "통합 분석 보고서",
            value=report_text,
            height=500,
            disabled=True
        )

        st.download_button(
            "통합 보고서 TXT 다운로드",
            report_text.encode("utf-8-sig"),
            file_name="JBNU_Research_Report.txt",
            mime="text/plain"
        )

st.divider()

st.caption(
    "JBNU Research Keyword Explorer 3.0 | "
    "전북대학교 논문 키워드 분석 시스템"
)
