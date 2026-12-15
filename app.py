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

st.title("JBNU Research Keyword Explorer 2.0")
st.subheader("전북대학교 논문 핵심 키워드 자동 추출 시스템")

st.info(
    "논문 본문에서 핵심 연구 키워드, 분석기법, "
    "정량적 연구성과 및 초록 작성 참고자료를 추출합니다."
)

STOP_WORDS = set(ENGLISH_STOP_WORDS) | set("""
study studies research paper article
figure figures table tables shown using used
however therefore also et al obtained
present previous respectively different
results result findings demonstrated
suggest suggest evidence compared
reference sample samples potential
applications contribute increased
decreased increasing decreasing
investigate investigated evaluated
characterized synthesized prepared
measured achieved improved revealed
aim aimed objective purpose
was were is are been being
based conducted performed
may might could would
high low higher lower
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

METHOD_PATTERN = (
    r"\b(?:method|technique|microscopy|"
    r"diffraction|chromatography|spectroscopy|"
    r"simulation|regression|survey|interview|"
    r"sequencing|assay|experiment|"
    r"modeling|modelling|measurement)\b"
    r"|분석법|측정법|합성법|실험법|"
    r"현미경|회절|분광|설문|인터뷰"
)

SECTION_PATTERNS = {
    "연구 목적": (
        r"\b(?:aim|aimed|objective|purpose|"
        r"seek|investigate|examines|examined)\b"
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

NUMBER_PATTERN = re.compile(
    r"(?<!\w)[+-]?\d+(?:[.,]\d+)*\s*"
    r"(?:%|℃|°C|°F|K\b|nm\b|μm\b|µm\b|"
    r"mm\b|cm\b|kg\b|mg\b|g\b|"
    r"mL\b|L\b|MPa\b|GPa\b|kPa\b|"
    r"mV\b|V\b|mA\b|A\b|"
    r"eV\b|Hz\b|kHz\b|MHz\b|"
    r"rpm\b|ppm\b|ppb\b|"
    r"hours?\b|minutes?\b|seconds?\b|"
    r"days?\b|years?\b|"
    r"fold\b|배|명|건|개|시간|일|년)"
    r"|(?<!\w)[pP]\s*[<≤=]\s*0?\.\d+"
    r"|\b(?:n|N)\s*=\s*\d+"
    r"|\b(?:R²|R2|r)\s*=\s*[+-]?\d+(?:\.\d+)?",
    re.IGNORECASE
)

TOKEN_PATTERN = re.compile(
    r"[A-Za-z][A-Za-z0-9]*"
    r"(?:[-–][A-Za-z0-9]+)*"
    r"|[가-힣]{2,}"
)


def clean_text(text):

    text = re.split(
        r"(?im)^\s*(?:\d+\.?\s*)?"
        r"(?:references|bibliography|참고문헌)"
        r"\s*:?\s*$",
        text,
        maxsplit=1
    )[0]

    text = text.replace("\u00ad", "")

    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):

    return [
        s.strip()
        for s in re.split(
            r"(?<=[.!?。])\s+",
            text
        )
        if s.strip()
    ]


def tokenize(text):

    return TOKEN_PATTERN.findall(text)


def valid_word(word):

    lower = word.lower()

    return (
        len(word) >= 2
        and lower not in STOP_WORDS
        and not lower.isdigit()
    )


def get_abbreviations(sentences):

    abbreviations = {}

    for sentence in sentences:

        pattern = (
            r"\b([A-Za-z][A-Za-z0-9-]*"
            r"(?:\s+[A-Za-z][A-Za-z0-9-]*){0,5})"
            r"\s*\(([A-Z][A-Z0-9-]{1,9})\)"
        )

        for match in re.finditer(pattern, sentence):

            words = match.group(1).split()
            short = match.group(2)

            for size in range(1, len(words) + 1):

                phrase_words = words[-size:]

                initials = "".join(
                    w[0].upper()
                    for word in phrase_words
                    for w in word.split("-")
                    if w
                )

                if initials == short:

                    phrase = " ".join(phrase_words)

                    abbreviations[phrase.lower()] = (
                        phrase + " (" + short + ")"
                    )

                    break

    return abbreviations


def extract_keywords(sentences, limit):

    counts = Counter()
    evidence = defaultdict(set)
    original = {}
    maximal = Counter()

    abbreviations = get_abbreviations(sentences)

    for idx, sentence in enumerate(sentences):

        chunks = re.split(
            r"[,;:!?()./\[\]\n]",
            sentence
        )

        for chunk in chunks:

            runs = []
            current = []

            for word in tokenize(chunk):

                if valid_word(word):
                    current.append(word)

                else:

                    if current:
                        runs.append(current)

                    current = []

            if current:
                runs.append(current)

            for run in runs:

                if 1 <= len(run) <= 4:

                    maximal[
                        " ".join(run).lower()
                    ] += 1

                for n in range(
                    1, min(4, len(run)) + 1
                ):

                    for i in range(len(run) - n + 1):

                        phrase = run[i:i+n]
                        display = " ".join(phrase)
                        key = display.lower()

                        if n == 1 and key in GENERIC:
                            continue

                        if not re.search(
                            r"(?<!\w)"
                            + re.escape(display)
                            + r"(?!\w)",
                            sentence,
                            re.IGNORECASE
                        ):
                            continue

                        counts[key] += 1
                        evidence[key].add(idx)

                        if key not in original:
                            original[key] = display

    candidates = []

    for key, count in counts.items():

        words = key.split()
        length = len(words)

        is_method = bool(
            re.search(
                METHOD_PATTERN,
                key,
                re.IGNORECASE
            )
        )

        is_abbreviation = key in abbreviations

        is_acronym = bool(
            re.fullmatch(
                r"[A-Z][A-Z0-9-]{1,9}",
                original[key]
            )
        )

        if length == 1:

            if (
                count < 2
                and not is_acronym
                and not is_abbreviation
                and not is_method
            ):
                continue

            if key in GENERIC:
                continue

        if length > 1 and count == 1:

            if not (
                maximal[key]
                or is_method
                or is_abbreviation
            ):
                continue

        score = (
            count ** 0.65
            * (1 + 0.65 * (length - 1))
        )

        if maximal[key]:
            score += 1.2

        if is_method and length > 1:
            score += 1.5

        if is_abbreviation:
            score += 3.0

        if is_acronym:
            score += 1.0

        if length == 1:
            score *= 0.65

        candidates.append({
            "key": key,
            "display": abbreviations.get(
                key, original[key]
            ),
            "count": count,
            "score": score,
            "method": is_method,
            "abbreviation": is_abbreviation,
            "ids": sorted(evidence[key])
        })

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    selected = []

    for candidate in candidates:

        key = candidate["key"]
        duplicate = False

        for previous in selected:

            old = previous["key"]

            nested = (
                " " + key + " " in " " + old + " "
                or
                " " + old + " " in " " + key + " "
            )

            common = set(candidate["ids"]) & set(
                previous["ids"]
            )

            overlap = len(common) / max(
                1,
                min(
                    len(candidate["ids"]),
                    len(previous["ids"])
                )
            )

            if nested and overlap >= 0.8:
                duplicate = True
                break

            if (
                previous["abbreviation"]
                and key == previous["display"]
                .split("(")[-1]
                .strip(")")
                .lower()
            ):
                duplicate = True
                break

        if not duplicate:
            selected.append(candidate)

        if len(selected) >= limit:
            break

    if not selected:

        return pd.DataFrame(columns=[
            "핵심 키워드",
            "출현 횟수",
            "상대 중요도",
            "분류"
        ]), []

    max_score = max(
        item["score"]
        for item in selected
    )

    rows = []

    for item in selected:

        rows.append({
            "핵심 키워드": item["display"],
            "출현 횟수": item["count"],
            "상대 중요도": round(
                item["score"] / max_score * 100,
                1
            ),
            "분류": (
                "연구 방법·분석기법"
                if item["method"]
                else "핵심 연구용어"
            )
        })

    return pd.DataFrame(rows), selected


def extract_sections(sentences):

    sections = {}

    for name, pattern in SECTION_PATTERNS.items():

        sections[name] = [
            (idx + 1, sentence)
            for idx, sentence in enumerate(sentences)
            if re.search(
                pattern,
                sentence,
                re.IGNORECASE
            )
        ]

    return sections


def extract_numbers(sentences):

    rows = []

    for idx, sentence in enumerate(sentences):

        for match in NUMBER_PATTERN.finditer(sentence):

            rows.append({
                "수치 및 단위": match.group().strip(),
                "문장 번호": idx + 1,
                "분류": (
                    "결과 후보"
                    if re.search(
                        SECTION_PATTERNS["연구 결과"],
                        sentence,
                        re.IGNORECASE
                    )
                    else "실험 조건·기타 수치"
                ),
                "원문 근거": sentence
            })

    return pd.DataFrame(
        rows,
        columns=[
            "수치 및 단위",
            "문장 번호",
            "분류",
            "원문 근거"
        ]
    )


st.sidebar.header("분석 설정")

limit = st.sidebar.slider(
    "추출할 키워드 최대 개수",
    5, 30, 15
)

st.sidebar.caption(
    "중복 제거 후 실제 추출 개수는 "
    "설정값보다 적을 수 있습니다."
)

mode = st.radio(
    "논문 입력 방식",
    ["본문 직접 입력", "PDF / TXT 업로드"],
    horizontal=True
)

text = ""

if mode == "본문 직접 입력":

    text = st.text_area(
        "논문 본문",
        height=350,
        placeholder="논문 본문을 입력해 주세요."
    )

else:

    uploaded = st.file_uploader(
        "논문 파일 업로드",
        type=["pdf", "txt"]
    )

    if uploaded is not None:

        try:

            if uploaded.name.lower().endswith(".pdf"):

                reader = PdfReader(uploaded)

                text = "\n".join(
                    page.extract_text() or ""
                    for page in reader.pages
                )

            else:

                data = uploaded.getvalue()

                try:
                    text = data.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = data.decode("cp949")

            if text.strip():

                st.success("논문을 불러왔습니다.")

                with st.expander("추출된 본문 확인"):
                    st.text(text[:15000])

            else:

                st.warning(
                    "텍스트를 추출하지 못했습니다. "
                    "이미지형 PDF는 지원하지 않습니다."
                )

        except Exception as e:

            st.error(f"파일 읽기 오류: {e}")


st.caption(
    "공개 가능한 논문만 입력하세요. "
    "미공개 연구자료 및 개인정보 입력에 주의하세요."
)

signature = hashlib.sha256(
    (text + str(limit)).encode("utf-8")
).hexdigest()

col_a, col_b = st.columns(2)

with col_a:

    analyze = st.button(
        "핵심 키워드 분석",
        type="primary"
    )

with col_b:

    if st.button("분석 결과 초기화"):
        st.session_state.pop("result", None)


if analyze:

    st.session_state.pop("result", None)

    if not text.strip():

        st.warning("논문 본문을 입력해 주세요.")

    else:

        processed = clean_text(text)
        sentences = split_sentences(processed)

        with st.spinner("논문 본문 분석 중..."):

            df, selected = extract_keywords(
                sentences, limit
            )

            sections = extract_sections(sentences)
            numbers = extract_numbers(sentences)

        st.session_state["result"] = {
            "signature": signature,
            "text": processed,
            "sentences": sentences,
            "df": df,
            "selected": selected,
            "sections": sections,
            "numbers": numbers
        }


result = st.session_state.get("result")

if result and result["signature"] != signature:

    st.info(
        "입력 내용 또는 분석 설정이 변경되었습니다. "
        "다시 분석해 주세요."
    )

    result = None


if result:

    df = result["df"]
    selected = result["selected"]
    sentences = result["sentences"]
    sections = result["sections"]
    numbers = result["numbers"]

    st.divider()

    st.success("논문 본문 분석 완료")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "분석 단어 수",
        len(tokenize(result["text"]))
    )

    c2.metric(
        "핵심 키워드",
        len(df)
    )

    c3.metric(
        "분석 문장 수",
        len(sentences)
    )

    c4.metric(
        "수치 추출 건수",
        len(numbers)
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "핵심 키워드",
        "원문 추출 근거",
        "초록 작성 지원",
        "정량적 연구정보"
    ])

    with tab1:

        st.subheader("핵심 연구 키워드")

        if df.empty:

            st.warning(
                "추출된 키워드가 없습니다."
            )

        else:

            st.dataframe(
                df,
                hide_index=True,
                use_container_width=True
            )

            st.subheader("키워드 상대 중요도")

            for _, row in df.iterrows():

                st.write(
                    row["핵심 키워드"]
                    + "  |  "
                    + str(row["상대 중요도"])
                    + "점"
                )

                st.progress(
                    min(
                        float(row["상대 중요도"]) / 100,
                        1.0
                    )
                )

            st.subheader("연구 방법 및 분석기법 후보")

            methods = df[
                df["분류"] == "연구 방법·분석기법"
            ]

            if not methods.empty:

                st.dataframe(
                    methods,
                    hide_index=True,
                    use_container_width=True
                )

            else:

                st.caption(
                    "관련 전문용어를 찾지 못했습니다."
                )

        st.caption(
            "상대 중요도는 출현 빈도, 구문 길이, "
            "약어 및 분석기법 가중치를 반영한 "
            "휴리스틱 점수이며 정확도가 아닙니다."
        )

        st.download_button(
            "핵심 키워드 CSV 다운로드",
            df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="JBNU_Keywords.csv",
            mime="text/csv"
        )

    with tab2:

        st.subheader("키워드별 원문 근거")

        st.caption(
            "키워드를 클릭하면 해당 키워드가 "
            "포함된 원문 문장을 확인할 수 있습니다."
        )

        evidence_rows = []

        for item in selected:

            with st.expander(
                item["display"]
                + " | 근거 문장 "
                + str(len(item["ids"]))
                + "개"
            ):

                for idx in item["ids"]:

                    st.caption(
                        "본문 문장 " + str(idx + 1)
                    )

                    st.text(sentences[idx])

                    evidence_rows.append({
                        "키워드": item["display"],
                        "문장 번호": idx + 1,
                        "원문 근거": sentences[idx]
                    })

        if evidence_rows:

            evidence_df = pd.DataFrame(evidence_rows)

            st.download_button(
                "원문 근거 CSV 다운로드",
                evidence_df.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="JBNU_Evidence.csv",
                mime="text/csv"
            )

    with tab3:

        st.subheader("초록 작성 참고자료")

        st.info(
            "연구 목적, 방법, 결과, 결론에 해당할 "
            "가능성이 있는 원문 문장을 제공합니다."
        )

        report = []

        for name, items in sections.items():

            st.markdown("### " + name)

            report.append("[" + name + "]")

            if items:

                for idx, sentence in items:

                    st.caption(
                        "본문 문장 " + str(idx)
                    )

                    st.text(sentence)

                    report.append(
                        str(idx) + ". " + sentence
                    )

            else:

                st.caption(
                    "관련 문장을 자동으로 "
                    "찾지 못했습니다."
                )

            report.append("")

        st.warning(
            "분류 결과는 자동 추출 후보입니다. "
            "초록 작성 전 원문과 대조하고 "
            "연구 내용, 비교 기준, 수치 및 단위를 "
            "반드시 검증해 주세요."
        )

        st.download_button(
            "초록 작성 참고자료 다운로드",
            "\n".join(report).encode("utf-8-sig"),
            file_name="JBNU_Abstract_Guide.txt",
            mime="text/plain"
        )

    with tab4:

        st.subheader("정량적 연구정보 추출")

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

                    st.caption(row["분류"])
                    st.text(row["원문 근거"])

            st.download_button(
                "정량적 연구정보 CSV 다운로드",
                numbers.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="JBNU_Numerical_Results.csv",
                mime="text/csv"
            )

        st.warning(
            "수치에는 연구성과 외에도 실험 조건, "
            "표본 크기 등이 포함될 수 있습니다. "
            "수치만으로 연구성과를 판단하지 마세요."
        )

st.divider()

st.caption(
    "JBNU Research Keyword Explorer 2.0 | "
    "전북대학교 논문 키워드 분석 시스템"
)
