import streamlit as st
import pandas as pd
import re
from collections import Counter
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(
    page_title="JBNU Research Keyword Explorer",
    page_icon="🔍",
    layout="wide"
)

st.markdown("""
<style>
.stButton > button {
    background-color: #174734;
    color: white;
    width: 100%;
    border-radius: 8px;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

st.title("JBNU Research Keyword Explorer")
st.subheader("전북대학교 논문 핵심 키워드 자동 추출 시스템")

st.info(
    "논문 본문을 분석하여 핵심 키워드와 "
    "초록 작성에 참고할 수 있는 원문 근거를 제공합니다."
)

STOP_WORDS = set(ENGLISH_STOP_WORDS) | set("""
study studies research paper article results
result figure table shown using used based
however therefore also et al obtained
present previous different respectively
method methods analysis experimental
연구 논문 결과 분석 방법 사용 이용
대한 위한 통해 따른 또한 경우 있다
있으며 하였다 한다 이러한 것으로
것이다 나타났다 관련 수행 확인
""".split())

def clean_text(text):
    text = re.split(
        r"(?im)^\s*(?:\d+\.?\s*)?"
        r"(?:references|bibliography|참고문헌)\s*$",
        text,
        maxsplit=1
    )[0]
    text = re.sub(r"-\s*\n\s*", "", text)
    return re.sub(r"\s+", " ", text).strip()

def split_sentences(text):
    return [
        s.strip()
        for s in re.split(
            r"(?<=[.!?。])\s+",
            text
        )
        if len(s.strip()) > 20
    ]

def tokenize(text):
    return re.findall(
        r"[A-Za-z][A-Za-z0-9-]*|[가-힣]{2,}",
        text.lower()
    )

def valid_word(word):
    return (
        len(word) >= 2
        and word not in STOP_WORDS
    )

def extract_keywords(text, limit):
    sentences = split_sentences(text)
    if not sentences:
        sentences = [text]

    counts = Counter()

    for sentence in sentences:
        words = tokenize(sentence)

        for n in (1, 2, 3):
            for i in range(len(words) - n + 1):
                phrase = words[i:i+n]

                if all(valid_word(w) for w in phrase):
                    counts[" ".join(phrase)] += 1

    ranked = []

    for keyword, count in counts.items():
        length = len(keyword.split())

        if length > 1 and count < 2:
            continue

        score = count * (1 + 0.5 * (length - 1))
        ranked.append((keyword, count, score))

    ranked.sort(
        key=lambda x: (x[2], len(x[0])),
        reverse=True
    )

    ranked = ranked[:limit]

    if not ranked:
        return pd.DataFrame(
            columns=["키워드", "출현 횟수", "상대 중요도"]
        )

    max_score = ranked[0][2]

    return pd.DataFrame([
        {
            "키워드": keyword,
            "출현 횟수": count,
            "상대 중요도": round(
                score / max_score * 100, 1
            )
        }
        for keyword, count, score in ranked
    ])

def find_evidence(text, keyword):
    pattern = (
        r"(?<!\w)"
        + re.escape(keyword)
        + r"(?!\w)"
    )

    return [
        sentence
        for sentence in split_sentences(text)
        if re.search(
            pattern,
            sentence,
            re.IGNORECASE
        )
    ]

def extract_sections(text):
    patterns = {
        "연구 목적": (
            r"\b(aim|objective|purpose|investigate|"
            r"aimed|aims)\b|연구 목적|목표|규명"
        ),
        "연구 방법": (
            r"\b(method|methods|prepared|"
            r"synthesized|measured|experiment|"
            r"fabricated|characterized)\b"
            r"|실험|측정|합성|제조|분석"
        ),
        "연구 결과": (
            r"\b(results|revealed|demonstrated|"
            r"increased|decreased|achieved|"
            r"improved|concluded)\b"
            r"|결과|증가|감소|향상|확인되었다"
        )
    }

    sections = {}

    for name, pattern in patterns.items():
        sections[name] = [
            sentence
            for sentence in split_sentences(text)
            if re.search(
                pattern,
                sentence,
                re.IGNORECASE
            )
        ][:5]

    return sections

st.sidebar.header("분석 설정")

limit = st.sidebar.slider(
    "추출할 키워드 개수",
    min_value=5,
    max_value=30,
    value=15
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
                text = uploaded.read().decode(
                    "utf-8-sig",
                    errors="replace"
                )

            st.success("파일을 불러왔습니다.")

            if not text.strip():
                st.warning(
                    "텍스트 추출이 불가능합니다. "
                    "스캔 PDF인지 확인해 주세요."
                )

            with st.expander("추출된 본문 확인"):
                st.text(text[:10000])

        except Exception as e:
            st.error(f"파일 읽기 오류: {e}")

st.caption(
    "공개 가능한 논문만 입력해 주세요. "
    "미공개 연구자료 및 개인정보 입력에 주의하세요."
)

if st.button("핵심 키워드 분석", type="primary"):

    if not text.strip():
        st.warning("논문 본문을 입력해 주세요.")

    else:
        processed = clean_text(text)

        with st.spinner("논문 본문 분석 중..."):
            df = extract_keywords(processed, limit)
            sections = extract_sections(processed)

        st.session_state["result"] = {
            "text": processed,
            "df": df,
            "sections": sections
        }

if "result" in st.session_state:

    result = st.session_state["result"]
    df = result["df"]
    processed = result["text"]
    sections = result["sections"]

    st.divider()
    st.success("최근 분석 결과")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "분석 단어 수",
        len(tokenize(processed))
    )

    col2.metric(
        "추출 키워드",
        len(df)
    )

    col3.metric(
        "분석 문장 수",
        len(split_sentences(processed))
    )

    tab1, tab2, tab3 = st.tabs([
        "핵심 키워드",
        "원문 추출 근거",
        "초록 작성 지원"
    ])

    with tab1:
        st.subheader("핵심 키워드 추출 결과")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        if not df.empty:
            st.bar_chart(
                df.set_index("키워드")["상대 중요도"]
            )

        st.caption(
            "상대 중요도는 출현 빈도와 구문 길이를 "
            "기반으로 계산한 점수이며 정확도가 아닙니다."
        )

        st.download_button(
            "분석 결과 CSV 다운로드",
            df.to_csv(index=False).encode("utf-8-sig"),
            file_name="JBNU_Keywords.csv",
            mime="text/csv"
        )

    with tab2:
        st.subheader("키워드별 원문 추출 근거")

        for keyword in df["키워드"]:
            with st.expander(keyword):
                evidence = find_evidence(
                    processed, keyword
                )

                if evidence:
                    for sentence in evidence[:5]:
                        st.write(sentence)
                else:
                    st.write("근거 문장을 찾지 못했습니다.")

    with tab3:
        st.subheader("초록 작성 참고자료")

        for name, sentences in sections.items():
            st.markdown(f"### {name}")

            if sentences:
                for sentence in sentences:
                    st.write("- " + sentence)
            else:
                st.caption(
                    "관련 문장을 자동으로 찾지 못했습니다."
                )

        st.warning(
            "자동 추출된 후보 문장입니다. "
            "초록 작성 전 반드시 원문과 대조하고 "
            "수치 및 연구 내용을 검증해 주세요."
        )

st.divider()
st.caption(
    "JBNU Research Keyword Explorer | "
    "전북대학교 논문 키워드 분석 시스템"
)
