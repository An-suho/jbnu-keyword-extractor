# JBNU Research Keyword Explorer v6.2.0

전북대학교 연구지원용 검증 프로그램. 기존 SDG 1~16 검색식 유지. 공식 Elsevier/Scopus 분류와 동일한 결과를 보장하지 않습니다.

## 업데이트 방법
기존 GitHub 저장소 최상위에 app.py, sdg_body.py, sdg_context.py, research_support.py, README.md를 업로드하여 교체/추가합니다. 기존 queries/, words.json, boolean_engine.py, requirements.txt, 이미지, 설정 파일은 그대로 둡니다.

## 변경 사항
- 핵심 연구 키워드 선택 및 실제 추출 원문·페이지·구역·문장 ID 확인, TXT 저장
- SDG 검색식/확장 검색 결과와 동일 표현 및 동일 문장 ID가 일치할 때 별도 표시
- 자체 학술 용어집, 문맥별 다의어 규칙, 범용 사전, 단어별 참고 뜻 적용
- 제한된 단복수 형태 통합, 원문 표기와 근거 유지, 같은 근거·등급·출처의 짧은 중복 표현 숨김 옵션
- 여러 PDF 페이지 가장자리의 반복 문구 제거, 일반 용어 및 통계 기호 감점

## 자료 출처 및 이용 조건
- SDG 검색식: 기존 프로그램에서 사용한 Elsevier 2025 Sustainable Development Goals (SDGs) Mapping, https://doi.org/10.17632/p52c7d3hfs.1 (기존 출처 표기 유지).
- 범용 영한 사전: jhseo1211/open-english-korean-dict, https://github.com/jhseo1211/open-english-korean-dict . 원본 words.json을 변경하지 않았습니다. 원본 프로젝트의 라이선스 및 저작권 고지 사항을 유지하고 배포 전 확인하세요. 이번 교체 파일에는 사전 원본을 재배포하지 않습니다.

## 한계 및 보안
사전 번역과 문맥 규칙은 참고용이며 정확한 학술 번역을 보장하지 않습니다. 단어별 참고 뜻은 구문 전체의 번역이 아닙니다. SDG 연계는 직접 일치 근거의 후보 표시이며 공식 분류나 기여 확정이 아닙니다. PDF 추출문은 원본 레이아웃과 다를 수 있으며 스캔 PDF OCR은 제공하지 않습니다. 반복 머리글 제거 및 단복수 통합은 제한된 규칙입니다. 외부 번역 API를 사용하지 않지만 Streamlit 클라우드 서버에서 논문을 처리하므로 공개 가능한 자료만 입력하세요.
