# 02 선행연구와 관련 자료 (Robot Demonstration Videos Should Include Transparency Disclosures, arXiv:2611.18982)

## 1. 계보

이 논문은 로봇 학습 계보가 아니라 오정보 개입 연구와 과학 소통 연구의 방법을 로봇 시연 영상에 옮긴 것입니다.

| 줄기 | 대표 연구 (논문 참고문헌 번호) | 이 논문이 가져온 것 |
|---|---|---|
| 오정보 정정과 경고 표시 | Clayton et al. 2020 경고·사실 확인 태그 [8], Pennycook et al. 2021 정확성 환기 [35], Ecker et al. 2022 개관 [10], Porter & Wood 2024 정정의 역효과 [36] | "사실 정보 제시"형 개입 설계, 역효과가 드물다는 반론 근거(§4.2.1) |
| 예방 접종(inoculation) | van der Linden et al. 2017 [40], Maertens et al. 2021 장기 효과 [29], Kozyreva et al. 2024 개입 도구 상자 [25] | 지속 효과가 반복 노출 없이 줄어든다는 해석(§3.6) |
| 여러 나라 비교 실험 | Arechar et al. 2023 16개국 [1], Guess et al. 2020 미국·인도 미디어 리터러시 [18], Spampatti et al. 2024 12개국 [39] | 여러 나라 패널 표본 설계 |
| 판별(discernment) 측정 | Guay et al. 2023 [17] | 참 자료와 거짓 자료 판단을 함께 보는 차이의 차이 해석 |
| 사람의 딥페이크 판별 | Groh et al. 2022 PNAS [15], Groh et al. 2024 [16], Fosco et al. 2022 [13] | 사람이 합성 영상을 얼마나 가르는지에 대한 기준 |
| 위키 설문·쌍대 비교 | Salganik & Levy 2015 [37], Bradley & Terry 1952 [5], Davidson 1970 [9], Halpern et al. 2023 [19] | 전문가 설문의 설계와 점수 모형 |
| 로봇 시연 영상 비평 기사 | Ackerman 2024 IEEE Spectrum [11], Heater 2024 TechCrunch [6], O'Donnell 2024 MIT Technology Review [22] | 원격 조종을 밝히지 않은 영상 사례 |

## 2. 가까운 대안과 구성 요소별 출처

### 2.1 분석 방법

- **신호 탐지로 판별 나누기:** 거짓 뉴스 판별 연구에는 정확도 대신 민감도 d′와 응답 기준 c를 따로 보는 방식이 있습니다(Batailler, Brannon, Teas, Gawronski 2022, *Perspectives on Psychological Science* 17(1)). 이 논문은 인용하지 않았고, 차이의 차이 계수(T × I)로 대신합니다. 같은 값을 d′와 c로 다시 나눈 결과는 `03` §5에 있습니다.
- **표준오차의 군집 단위:** 처치가 참가자 단위로 배정되면 참가자 단위 군집이 설계에 맞는 기본값이라는 논의(Abadie, Athey, Imbens, Wooldridge 2023, *Quarterly Journal of Economics*), 군집이 적을 때의 보정(Cameron, Gelbach, Miller 2008 wild cluster bootstrap), 두 방향 군집(Cameron, Gelbach, Miller 2011)이 있습니다. 논문은 영상 단위로 군집하고 이 문헌을 인용하지 않습니다. 이 설정의 toy는 `03` §6에 있습니다.
- **위키 설문 식 (3):** 식 (3)의 항(동의 확률, 넘김(pass) 확률, "대화 중심으로부터의 거리", 표 수가 적은 항목을 앞세우는 1 + 2^(3 - N/5))은 쌍대 비교가 아니라 동의·비동의·넘김 투표를 쓰는 Polis식 의견 라우팅에서 쓰는 요소와 같은 종류입니다. Polis 문서는 예측력, 합의 가능성, 새로움, 넘김 빈도로 다음 의견을 고른다고 설명합니다(https://compdemocracy.org/comment-routing/, 2026-12-23 확인). 논문이 쓴 쌍대 비교 설문에서 이 항들을 어떻게 정의했는지는 본문에 없습니다(`03` K8).

### 2.2 기존 공개 기준과의 비교 (확인 2026-12-23)

논문 §4.2.2는 딥페이크·AI 생성물 공개 기준이 원격 조종을 다루지 못한다고 주장하지만, 비교할 구체적 기준은 이름을 들지 않습니다. 실험한 6개국 중 프랑스(EU)와 중국에는 시행 중인 AI 생성물 표시 규정이 있습니다.

| 기준 | 대상 | 표시 내용 | 원격 조종 | 출처 |
|---|---|---|---|---|
| EU AI Act 제50조 (2026-08-02부터 적용) | AI로 생성·변형한 이미지·음성·영상(딥페이크) 등 | 생성·변형 사실 공개, 기계 판독 표시 | 다루지 않음 | 유럽연합 집행위원회 안내 https://digital-strategy.ec.europa.eu/en/policies/guidelines-ai-transparency-obligations |
| 중국 「AI 생성 합성 콘텐츠 표시 방법」과 국가 표준 GB 45438-2025 (2025-09-01 시행) | AI로 생성·합성한 글·이미지·음성·영상·가상 장면 | 눈에 보이는 명시 표시와 파일 메타데이터의 암묵 표시 | 다루지 않음 | https://www.dataguidance.com/news/china-ai-generated-content-identification-measures, https://www.loeb.com/en/insights/publications/2025/03/chinas-ai-labeling-measures-and-mandatory-national-standards-take-effect-september-1 |
| ICRA 2019 영상 제출 안내 | 학회 영상 | 영상 재생 속도를 분명히 표시 | 다루지 않음 | https://ewh.ieee.org/soc/ras/conf/fullysponsored/icra/ICRA2019/www.icra2019.org/contribute/call-video-submissions.html |
| 이 논문의 최소 기준 (§4.2.3) | 로봇 시연 영상 | CGI 포함 여부, 원격 조종 포함 여부. 영상 모서리 지속 태그 또는 설명 첫 줄 | 다룸 | paper.txt 473–479 |

- 위 규정은 AI 생성물이 대상이라, 이 논문의 CGI 자극처럼 image-to-video 모델로 만든 로봇 영상은 규정 정의에 따라 대상이 될 수 있습니다. 전통적인 3D 렌더링 CGI와 원격 조종은 어느 규정에도 들어 있지 않습니다. 논문 §4.2.2의 셋째 이유(원격 조종은 픽셀 생성 여부로 잡히지 않음)와 맞습니다.
- 배속 표시는 학회 안내에 이미 있던 항목입니다. 논문이 "최근 생긴 관행"이라고 적은 배속 표시(paper.txt 95–99)는 적어도 2019년 ICRA 영상 안내에 있었습니다.
- 전문가 위키 설문의 아이디어 82개 중 기준에 넣은 것은 둘입니다. 논문 §4.2.2가 든 다른 위험(조종자 잘라 내기, 성공 시행만 고르기)과 배속·편집 표시는 제안 기준에 없습니다.

## 4. 자료와 코드 (확인 2026-12-23)

| 자료 | 위치 | 비고 |
|---|---|---|
| arXiv | https://arxiv.org/abs/2611.18982 | v1 2026-11-13, v2 2026-11-24, CC BY 4.0 |
| NeurIPS 2026 포스터 | https://neurips.cc/virtual/2026/poster/140054 | 제목·저자가 arXiv와 같음 |
| OpenReview | https://openreview.net/forum?id=XJkRFttnNg | 이 분석에서 심사 내용은 읽지 않음 |
| 자극 영상 | 표 S.2 주석의 OSF 링크(paper.txt 1175) | 논문은 "영상 파일 링크"라고만 적음. 파일 목록과 크기는 2026-12-23 기준 확인하지 못했습니다. 영상은 받지 않았습니다 |
| 사전 등록 | AsPredicted #192471, #237456 | 등록 문서 링크는 논문에 없고, 내용은 2026-12-23 기준 확인하지 못했습니다 |
| 응답 자료·분석 코드 | 논문에 없음 | GitHub·OSF·Dataverse 링크가 논문과 초록, 포스터 페이지에 없습니다. 그래서 논문 ↔ 코드 대조 대신 `04_claim_verification.md`(C1–C20)를 씁니다 |
