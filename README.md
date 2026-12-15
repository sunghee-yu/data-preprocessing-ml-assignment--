# 전처리 & 머신러닝 통합 개인과제 - 유성희

전자상거래 고객 구매 데이터를 정제하고(Part 1), 구매 고객의 특성을 분석·시각화한 뒤(Part 2), 구매 가능성이 높은 고객을 예측하는 분류 모델을 만든(Part 3) 개인과제입니다.

## 폴더 구조

```
data-preprocessing-ml-assignment--/
│
├── README.md
│
├── data/
│   └── 전자상거래_고객_구매_데이터.csv
│
├── Part1_데이터전처리.ipynb
├── Part2_EDA및시각화.ipynb
└── Part3_머신러닝모델링.ipynb
```

## Part별 내용

### Part 1. 데이터 전처리 (고객 데이터 품질 개선)
- 원본 데이터 품질 진단: 잘못된 자료형, 범주형 표기 불일치, 결측치, CustomerID 중복, 이상치 확인
- 정제: 수치형·날짜형 변환, 표기 통일, 중복 제거, 결측치 대체(수치형은 중앙값, 범주형은 Unknown), IQR 기준 이상치 경계값 대체
- 파생변수: AgeGroup(연령대), PurchaseGrade(총구매금액 사분위 등급) 등

### Part 2. EDA 및 시각화 (구매 고객 특성 분석)
- 전체 1,500명 중 733명 구매, 구매율 약 48.9%
- 회원등급이 높을수록, 선호 카테고리가 Electronics일수록 평균 총구매금액이 높음
- 방문횟수가 많을수록 총구매금액과 구매 비율이 높음 (1회당 구매금액과는 관계 약함)
- EDA 결과를 바탕으로 모델링 Feature 후보와 제외 후보 정리

### Part 3. 머신러닝 모델링 (구매 가능 고객 예측)
- 문제 정의: 구매 여부(PurchaseStatus)를 예측하는 이진 분류
- 전처리: 수치형은 중앙값 대체 + StandardScaler, 범주형은 최빈값 대체 + One-Hot Encoding
- 모델: Logistic Regression (학습 70% / 검증 30%, stratify로 클래스 비율 유지)
- 검증 성능: Accuracy 0.717, Precision 0.715, Recall 0.701, F1-score 0.708
- 규제 강도 C를 0.05로 낮춘 모델과 비교한 결과, 기본 모델(C=1)을 최종 선택

## 실행 환경
- Google Colab
- Python, pandas, matplotlib, seaborn, scikit-learn
