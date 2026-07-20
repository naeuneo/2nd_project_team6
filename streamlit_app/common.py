"""Shared v2-only data, model, explanation, and UI helpers."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_raw_data as _load_raw_data
from src.explain_v2 import EnsemblePermutationExplainer
from src.paths import ARTIFACT_DIR, V2_SHAP_DIR
from src.predict_v2 import load_v2_artifact as _load_v2_artifact
from src.predict_v2 import load_v2_metadata as _load_v2_metadata


FEATURE_LABELS = {
    "CreditScore": "신용점수",
    "Geography": "지역",
    "Gender": "성별",
    "Age": "연령",
    "Tenure": "거래기간",
    "Balance": "계좌잔액",
    "NumOfProducts": "이용상품 수",
    "HasCrCard": "신용카드 보유",
    "IsActiveMember": "활성회원 여부",
    "EstimatedSalary": "추정연봉",
}

MODEL_NAME = "v2 · CatBoost + LightGBM + XGBoost 동일가중 앙상블"
POLICY_NAME = "이탈 누락 비용을 3배로 본 관리 정책"


@st.cache_resource
def get_v2_artifact():
    return _load_v2_artifact()


@st.cache_data
def get_v2_metadata() -> dict:
    return _load_v2_metadata()


@st.cache_data
def get_raw_data() -> pd.DataFrame:
    return _load_raw_data()


@st.cache_data
def get_test_metrics() -> pd.Series:
    frame = pd.read_csv(ARTIFACT_DIR / "v2_comparison" / "metrics_comparison.csv")
    return frame[frame["모델"].str.startswith("v2")].iloc[0]


@st.cache_data
def get_topk_metrics() -> pd.DataFrame:
    frame = pd.read_csv(ARTIFACT_DIR / "v2_comparison" / "topk_comparison.csv")
    return frame[frame["모델"].str.startswith("v2")].reset_index(drop=True)


@st.cache_data
def get_shap_background() -> pd.DataFrame:
    path = V2_SHAP_DIR / "ensemble_shap_background.csv"
    frame = pd.read_csv(path)
    return frame.drop(columns=["row_id"], errors="ignore")


@st.cache_data
def get_global_shap_importance() -> pd.DataFrame:
    return pd.read_csv(V2_SHAP_DIR / "ensemble_shap_global_importance.csv")


@st.cache_data(show_spinner=False)
def get_scored_customers() -> pd.DataFrame:
    raw = get_raw_data().copy()
    bundle = get_v2_artifact()
    features = list(bundle.feature_names)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                "X does not have valid feature names, but "
                "LGBMClassifier was fitted with feature names"
            ),
        )
        probability = np.asarray(
            bundle.predict_probability(raw[features]), dtype=float
        )
    threshold = float(get_v2_metadata()["best_threshold"])

    raw["predicted_probability"] = probability
    raw["management_target"] = probability >= threshold
    raw["risk_percentile"] = (
        pd.Series(probability).rank(method="average", pct=True).to_numpy() * 100
    )
    raw["activity_label"] = np.where(
        raw["IsActiveMember"].eq(1), "활성", "비활성"
    )
    raw["priority_action"] = np.select(
        [
            raw["management_target"]
            & raw["IsActiveMember"].eq(0)
            & raw["Balance"].ge(100_000),
            raw["management_target"] & raw["NumOfProducts"].ge(3),
            raw["management_target"] & raw["IsActiveMember"].eq(0),
            raw["management_target"] & raw["NumOfProducts"].eq(1),
            raw["management_target"],
        ],
        [
            "전담 상담 · 휴면/고액잔액 확인",
            "상품 구성 불편 점검",
            "재활성화 캠페인",
            "니즈 확인 · 관계 확장",
            "선제 이탈 상담",
        ],
        default="정기 모니터링",
    )
    return raw


@st.cache_data(show_spinner=False)
def explain_customer(customer_items: tuple[tuple[str, object], ...]) -> dict:
    customer = dict(customer_items)
    bundle = get_v2_artifact()
    row = pd.DataFrame([customer])[list(bundle.feature_names)]
    explainer = EnsemblePermutationExplainer(
        bundle=bundle,
        background=get_shap_background(),
    )
    result = explainer.explain(row, n_permutations=5, random_state=42)
    frame = result.as_frame(row)
    return {
        "prediction": result.prediction,
        "base_value": result.base_value,
        "additivity_error": result.additivity_error,
        "elapsed_seconds": result.elapsed_seconds,
        "shap": frame,
    }


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name)


def format_probability(value: float, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def inject_app_css() -> None:
    st.markdown(
        """
        <style>
          .block-container {max-width: 1160px; padding-top: 2rem; padding-bottom: 4rem;}
          h1, h2, h3 {letter-spacing: -0.025em;}
          [data-testid="stMetric"] {
            background: var(--secondary-background-color);
            border: 1px solid rgba(128,128,128,.18);
            border-radius: 14px;
            padding: .9rem 1rem .75rem;
          }
          [data-testid="stMetricLabel"] {font-size: .82rem; opacity: .72;}
          .hero {
            padding: 2.1rem 2.2rem;
            border-radius: 22px;
            background: linear-gradient(135deg, #0f4c46 0%, #16685e 100%);
            color: #fff;
            margin-bottom: 1.35rem;
          }
          .hero-kicker {font-size:.82rem; font-weight:700; opacity:.78; letter-spacing:.06em;}
          .hero h1 {font-size:2rem; margin:.45rem 0 .65rem; color:#fff;}
          .hero p {font-size:1.02rem; line-height:1.65; opacity:.9; margin:0; max-width:760px;}
          .page-kicker {font-size:.8rem; font-weight:750; color:#16806f; letter-spacing:.04em;}
          .page-summary {font-size:.98rem; opacity:.78; line-height:1.6; margin-top:-.35rem;}
          .soft-card {
            border: 1px solid rgba(128,128,128,.18);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            min-height: 132px;
          }
          .soft-card .step {color:#16806f; font-weight:750; font-size:.78rem;}
          .soft-card .title {font-weight:750; font-size:1rem; margin:.35rem 0;}
          .soft-card .body {opacity:.72; font-size:.87rem; line-height:1.5;}
          .policy-box {
            border-left: 4px solid #16806f;
            background: rgba(22,128,111,.08);
            border-radius: 4px 12px 12px 4px;
            padding: .9rem 1rem;
          }
          .action-card {
            border: 1px solid rgba(128,128,128,.2);
            border-radius: 14px;
            padding: 1rem 1.05rem;
            margin-bottom: .65rem;
          }
          .action-card .timing {font-size:.76rem; color:#16806f; font-weight:750;}
          .action-card .action-title {font-weight:750; margin:.2rem 0 .3rem;}
          .action-card .evidence {font-size:.8rem; opacity:.67; margin-top:.4rem;}
          .workflow-note {font-size:.82rem; opacity:.68; margin:.1rem 0 .8rem;}
          div[data-testid="stDataFrame"] {border:1px solid rgba(128,128,128,.14); border-radius:12px;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(kicker: str, title: str, summary: str) -> None:
    st.markdown(f'<div class="page-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(
        f'<div class="page-summary">{summary}</div>', unsafe_allow_html=True
    )


def render_workflow(current: int) -> None:
    items = [
        ("pages/2_현황.py", "1. 관리 대상 선별"),
        ("pages/1_개별진단.py", "2. 고객 원인 진단"),
        ("pages/6_세그먼트.py", "3. 실행 전략 확인"),
    ]
    st.markdown(
        '<div class="workflow-note">고객 관리 흐름 · 순서대로 확인하면 의사결정이 이어집니다.</div>',
        unsafe_allow_html=True,
    )
    columns = st.columns(3)
    for index, ((path, label), column) in enumerate(zip(items, columns), start=1):
        with column:
            icon = "●" if index == current else "○"
            st.page_link(path, label=f"{icon} {label}", width="stretch")


def _shap_evidence(shap_frame: pd.DataFrame, feature: str) -> str:
    match = shap_frame[shap_frame["feature"].eq(feature)]
    if match.empty:
        return "모델 입력값 기반 확인 항목"
    value = float(match.iloc[0]["shap_value"])
    return f"개별 SHAP: 이탈확률 {value * 100:+.1f}%p 기여"


def build_action_plan(
    customer: dict,
    probability: float,
    threshold: float,
    shap_frame: pd.DataFrame,
) -> list[dict]:
    """Translate model evidence into reviewable, non-causal retention actions."""

    actions: list[dict] = []
    if probability >= threshold:
        actions.append(
            {
                "timing": "우선 · 7일 이내",
                "title": "선제 이탈 상담 대상에 배정",
                "description": "불편·이용 중단 징후·경쟁사 이동 의향을 먼저 확인하고 상담 결과를 기록합니다.",
                "evidence": f"예측확률 {format_probability(probability)} ≥ 운영 기준 {format_probability(threshold)}",
            }
        )
    else:
        actions.append(
            {
                "timing": "현재 · 우선순위 제외",
                "title": "즉시 이탈 개입 불필요",
                "description": "현재는 우선 관리 기준 미만입니다. 일반 고객관리 주기를 유지하고 주요 이용 상태가 바뀔 때만 다시 평가합니다.",
                "evidence": f"예측확률 {format_probability(probability)} < 운영 기준 {format_probability(threshold)}",
            }
        )

    positive = shap_frame[shap_frame["shap_value"] > 0].sort_values(
        "abs_shap", ascending=False
    )
    for feature in positive["feature"].tolist():
        candidate = None
        if feature == "IsActiveMember" and int(customer[feature]) == 0:
            candidate = {
                "timing": "상담 · 첫 접점",
                "title": "비활성 원인 확인 및 재활성화 제안",
                "description": "최근 채널 이용 중단 이유를 묻고, 고객이 실제로 필요로 하는 알림·혜택·상담 채널을 제안합니다.",
            }
        elif feature == "NumOfProducts":
            if int(customer[feature]) >= 3:
                text = "상품 수가 많아 생긴 관리 불편·중복 비용·해지 의향을 확인하고 구성을 단순화합니다."
            else:
                text = "현재 상품의 만족도와 미충족 금융 니즈를 확인하되 무리한 교차판매는 피합니다."
            candidate = {
                "timing": "상담 · 니즈 점검",
                "title": "상품 포트폴리오 점검",
                "description": text,
            }
        elif feature == "Balance" and float(customer[feature]) >= 100_000:
            candidate = {
                "timing": "보호 · 고가치 관계",
                "title": "고액 잔액 고객 전담 확인",
                "description": "수수료·금리·서비스 경험을 확인하고 필요하면 전담 상담으로 연결합니다.",
            }
        elif feature == "Age":
            candidate = {
                "timing": "접점 · 채널 설계",
                "title": "연령대에 맞는 상담 채널 선택",
                "description": "연령 자체를 개입 대상으로 삼지 않고, 선호 채널과 상담 시간대를 확인합니다.",
            }
        elif feature == "Geography":
            candidate = {
                "timing": "운영 · 지역 경험",
                "title": "지역별 서비스 불편 확인",
                "description": "지역을 차별 기준으로 쓰지 않고 지점·채널·언어 등 서비스 경험의 차이를 점검합니다.",
            }

        if candidate and all(a["title"] != candidate["title"] for a in actions):
            candidate["evidence"] = _shap_evidence(shap_frame, feature)
            actions.append(candidate)
        if len(actions) >= 3:
            break

    if len(actions) < 3:
        actions.append(
            {
                "timing": "후속 · 30일",
                "title": "상담 결과와 위험도 변화 기록",
                "description": "제안 수락 여부와 이후 활동 변화를 기록해 다음 고객 관리 주기의 근거로 사용합니다.",
                "evidence": "운영 성과를 쌓기 위한 공통 후속조치",
            }
        )
    return actions[:3]


def render_action_cards(actions: list[dict]) -> None:
    for action in actions:
        st.markdown(
            f"""
            <div class="action-card">
              <div class="timing">{action['timing']}</div>
              <div class="action-title">{action['title']}</div>
              <div>{action['description']}</div>
              <div class="evidence">근거 · {action['evidence']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
