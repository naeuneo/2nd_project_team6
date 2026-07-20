"""Top-K 위험군 추출 — 다수 고객을 한 번에 채점해 상담 우선순위 명단을 뽑는 페이지.
Kaggle test.csv(정답 없음, 신규 고객 시나리오)를 기본으로 쓰거나, 같은 컬럼 형식의
CSV를 직접 업로드할 수 있다. 홈에서 고른 모델(기존/v2)로 배치 예측한다."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from common import (
    batch_predict, get_artifact, get_v2_artifact, get_v2_metadata,
    get_test_data, has_test_data, render_model_toggle,
)
from src.paths import ARTIFACT_DIR

MODEL_NAME = {"v1": "기존(랜덤포레스트)", "v2": "v2(CatBoost+LightGBM+XGBoost)"}
TOPK_OPTIONS = [5, 10, 15, 20, 30, 40, 50]
ID_COLS = ["id", "CustomerId", "Surname"]
PREVIEW_COLS = ["Age", "Geography", "NumOfProducts", "Balance", "IsActiveMember"]

st.subheader("📋 위험군 추출 — 상위 K% 명단")
st.caption(
    "한정된 상담 인력을 어떤 고객에게 먼저 배분할지 정하기 위해, 다수 고객을 한 번에 채점하고 "
    "이탈 위험 상위 K%만 명단으로 뽑습니다."
)
selected = render_model_toggle()
st.divider()

# ── 1. 데이터 소스 ──────────────────────────────────────────
st.markdown("#### 1. 채점할 고객 데이터")

source_options = ["Kaggle test.csv (신규 고객 110,023명)", "CSV 직접 업로드"]
if not has_test_data():
    source_options = source_options[1:]
    st.info(
        "`data/raw/test.csv`가 없어 업로드만 가능합니다. Kaggle Playground S4E1 test.csv를 받아 "
        "그 경로에 두면 바로 선택할 수 있습니다."
    )

source = st.radio("데이터 소스", source_options, horizontal=True, label_visibility="collapsed")

df = None
if source.startswith("Kaggle"):
    df = get_test_data()
    st.caption(f"`data/raw/test.csv` 로드 완료 — {len(df):,}행. ⚠️ 정답(Exited)이 없어 실제 정확도는 검증할 수 없습니다.")
else:
    uploaded = st.file_uploader(
        "CSV 업로드 (CreditScore/Geography/Gender/Age/Tenure/Balance/NumOfProducts/HasCrCard/IsActiveMember/EstimatedSalary 컬럼 필요)",
        type="csv",
    )
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.caption(f"업로드 완료 — {len(df):,}행")

if df is None:
    st.stop()

# ── 2. 스키마 검증 ──────────────────────────────────────────
feature_cols = list(get_artifact()["feature_cols"])
missing = [c for c in feature_cols if c not in df.columns]
if missing:
    st.error(f"필요한 컬럼이 없습니다: {', '.join(missing)}")
    st.stop()

# ── 3. 배치 예측 ────────────────────────────────────────────
if selected == "v2":
    v2_bundle = get_v2_artifact()
    v2_meta = get_v2_metadata()
    best_th = v2_meta["best_threshold"]
else:
    artifact = get_artifact()
    best_th = artifact.get("best_threshold", 0.5)
mid_th = best_th * 0.6  # 개별진단 페이지와 동일한 중위험 경계

proba = batch_predict(df[feature_cols], selected)

result = df.copy()
result["이탈확률"] = proba
result["위험등급"] = pd.cut(
    result["이탈확률"], bins=[-0.01, mid_th, best_th, 1.01], labels=["저위험", "중위험", "고위험"]
)
result = result.sort_values("이탈확률", ascending=False).reset_index(drop=True)
result.insert(0, "순위", result.index + 1)

st.divider()

# ── 4. Top-K 선택 ───────────────────────────────────────────
st.markdown("#### 2. 상위 K% 추출")
k_pct = st.select_slider("위험 상위 몇 %를 뽑을까요?", options=TOPK_OPTIONS, value=10, format_func=lambda k: f"{k}%")
k_n = max(1, round(len(result) * k_pct / 100))
topk_df = result.head(k_n)

m1, m2, m3, m4 = st.columns(4)
m1.metric("전체 고객 수", f"{len(result):,}명")
m2.metric(f"상위 {k_pct}% 인원", f"{k_n:,}명")
m3.metric("그중 고위험", f"{(topk_df['위험등급'] == '고위험').sum():,}명")
m4.metric("그중 중위험", f"{(topk_df['위험등급'] == '중위험').sum():,}명")

# ── 5. 검증된 참고 지표 (봉인 Test 기준) ───────────────────
try:
    topk_ref = pd.read_csv(ARTIFACT_DIR / "v2_comparison" / "topk_comparison.csv")
    ref_row = topk_ref[
        (topk_ref["모델"] == MODEL_NAME[selected]) & (topk_ref["top_k_rate"].round(2) == round(k_pct / 100, 2))
    ]
    if not ref_row.empty:
        r = ref_row.iloc[0]
        st.info(
            f"💡 **참고**: 우리 봉인 Test 33,007명에서 같은 비율(상위 {k_pct}%)을 뽑았을 때 "
            f"**Precision@k={r['precision_at_k']*100:.1f}%, 무작위 대비 {r['lift_at_k']:.2f}배** 였습니다 "
            f"(`artifacts/v2_comparison/topk_comparison.csv`). 지금 이 데이터는 정답이 없어 같은 방식으로 "
            "직접 검증할 수는 없고, 위 수치는 참고용입니다."
        )
except FileNotFoundError:
    pass

# ── 6. 결과 테이블 + 다운로드 ───────────────────────────────
st.markdown(f"#### 3. 추출 명단 (상위 {k_pct}%, {k_n:,}명)")
display_cols = ["순위"] + [c for c in ID_COLS if c in topk_df.columns] + \
    [c for c in PREVIEW_COLS if c in topk_df.columns] + ["이탈확률", "위험등급"]
st.dataframe(
    topk_df[display_cols],
    use_container_width=True, hide_index=True, height=420,
    column_config={"이탈확률": st.column_config.NumberColumn(format="percent")},
)

st.download_button(
    "⬇️ 명단 CSV 다운로드",
    data=topk_df[display_cols].to_csv(index=False).encode("utf-8-sig"),
    file_name=f"위험군_상위{k_pct}pct_{selected}.csv",
    mime="text/csv",
    use_container_width=True,
)

st.caption(
    "⚠️ 이 순위·확률은 상관관계 기반 예측이며, 실제 상담 전 담당자 검토가 필요합니다. "
    "또한 이 모델은 합성 데이터로 학습되었습니다."
)
