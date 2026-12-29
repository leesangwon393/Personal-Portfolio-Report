# Personal Portfolio Report

종목과 수량을 입력하면 시장 가치, 종목 비중, 섹터 집중도와 종목별 뉴스·재무 지표를 보여주는 Flask 대시보드입니다. 변동성, 최대 낙폭(MDD), 베타, 집중도(HHI)를 종합해 포트폴리오의 위험 유형을 분류합니다.

**결과물** · 예시 포트폴리오의 배분과 위험 지표를 한 화면에 표시하고, 보유 종목별 리포트를 생성합니다. [대시보드와 리포트 화면](#preview)

## 실행

저장소 루트에서 Python 가상 환경을 만들고 실행합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

[로컬 대시보드](http://127.0.0.1:5000)에서 `AAPL 10, MSFT 8, NVDA 4, AMZN 6`처럼 입력한 뒤 **Analyze**를 누릅니다. 초기 화면은 예시 가격으로 계산합니다. **Analyze**는 Yahoo Finance에서 가격을 조회하므로 인터넷 연결이 필요합니다. 기본 대시보드는 별도 API 키 없이 실행됩니다.

`POST /api/analyze`로도 같은 분석 결과를 JSON으로 받을 수 있습니다.

```bash
curl -X POST http://127.0.0.1:5000/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"portfolio":"AAPL 10, MSFT 8"}'
```

## Preview

<img width="1200" height="707" alt="Dashboard preview" src="https://github.com/user-attachments/assets/35510939-a17d-48a6-b2a6-065427e5c1c2" />

<img width="1140" height="590" alt="Report preview" src="https://github.com/user-attachments/assets/ce30a0b3-7aa0-49d2-acc8-4f39f6ac2b82" />

## Project Structure

```text
.
├── app.py                         # Flask end-to-end dashboard
├── Crawling/                      # Yahoo Finance news crawling helpers
├── data/                          # Financial metrics update scripts
├── db/                            # News database and summarization pipeline
├── classification/                # Portfolio classification utilities
├── srisk_result/                  # Risk metric calculation and market data
├── static/                        # Frontend JavaScript/CSS
├── templates/                     # Flask templates
├── train_and_inference/           # NASDAQ metrics and inference helpers
├── model_inference.py             # Optional local LoRA report inference
└── requirements.txt
```

## Environment

앱의 기본 대시보드는 별도 API 키 없이 동작합니다. OpenAI 요약, FMP 재무 데이터 업데이트, Hugging Face 기반 로컬 모델 추론을 사용할 때만 `.env`를 만듭니다.

```bash
cp .env.example .env
```

```text
OPENAI_API_KEY=
HF_TOKEN=
FMP_API_KEY=
```

`.env`, 로컬 DB, 백업 CSV는 Git에 올리지 않도록 `.gitignore`에 포함되어 있습니다. 튜닝된 LoRA 어댑터 가중치만 예외로 저장소에 포함합니다.

## Tuned Model Inference

튜닝된 LoRA 어댑터 가중치는 아래 경로에 포함되어 있습니다.

```text
train_and_inference/fiqa/model/
train_and_inference/tfns/model/
```

로컬 추론은 Hugging Face에서 base model을 내려받아 위 어댑터를 붙여 실행합니다. `HF_TOKEN`이 필요합니다.

```bash
python3 model_inference.py --ticker AAPL --style SAFE --adapter fiqa
python3 model_inference.py --ticker TSLA --style AGGRESSIVE --adapter tfns
```

`model_inference.py`는 저장된 뉴스 DB가 없으면 Yahoo Finance RSS에서 최신 뉴스를 가져오고, CSV 지표와 yfinance 재무 스냅샷을 함께 사용해 리포트를 생성합니다.

## Earnings-call LoRA pipeline

원문 데이터나 학습 결과물은 Git에 올리지 않습니다. Alpha Vantage의 `EARNINGS_CALL_TRANSCRIPT` API 사용 권한을 확인한 뒤, CEO/CFO 발화만 로컬 JSONL로 수집하고 LoRA 학습을 실행합니다.

```bash
# .env에 ALPHAVANTAGE_API_KEY와 필요 시 HF_TOKEN 설정
python3 train_and_inference/earnings_call_lora.py collect --year 2025
python3 train_and_inference/earnings_call_lora.py train
```

수집 결과와 어댑터는 `local_data/earnings_calls/`에 저장되며 `.gitignore`로 제외됩니다. 이 학습은 CEO/CFO 발화 기반의 금융 도메인 적응용이며, 개인화 리포트 생성에는 재무·뉴스·투자성향을 포함한 별도 instruction 데이터셋이 필요합니다.
