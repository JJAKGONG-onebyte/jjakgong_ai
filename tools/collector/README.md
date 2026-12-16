# 데이터 수집 도구

## 실행
AI 서버 (레포 루트, FOCUS_STREAM_SECRET은 32바이트 이상, FEATURE_LOG_DIR=data 설정)

    uvicorn app.main:app --port 8000

토큰 (레포 루트, 같은 FOCUS_STREAM_SECRET. 번호는 참가자 번호: P01 → 1)

    python tools/collector/make_token.py 1

수집 도구

    python -m http.server 5500 -d tools/collector

http://localhost:5500 접속 (Chrome). 처음에는 MediaPipe 모델을 받아야 해서 인터넷이 필요합니다.

## 주의
- 자연 수집 중에는 탭을 닫거나 새로고침하지 말고, PC가 절전에 들어가지 않게 하세요.
- 수집 후 첫 파일에서 프레임 간격이 약 200ms인지 확인하세요. 특히 다른 창을 쓰는 동안.
- 받은 .jsonl은 팀 드라이브에만 올리고 GitHub에는 올리지 않습니다.
- "이 단계 다시"/중단한 구간은 segment_end의 value가 "ABORT"입니다. 학습에서 빼야 합니다.
- 서버 로그에는 안경·조명 등 환경 정보가 없으니 내려받은 파일도 보관하세요.

## 확인할 것
1. training/ 이 value="ABORT" 구간을 버리는지
2. 추가 라벨: CALIBRATION_SCREEN/MATERIAL, DROWSY_ACTED, DROWSY, AWAY, RETURNED
3. eyeOpenness = 1 − eyeBlink (뜬 눈 ≈ 0.9). simulator.py는 0.30을 정상으로 씀
4. irisOffsetX 범위: away_gaze.py 기준값 0.8에 실제로 닿는지
5. faceSize = 얼굴 사각형 넓이 / 화면 넓이
