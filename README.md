# embodied-multimodal-cognitive-architecture

A focused repository for a **from-scratch embodied multimodal cognitive loop**:

- `pnn.py`: the `PNN7` cognitive architecture
- `mobile_baby_server.py`: PC-side runtime/training server (FastAPI + WebSocket)
- `mobile_baby_app/`: phone UI (camera + mic + speech + reward teaching)

This setup is designed for:

- **PC as brain** (model + learning)
- **Android phone as body** (sensors + voice + human teaching input)

## Quick Start

### 1) Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run server on PC

```bash
python3 mobile_baby_server.py --host 0.0.0.0 --port 8080 --state-path ./pnn_baby_live.pkl
```

### 3) Open from Android phone

Open:

```text
http://<YOUR_PC_LAN_IP>:8080
```

Then in the app:

1. Connect
2. Start Sensors
3. Start Listening
4. Teach with `Good / Neutral / Bad`
5. Optionally select demo action + reward to shape behavior

## Notes

- No pretraining is required; it can start from scratch.
- Save/Reset controls are available in-app.
- If mobile browser blocks camera/mic on HTTP, run with HTTPS certificates:

```bash
python3 mobile_baby_server.py \
  --host 0.0.0.0 \
  --port 8080 \
  --ssl-certfile /path/to/cert.pem \
  --ssl-keyfile /path/to/key.pem
```

## Repo Scope

This repo intentionally excludes unrelated benchmark and pygame files from other projects.
