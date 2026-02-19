#!/usr/bin/env python3
"""
Phone-first "baby mode" trainer:
- Camera frame + mic energy + speech text in
- PNN action + spoken prompt out
- Online reward and demo-action teaching from a human

Run:
  ./venv/bin/python mobile_baby_server.py --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from pnn import PNN7


ACTION_LABELS = {
    0: "listen",
    1: "look_curious",
    2: "encourage_sound",
    3: "repeat_word",
    4: "ask_again",
    5: "smile",
    6: "wave",
    7: "quiet_wait",
    8: "focus_camera",
    9: "celebrate",
}
N_ACTIONS = 10


def _fit_dim(x: np.ndarray, d: int) -> np.ndarray:
    x = np.asarray(x, float).ravel()
    out = np.zeros(int(max(1, d)), float)
    n = min(out.size, x.size)
    if n > 0:
        out[:n] = x[:n]
    return out


@dataclass
class BabyState:
    step_n: int = 0
    last_action: int = 0
    last_reward: float = 0.0
    reward_ema: float = 0.0
    total_reward: float = 0.0
    positive_count: int = 0
    negative_count: int = 0
    transcript_last: str = ""
    transcript_count: int = 0
    audio_rms_last: float = 0.0


class BabyTrainer:
    def __init__(self, input_size: int = 96, hidden_size: int = 192, seed: int = 1):
        self.rng = np.random.default_rng(seed)
        self.model = PNN7(
            input_size=int(input_size),
            hidden_size=int(hidden_size),
            n_actions=int(N_ACTIONS),
            max_n_actions=max(16, int(N_ACTIONS)),
            seed=int(seed),
            cortex_enabled=False,
        )
        self.state = BabyState()
        self._last_frame = np.zeros((16, 16), np.float32)
        self._last_tokens = []
        self._pending_demo_action: Optional[int] = None
        self._pending_teacher_conf = 1.0

    def reset(self):
        # Fresh model, no pretraining.
        seed = int(self.rng.integers(1, 2_000_000_000))
        self.__init__(input_size=self.model.input_size, hidden_size=self.model.A_E, seed=seed)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save_state(path)

    def load(self, path: str):
        self.model.load_state(path)

    def _encode(self, msg: Dict) -> Dict:
        frame = np.asarray(msg.get("frame16", np.zeros((16, 16), np.float32)), np.float32)
        if frame.size == 256:
            frame = frame.reshape(16, 16)
        else:
            frame = np.zeros((16, 16), np.float32)
        frame = np.clip(frame, 0.0, 1.0)
        delta = np.abs(frame - self._last_frame)
        self._last_frame = frame.copy()

        audio_rms = float(np.clip(float(msg.get("audio_rms", 0.0)), 0.0, 1.0))
        transcript = str(msg.get("transcript", "") or "").strip()
        typed_text = str(msg.get("typed_text", "") or "").strip()
        if typed_text:
            transcript = typed_text
        words = [w for w in transcript.lower().split() if w]
        word_count = float(min(12, len(words)))
        self.state.transcript_last = transcript
        if transcript:
            self.state.transcript_count += 1
        self.state.audio_rms_last = audio_rms

        hist = np.histogram(frame, bins=8, range=(0.0, 1.0))[0].astype(np.float32)
        hist = hist / (np.sum(hist) + 1e-8)
        dmean = float(np.mean(delta))
        dstd = float(np.std(delta))
        fmean = float(np.mean(frame))
        fstd = float(np.std(frame))

        sensor = np.array(
            [
                fmean,
                fstd,
                dmean,
                dstd,
                audio_rms,
                float(np.clip(word_count / 12.0, 0.0, 1.0)),
                float(np.clip(self.state.reward_ema, -1.0, 1.0)),
                float(np.clip(self.state.last_reward, -1.0, 1.0)),
                float(np.clip(self.state.step_n / 1000.0, 0.0, 2.0)),
                float(np.clip(self.state.positive_count / max(1, self.state.step_n + 1), 0.0, 1.0)),
                float(np.clip(self.state.negative_count / max(1, self.state.step_n + 1), 0.0, 1.0)),
                float(np.clip(self.state.last_action / max(1, N_ACTIONS - 1), 0.0, 1.0)),
            ],
            np.float32,
        )
        vec = np.concatenate([sensor, hist, frame.ravel(), delta.ravel()]).astype(np.float32)
        vec = _fit_dim(vec, self.model.input_size).astype(np.float32)

        obs = {
            "vector": vec,
            "vision": frame.astype(np.float32),
            "text": transcript,
            "instruction": "Learn to socially interact with the caregiver.",
            "task_name": "baby::human_interaction",
            "task_id": 3141,
            "n_actions": int(N_ACTIONS),
            "action_mask": np.ones(N_ACTIONS, np.float32),
            "audio_rms": audio_rms,
        }
        if self._pending_demo_action is not None:
            obs["demonstration_action"] = int(self._pending_demo_action)
            obs["teacher_confidence"] = float(self._pending_teacher_conf)
            self._pending_demo_action = None
            self._pending_teacher_conf = 1.0
        self._last_tokens = words[-8:]
        return obs

    def _action_text(self, action: int) -> str:
        a = int(action)
        if a == 0:
            return "I am listening."
        if a == 1:
            return "I am curious. Show me more."
        if a == 2:
            return "Can you make a sound for me?"
        if a == 3:
            if self._last_tokens:
                return f"I heard {self._last_tokens[-1]}."
            return "I will try repeating that."
        if a == 4:
            return "Can you say that again slowly?"
        if a == 5:
            return "Nice! I like this."
        if a == 6:
            return "Hi! I am waving."
        if a == 7:
            return "I am waiting and watching."
        if a == 8:
            return "I am focusing on what I see."
        if a == 9:
            return "Great! Celebrate!"
        return "Okay."

    def step(self, msg: Dict) -> Dict:
        obs = self._encode(msg)
        self.model.update_obs(obs)
        self.model.step()
        logits = np.asarray(self.model.get_action_logits(), float).ravel()
        if logits.size != N_ACTIONS:
            logits = _fit_dim(logits, N_ACTIONS)
        action = int(np.argmax(logits))
        self.state.last_action = action
        self.state.step_n += 1
        return {
            "type": "agent",
            "t": time.time(),
            "action_id": int(action),
            "action_label": ACTION_LABELS.get(int(action), "unknown"),
            "say": self._action_text(action),
            "stats": {
                "step": int(self.state.step_n),
                "reward_ema": float(self.state.reward_ema),
                "last_reward": float(self.state.last_reward),
                "total_reward": float(self.state.total_reward),
                "positive": int(self.state.positive_count),
                "negative": int(self.state.negative_count),
                "transcripts": int(self.state.transcript_count),
            },
        }

    def feedback(self, reward: float, demo_action: Optional[int] = None, teacher_conf: float = 1.0) -> Dict:
        r = float(np.clip(reward, -1.0, 1.0))
        self.state.last_reward = r
        self.state.reward_ema = 0.95 * self.state.reward_ema + 0.05 * r
        self.state.total_reward += r
        if r > 0:
            self.state.positive_count += 1
        if r < 0:
            self.state.negative_count += 1
        if demo_action is not None:
            self._pending_demo_action = int(np.clip(int(demo_action), 0, N_ACTIONS - 1))
            self._pending_teacher_conf = float(np.clip(teacher_conf, 0.1, 2.0))

        info = {
            "success": bool(r > 0.25),
            "episode_done": False,
            "tool_used": bool(self.state.last_action in (4, 8)),
            "tool_effective": bool(r > 0.2 and self.state.last_action in (4, 8)),
            "planner_used": bool(self.state.last_action in (1, 3, 7)),
            "planner_effective": bool(r > 0.2 and self.state.last_action in (1, 3, 7)),
        }
        # Next-obs placeholder with same schema; this keeps updates online and simple.
        nxt = {
            "vector": np.zeros(self.model.input_size, np.float32),
            "vision": np.zeros((16, 16), np.float32),
            "text": self.state.transcript_last,
            "task_name": "baby::human_interaction",
            "task_id": 3141,
            "n_actions": int(N_ACTIONS),
            "action_mask": np.ones(N_ACTIONS, np.float32),
        }
        try:
            self.model.observe_external_feedback(int(self.state.last_action), float(r), nxt, info=info)
        except Exception:
            pass
        self.model.apply_reward(float(r))
        return {
            "type": "feedback_ack",
            "reward": float(r),
            "demo_action": None if demo_action is None else int(demo_action),
            "stats": {
                "reward_ema": float(self.state.reward_ema),
                "total_reward": float(self.state.total_reward),
                "positive": int(self.state.positive_count),
                "negative": int(self.state.negative_count),
            },
        }


def _parse_args():
    p = argparse.ArgumentParser(description="Mobile baby training server.")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hidden-size", type=int, default=192)
    p.add_argument("--input-size", type=int, default=96)
    p.add_argument("--state-path", type=str, default="test_outputs/pnn_baby_live.pkl")
    p.add_argument("--auto-load", action="store_true")
    p.add_argument("--auto-save-every", type=int, default=120, help="Autosave every N feedback events; 0 disables.")
    p.add_argument("--ssl-keyfile", type=str, default="")
    p.add_argument("--ssl-certfile", type=str, default="")
    return p.parse_args()


def create_app(args):
    app = FastAPI(title="PNN Baby Mobile App")
    trainer = BabyTrainer(input_size=int(args.input_size), hidden_size=int(args.hidden_size), seed=int(args.seed))
    if args.auto_load and str(args.state_path).strip() and os.path.exists(args.state_path):
        try:
            trainer.load(args.state_path)
            print(f"loaded state: {args.state_path}")
        except Exception as e:
            print(f"warning: failed loading state: {e}")

    static_dir = Path(__file__).resolve().parent / "mobile_baby_app"
    app.mount("/app", StaticFiles(directory=str(static_dir), html=True), name="app")
    app.state.feedback_n = 0

    @app.get("/")
    async def root():
        return FileResponse(str(static_dir / "index.html"))

    @app.get("/api/status")
    async def status():
        s = trainer.state
        return JSONResponse(
            {
                "ok": True,
                "step": int(s.step_n),
                "reward_ema": float(s.reward_ema),
                "total_reward": float(s.total_reward),
                "positive": int(s.positive_count),
                "negative": int(s.negative_count),
                "n_actions": int(N_ACTIONS),
                "action_labels": ACTION_LABELS,
            }
        )

    @app.post("/api/save")
    async def save():
        path = str(args.state_path)
        trainer.save(path)
        return JSONResponse({"ok": True, "path": path})

    @app.post("/api/reset")
    async def reset():
        trainer.reset()
        return JSONResponse({"ok": True})

    @app.websocket("/ws")
    async def ws_agent(ws: WebSocket):
        await ws.accept()
        await ws.send_text(
            json.dumps(
                {
                    "type": "hello",
                    "n_actions": int(N_ACTIONS),
                    "action_labels": ACTION_LABELS,
                    "message": "connected",
                }
            )
        )
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                t = str(msg.get("type", "")).lower()
                if t == "tick":
                    rep = trainer.step(msg)
                    await ws.send_text(json.dumps(rep))
                elif t == "feedback":
                    rep = trainer.feedback(
                        reward=float(msg.get("reward", 0.0)),
                        demo_action=msg.get("demo_action", None),
                        teacher_conf=float(msg.get("teacher_conf", 1.0)),
                    )
                    app.state.feedback_n += 1
                    if int(args.auto_save_every) > 0 and app.state.feedback_n % int(args.auto_save_every) == 0:
                        try:
                            trainer.save(str(args.state_path))
                        except Exception:
                            pass
                    await ws.send_text(json.dumps(rep))
                elif t == "save":
                    trainer.save(str(args.state_path))
                    await ws.send_text(json.dumps({"type": "save_ack", "path": str(args.state_path)}))
                elif t == "reset":
                    trainer.reset()
                    await ws.send_text(json.dumps({"type": "reset_ack"}))
        except WebSocketDisconnect:
            return

    return app


def main():
    args = _parse_args()
    app = create_app(args)
    uvicorn.run(
        app,
        host=str(args.host),
        port=int(args.port),
        ssl_keyfile=(str(args.ssl_keyfile) if str(args.ssl_keyfile).strip() else None),
        ssl_certfile=(str(args.ssl_certfile) if str(args.ssl_certfile).strip() else None),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

