"""Claude as the verifier of a rolled-out chunk: a checklist up front, a verdict per chunk.

Claude sees only rendered frames. A verdict names failed checklist items and,
for the cube, the relation that should have held (grasped / pushed / released,
by which agent, over which frames, in which image direction). ``to_relations``
turns that into ``weaver.wm.constraints.Relation`` objects for regeneration.
It also names objects whose shape smeared; those are redrawn with
``appearance.Restorer``.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Literal, Optional

import anthropic
import cv2
import numpy as np
from pydantic import BaseModel

MODEL = "claude-haiku-5-5"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"   # gitignored, holds ANTHROPIC_API_KEY=...


def _api_key() -> Optional[str]:
    """ANTHROPIC_API_KEY from the repo's .env; None falls back to the SDK's own lookup."""
    if not ENV_FILE.exists():
        return None
    for line in ENV_FILE.read_text().splitlines():
        k, _, v = line.strip().partition("=")
        if k.removeprefix("export ").strip() == "ANTHROPIC_API_KEY" and v.strip():
            return v.strip().strip("'\"")
    return None

SCENE = (
    "Top-down camera over a white table. A black robot arm with a two-finger gripper reaches in "
    "from the right; a person's hand and forearm reach in from the left; there is one red cube. "
    "Frames come from a learned video world model, not a real camera, so they can be physically wrong. "
    "Directions are in the image: left, right, up (toward the top edge), down."
)

CHECKLIST_PROMPT = (
    "Before frames are generated, write the checklist a reviewer should apply to every chunk of this "
    "rollout. Each item must be decidable from images alone. Cover the cube's motion and contact "
    "(it moves only when the gripper or the hand touches it, it follows a grasp, it stops on release, "
    "it does not pass through anything), object permanence (exactly one cube, it does not vanish or "
    "duplicate), and the shape of the cube, gripper and hand. Use short ids like C1, C2."
)

VERIFY_PROMPT = (
    "Checklist:\n{checklist}\n\n"
    "The image tiles frames left to right, top to bottom, each labelled with its index. "
    "Frames {hist} are already accepted history; frames {first}..{last} are the new chunk to review. "
    "Judge each checklist item on the new chunk. Then, for the cube, list the relation that should "
    "hold in the new chunk wherever the generated cube motion is wrong:\n"
    "- grasped: the cube should move with the gripper or hand holding it\n"
    "- pushed: the cube should be pushed by the gripper or hand, in the given image direction\n"
    "- released: nothing touches the cube, so it should stay still\n"
    "Give the frame range (indices from the new chunk) for each. Leave fixes empty if the cube's "
    "motion is right. Be strict: small slides of an untouched cube count as wrong.\n"
    "Finally list under smeared each object (cube, robot gripper, hand) whose shape is blurred, smeared, "
    "melted or deformed in the new chunk compared with the history, with the frame range. Leave it empty "
    "if every object keeps its shape."
)


class Item(BaseModel):
    id: str
    text: str


class Checklist(BaseModel):
    items: list[Item]


class ItemResult(BaseModel):
    id: str
    passed: bool
    note: str


class Fix(BaseModel):
    relation: Literal["grasped", "pushed", "released"]
    agent: Literal["robot", "hand", "none"]
    start_frame: int
    end_frame: int
    direction: Literal["left", "right", "up", "down", "up-left", "up-right", "down-left", "down-right", "none"]


class Smear(BaseModel):
    entity: Literal["cube", "robot", "hand"]
    start_frame: int
    end_frame: int


class Verdict(BaseModel):
    results: list[ItemResult]
    fixes: list[Fix]
    smeared: list[Smear]


IMG_DIRS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1),
            "up-left": (-1, -1), "up-right": (1, -1), "down-left": (-1, 1), "down-right": (1, 1)}


def _schema(model: type[BaseModel]) -> dict:
    def strict(s):
        if isinstance(s, dict):
            if s.get("type") == "object":
                s["additionalProperties"] = False
                s["required"] = list(s.get("properties", {}))
            for v in s.values():
                strict(v)
        elif isinstance(s, list):
            for v in s:
                strict(v)
        return s
    return strict(model.model_json_schema())


def contact_sheet(frames: list[np.ndarray], labels: list[str], cols: int = 5) -> bytes:
    """RGB uint8 frames -> one labelled PNG grid."""
    h, w = frames[0].shape[:2]
    rows = -(-len(frames) // cols)
    sheet = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for i, (f, lab) in enumerate(zip(frames, labels)):
        tile = cv2.cvtColor(f, cv2.COLOR_RGB2BGR).copy()
        cv2.rectangle(tile, (0, 0), (60, 20), (0, 0, 0), -1)
        cv2.putText(tile, lab, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    ok, png = cv2.imencode(".png", sheet)
    return png.tobytes()


class ClaudeVerifier:
    def __init__(self, effort: str = "high", model: str = MODEL):
        self.model = model
        self.client = anthropic.Anthropic(api_key=_api_key())
        self.effort = effort
        self.usage = {"input": 0, "output": 0}

    def _ask(self, content: list, model: type[BaseModel]) -> BaseModel:
        r = self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=SCENE,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": _schema(model)}},
            messages=[{"role": "user", "content": content}],
        )
        self.usage["input"] += r.usage.input_tokens
        self.usage["output"] += r.usage.output_tokens
        if r.stop_reason == "refusal":
            raise RuntimeError(f"refused: {r.stop_details}")
        if r.stop_reason == "max_tokens":
            raise RuntimeError("verdict truncated at max_tokens")
        text = next(b.text for b in r.content if b.type == "text")
        return model.model_validate(json.loads(text))

    @staticmethod
    def _image(png: bytes) -> dict:
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": base64.standard_b64encode(png).decode()}}

    def checklist(self, first_frame: np.ndarray) -> Checklist:
        return self._ask([self._image(contact_sheet([first_frame], ["0"], cols=1)),
                          {"type": "text", "text": CHECKLIST_PROMPT}], Checklist)

    def verify(self, checklist: Checklist, hist: list[np.ndarray], chunk: list[np.ndarray]) -> Verdict:
        labels = [f"h{i}" for i in range(len(hist))] + [str(i) for i in range(len(chunk))]
        text = VERIFY_PROMPT.format(
            checklist="\n".join(f"{it.id}: {it.text}" for it in checklist.items),
            hist=", ".join(labels[:len(hist)]), first=0, last=len(chunk) - 1)
        return self._ask([self._image(contact_sheet(hist + chunk, labels)),
                          {"type": "text", "text": text}], Verdict)


def to_relations(verdict: Verdict, state_ref: np.ndarray, projector, mean, std, horizon: int):
    """Verdict fixes -> Relation constraints on the chunk's future frames (indices clipped to the horizon)."""
    from weaver.wm.constraints import Relation
    out = []
    for f in verdict.fixes:
        lo, hi = max(0, f.start_frame), min(horizon - 1, f.end_frame)
        if lo > hi or (f.relation != "released" and f.agent == "none"):
            continue
        d = None
        if f.relation == "pushed":
            if f.direction == "none":
                continue
            d = projector.image_dir_to_base(state_ref, "cube", IMG_DIRS[f.direction])
        out.append(Relation(f.relation, None if f.agent == "none" else f.agent, range(lo, hi + 1),
                            mean, std, direction=d))
    return out
