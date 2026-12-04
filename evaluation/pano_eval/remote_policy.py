from __future__ import annotations

import base64
import hashlib
from .target_init_contract import packet_digest
import http.client
import urllib.parse
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from io import BytesIO
from typing import Any


class RemoteInferenceError(RuntimeError):
    pass


class RemoteHTTPPolicy:
    """Policy client for a remote H100 model server.

    The client sends only the current observation. Scenario fields are already
    filtered by ``public_policy_context`` before this class receives them.
    """

    def __init__(self, *, visual_reference_required: bool = True) -> None:
        self.visual_reference_required = visual_reference_required
        self.url = os.environ.get("PANO_INFERENCE_URL", "").rstrip("/")
        if not self.url:
            raise ValueError("PANO_INFERENCE_URL is required for the remote policy")
        self.token = os.environ.get("PANO_INFERENCE_TOKEN", "")
        self.timeout_s = float(os.environ.get("PANO_INFERENCE_TIMEOUT_S", "120"))
        self.jpeg_quality = int(os.environ.get("PANO_INFERENCE_JPEG_QUALITY", "90"))
        self.session_id = uuid.uuid4().hex
        self.public_scenario: dict[str, Any] = {}

    def reset(self, scenario: dict[str, Any]) -> None:
        self.public_scenario = dict(scenario)
        reply = self._post('/v1/reset', dict(session_id=self.session_id, scenario=scenario))
        self.initialization_sha256 = packet_digest(scenario['instruction'], scenario['initial_target'])
        assert reply['initialization_sha256'] == self.initialization_sha256
        if not self.visual_reference_required:
            if reply.get('visual_reference') != {'enabled': False, 'reference_tokens': 0}:
                raise RemoteInferenceError('No-reference service did not confirm disabled reference')
            if reply.get('reference_rgb_u8_sha256') is not None:
                raise RemoteInferenceError('No-reference service unexpectedly produced a reference')
            self.reference_rgb_u8_sha256 = None
            return
        from PIL import Image
        from .observation_inputs import reference_image_224
        source=Image.open(BytesIO(base64.b64decode(scenario['initial_frame_jpeg_b64']))).convert('RGB')
        expected=hashlib.sha256(reference_image_224(source,scenario['initial_target'],context_scale=2.5).tobytes()).hexdigest()
        if reply.get('reference_rgb_u8_sha256')!=expected:
            raise RemoteInferenceError('Server reference differs from native training crop')
        self.reference_rgb_u8_sha256=expected

    def act(self, observation: dict[str, Any]) -> dict[str, float]:
        raw = bytes(observation["image_bgra"])
        image_jpeg = _bgra_to_jpeg(
            raw,
            int(observation["width"]),
            int(observation["height"]),
            self.jpeg_quality,
        )
        payload = {
            "session_id": self.session_id,
            "frame": int(observation["frame"]),
            "instruction": observation["instruction"],
            "initial_target": observation["initial_target"],
            "width": int(observation["width"]),
            "height": int(observation["height"]),
            "image_format": "jpeg",
            "image_jpeg_b64": base64.b64encode(image_jpeg).decode("ascii"),
            "state": observation.get("state", {}),
        }
        if os.environ.get('PANO_CAUSAL_HISTORY_TRANSPORT') == '1':
            payload['timestamp_s'] = float(observation['timestamp_s'])
        response = self._post("/v1/act", payload)
        assert response['initialization_sha256'] == self.initialization_sha256
        assert response['input_frame'] == observation['frame']
        assert response['input_image_sha256'] == hashlib.sha256(image_jpeg).hexdigest()
        if os.environ.get('PANO_CAUSAL_HISTORY_TRANSPORT') == '1':
            history = response['history']
            frame = int(observation['frame'])
            expected = [max(0,frame-2),max(0,frame-1),frame] if len(history['indices']) == 3 else [frame]
            assert history['indices'] == expected
            assert history['image_sha256'][-1] == hashlib.sha256(image_jpeg).hexdigest()
            assert history['valid_mask'] == (([False,False,True] if frame==0 else [False,True,True] if frame==1 else [True,True,True]) if len(expected)==3 else [True])
        self.last_receipt = response
        action = response.get("action")
        if not isinstance(action, dict):
            raise RemoteInferenceError("remote response has no action object")
        for key in ("vx", "vy", "vz"):
            if key not in action:
                raise RemoteInferenceError(f"remote action is missing {key}")
        return {key: float(action[key]) for key in ("vx", "vy", "vz")}

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if not hasattr(self, "_connection"):
            parsed = urllib.parse.urlsplit(self.url)
            if parsed.scheme != "http" or parsed.hostname != "127.0.0.1":
                raise ValueError("Optimized transport requires the local SSH tunnel")
            self._connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=self.timeout_s)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        try:
            self._connection.request("POST", path, body=body, headers=headers)
            response = self._connection.getresponse()
            content = response.read()
        except Exception as error:
            self._connection.close()
            raise RemoteInferenceError("Persistent inference transport failed: " + str(error)) from error
        if response.status != 200:
            raise RemoteInferenceError("remote HTTP " + str(response.status) + ": " + content[:500].decode("utf8",errors="replace"))
        value = json.loads(content)
        if not isinstance(value, dict) or value.get("ok") is False:
            raise RemoteInferenceError("Invalid remote response")
        return value



def _bgra_to_jpeg(raw: bytes, width: int, height: int, quality: int) -> bytes:
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("remote policy requires Pillow to encode ERP frames") from error
    expected = width * height * 4
    if len(raw) != expected:
        raise ValueError(f"BGRA frame has {len(raw)} bytes; expected {expected}")
    quality = min(max(int(quality), 50), 100)
    image = Image.frombytes("RGBA", (width, height), raw, "raw", "BGRA")
    output = BytesIO()
    image.convert("RGB").save(output, format="JPEG", quality=quality, optimize=False)
    return output.getvalue()


def http_policy() -> RemoteHTTPPolicy:
    return RemoteHTTPPolicy()
