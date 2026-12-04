from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


class EpisodeMediaWriter:
    """Persist public ERP observations as PNG frames and/or an H.264 video."""

    def __init__(
        self,
        output: Path,
        width: int,
        height: int,
        fps: float,
        save_frames: bool,
        save_video: bool,
    ) -> None:
        self.output = output
        self.width = width
        self.height = height
        self.fps = fps
        self.save_frames = save_frames
        self.save_video = save_video
        self.frames_dir = output / "frames"
        self.video_path = output / "panorama.mp4"
        self.process: subprocess.Popen[bytes] | None = None
        self.frame_count = 0

        if save_frames:
            self.frames_dir.mkdir(parents=True, exist_ok=False)
        if save_video:
            configured_ffmpeg = os.environ.get("PANO_FFMPEG")
            ffmpeg = (
                configured_ffmpeg
                if configured_ffmpeg and Path(configured_ffmpeg).is_file()
                else shutil.which("ffmpeg")
            )
            if not ffmpeg:
                raise RuntimeError(
                    "--save-video requires ffmpeg on PATH or PANO_FFMPEG"
                )
            encoder = os.environ.get("PANO_VIDEO_ENCODER", "libx264")
            encoder_options = (
                ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", "19", "-b:v", "0"]
                if encoder == "h264_nvenc"
                else ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
            )
            command = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "bgra",
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                *encoder_options,
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.video_path),
            ]
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def write(self, image: Any, frame: int, raw_bgra: bytes | None = None) -> None:
        raw = bytes(image.raw_data) if raw_bgra is None else raw_bgra
        expected = self.width * self.height * 4
        if len(raw) != expected:
            raise ValueError(
                f"frame {frame} has {len(raw)} BGRA bytes; expected {expected}"
            )
        if self.save_frames:
            frame_path = self.frames_dir / f"{frame:06d}.png"
            if raw_bgra is None:
                image.save_to_disk(str(frame_path))
            else:
                from PIL import Image

                frame_image = Image.frombytes(
                    "RGBA", (self.width, self.height), raw, "raw", "BGRA"
                )
                frame_image.save(frame_path)
        if self.process is not None:
            if self.process.stdin is None:
                raise RuntimeError("ffmpeg stdin is unavailable")
            try:
                self.process.stdin.write(raw)
            except BrokenPipeError as error:
                stderr = self._stderr_text()
                raise RuntimeError(f"ffmpeg stopped while encoding: {stderr}") from error
        self.frame_count += 1

    def close(self) -> dict[str, Any]:
        if self.process is not None:
            if self.process.stdin is not None:
                self.process.stdin.close()
            try:
                return_code = self.process.wait(timeout=120)
            except subprocess.TimeoutExpired as error:
                self.process.kill()
                self.process.wait()
                raise RuntimeError("ffmpeg did not finish within 120 seconds") from error
            if return_code != 0:
                raise RuntimeError(
                    f"ffmpeg exited with status {return_code}: {self._stderr_text()}"
                )
        artifacts: dict[str, Any] = {"rendered_frames": self.frame_count}
        if self.save_frames:
            artifacts["frames_dir"] = self.frames_dir.name
        if self.save_video:
            artifacts["video"] = self.video_path.name
            artifacts["video_fps"] = self.fps
        return artifacts

    def abort(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        if self.process.stdin is not None:
            self.process.stdin.close()
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def _stderr_text(self) -> str:
        if self.process is None or self.process.stderr is None:
            return "no encoder diagnostics"
        value = self.process.stderr.read().decode("utf-8", errors="replace").strip()
        return value or "no encoder diagnostics"
