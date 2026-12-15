"""图片产物路由（W3.5 契约补齐）。

`sources` 事件里的 `thumb_url` 是 `/api/v1/images/{sha256}`。这个路由必须真的存在，
否则前端拿到的是一个 404——**契约里写了 URL 却不实现，比不写更糟**。

存储位置：默认指向视觉能力网关的产物库（内容寻址：`{root}/{sha[:2]}/{sha}.png`）。
用 `MIRA_IMAGE_DIR` 指定，例如网关的 `GV_STORE_DIR`。
未配置时明确返回 404 + `image-store-not-configured`，而不是假装成功。
"""

from __future__ import annotations

import os
import pathlib
import re

from fastapi import APIRouter, HTTPException, Response

router = APIRouter(prefix="/api/v1/images", tags=["images"])

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}

# 单张缩略图大小上限 (字节)。内容寻址产物理应很小; 不设上限时 read_bytes() 会把
# 任意大的文件整体读进内存 —— 一个被塞进产物目录的 GB 级文件即可打满进程内存。
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8MB


def _store_root() -> pathlib.Path | None:
    raw = os.environ.get("MIRA_IMAGE_DIR", "").strip()
    return pathlib.Path(raw) if raw else None


@router.get("/{asset_id}")
def get_image(asset_id: str) -> Response:
    # 规范化: 校验与拼路径必须用**同一个**值。旧实现用 asset_id.lower() 校验却用原值拼路径,
    # 大写 hex 在大小写敏感的文件系统 (Linux) 上必然 404 —— 校验通过却永远取不到图。
    norm = asset_id.lower()
    if not _SHA256.match(norm):
        raise HTTPException(status_code=400, detail="bad-asset-id")
    root = _store_root()
    if root is None:
        raise HTTPException(status_code=404, detail="image-store-not-configured")

    path = root / norm[:2] / f"{norm}.png"
    try:
        root_resolved = root.resolve()
        path_resolved = path.resolve()
    except OSError as e:  # noqa: BLE001 — resolve 失败按不存在处理, 不暴露内部路径
        raise HTTPException(status_code=404, detail="asset-not-found") from e
    # 符号链接逃逸防护: 产物目录里的软链可能指向根目录之外, resolve 后必须仍在根内。
    if not path_resolved.is_relative_to(root_resolved):
        raise HTTPException(status_code=404, detail="asset-not-found")
    if not path_resolved.is_file():
        raise HTTPException(status_code=404, detail="asset-not-found")

    try:
        size = path_resolved.stat().st_size
    except OSError as e:  # noqa: BLE001
        raise HTTPException(status_code=404, detail="asset-not-found") from e
    if size > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="asset-too-large")

    return Response(content=path_resolved.read_bytes(), media_type="image/png", headers=_IMMUTABLE)
