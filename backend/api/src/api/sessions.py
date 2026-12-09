"""POST /sessions: store raw keystroke sessions (spec 1, docs/specs/event-schema.md).

Storage follows the spec layout <source>/<user_id>/<session_id>.json, chosen with SESSION_STORE:
- "local" (default): under DATA_DIR, which defaults to the repo's data/ (gitignored)
- "s3": s3://$S3_BUCKET_NAME/sessions/<source>/<user_id>/<session_id>.json
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from capture import validate_session

router = APIRouter()

MAX_BODY_BYTES = 20 * 1024 * 1024
DEFAULT_DIR = Path(__file__).resolve().parents[4] / "data"
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def user_slug(user_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", user_id.strip()).strip("._")
    return slug[:64] or "unknown"


class LocalStore:
    def __init__(self, root: Path):
        self.root = root

    def exists(self, key: str) -> bool:
        return (self.root / key).exists()

    def put(self, key: str, body: bytes) -> str:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
        return str(path)


class S3Store:
    def __init__(self, bucket: str, prefix: str = "sessions/"):
        import boto3
        from botocore.client import Config

        self.client = boto3.client("s3", config=Config(signature_version="s3v4"))
        self.bucket, self.prefix = bucket, prefix

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=self.prefix + key)
            return True
        except ClientError:
            return False

    def put(self, key: str, body: bytes) -> str:
        self.client.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=body, ContentType="application/json")
        return f"s3://{self.bucket}/{self.prefix}{key}"


_store = None


def get_store():
    global _store
    if _store is None:
        kind = os.getenv("SESSION_STORE", "local").lower()
        if kind == "s3":
            bucket = os.getenv("S3_BUCKET_NAME")
            if not bucket:
                raise HTTPException(500, "SESSION_STORE=s3 but S3_BUCKET_NAME is not set")
            _store = S3Store(bucket)
        else:
            _store = LocalStore(Path(os.getenv("DATA_DIR", DEFAULT_DIR)))
    return _store


async def read_session(request: Request) -> dict:
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise HTTPException(413, "Session is too large")
    try:
        session = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(400, "Body must be JSON")
    errs = validate_session(session)
    if errs:
        raise HTTPException(422, {"message": "Invalid session", "errors": errs[:20]})
    return session


@router.post("/sessions")
async def post_session(request: Request):
    session = await read_session(request)
    sid = session["session_id"]
    if not _SESSION_ID.match(sid):
        raise HTTPException(422, "session_id may only use letters, digits, '-' and '_'")
    if session.get("source") != "site":
        raise HTTPException(422, 'source must be "site"')
    key = f"site/{user_slug(session['user_id'])}/{sid}.json"
    store = get_store()
    if store.exists(key):
        # Clients retry after timeouts; the first copy wins.
        return JSONResponse({"session_id": sid, "stored": False, "duplicate": True})
    session.setdefault("meta", {})["received_at"] = datetime.now(timezone.utc).isoformat()
    where = store.put(key, json.dumps(session, separators=(",", ":")).encode())
    return JSONResponse(
        status_code=201,
        content={"session_id": sid, "stored": True, "events": len(session["events"]), "location": where},
    )
