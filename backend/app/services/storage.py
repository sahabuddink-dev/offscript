"""Private Supabase Storage adapter with transparent local-disk fallback."""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

DEFAULT_STORAGE_DIR = Path(__file__).resolve().parents[3] / "storage" / "documents"


def supabase_storage_enabled() -> bool:
    return bool(_supabase_url() and _supabase_key())


def _supabase_url() -> str:
    return os.getenv("SUPABASE_URL", "").strip().rstrip("/")


def _supabase_key() -> str:
    return (
        os.getenv("SUPABASE_SECRET_KEY", "").strip()
        or os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    )


def _supabase_bucket() -> str:
    return os.getenv("SUPABASE_STORAGE_BUCKET", "documents").strip() or "documents"


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    key = _supabase_key()
    headers = {
        "Authorization": f"Bearer {key}",
        "apikey": key,
    }
    if extra:
        headers.update(extra)
    return headers


def parse_supabase_uri(file_path: str | None) -> tuple[str, str] | None:
    if not file_path or not file_path.startswith("supabase://"):
        return None
    remainder = file_path[len("supabase://") :]
    bucket, _, object_key = remainder.partition("/")
    if not bucket or not object_key:
        return None
    return bucket, object_key


def upload_to_supabase(
    local_path: Path,
    object_key: str,
    *,
    content_type: str = "application/octet-stream",
    bucket: str | None = None,
) -> str:
    target_bucket = bucket or _supabase_bucket()
    url = f"{_supabase_url()}/storage/v1/object/{target_bucket}/{object_key}"
    with local_path.open("rb") as fh:
        resp = requests.post(
            url,
            data=fh,
            headers=_headers({"Content-Type": content_type, "x-upsert": "true"}),
            timeout=60,
        )
    resp.raise_for_status()
    return f"supabase://{target_bucket}/{object_key}"


def _is_not_found(resp: requests.Response) -> bool:
    if resp.status_code == 404:
        return True
    if resp.status_code == 400:
        body = resp.text.lower()
        return "not_found" in body or "object not found" in body
    return False


def download_from_supabase(file_path: str) -> bytes:
    parsed = parse_supabase_uri(file_path)
    if parsed is None:
        raise FileNotFoundError(f"Invalid Supabase storage path: {file_path}")
    bucket, object_key = parsed
    url = f"{_supabase_url()}/storage/v1/object/authenticated/{bucket}/{object_key}"
    resp = requests.get(url, headers=_headers(), timeout=60)
    if _is_not_found(resp):
        raise FileNotFoundError(f"Object not found in Supabase Storage: {file_path}")
    resp.raise_for_status()
    return resp.content


def delete_from_supabase(file_path: str) -> None:
    parsed = parse_supabase_uri(file_path)
    if parsed is None:
        return
    bucket, object_key = parsed
    url = f"{_supabase_url()}/storage/v1/object/{bucket}/{object_key}"
    resp = requests.delete(url, headers=_headers(), timeout=30)
    if _is_not_found(resp):
        return
    resp.raise_for_status()


@contextmanager
def open_stored_document(
    stored_filename: str,
    file_path: str | None = None,
    *,
    storage_dir: Path = DEFAULT_STORAGE_DIR,
) -> Iterator[Path]:
    """Yield a readable local Path, downloading from Supabase Storage to a temp file if needed."""
    parsed = parse_supabase_uri(file_path)
    if parsed is not None:
        data = download_from_supabase(file_path or "")
        suffix = Path(stored_filename).suffix
        with NamedTemporaryFile(prefix="offscript-dl-", suffix=suffix) as tmp:
            tmp.write(data)
            tmp.flush()
            yield Path(tmp.name)
        return

    local_path = (storage_dir / stored_filename).resolve()
    if not local_path.is_file():
        raise FileNotFoundError(f"Stored document file is missing: {local_path}")
    yield local_path
