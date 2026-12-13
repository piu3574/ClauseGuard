"""Safe local storage for original uploaded PDF files."""

from __future__ import annotations

import logging
from pathlib import Path
from uuid import UUID, uuid4

logger = logging.getLogger(__name__)


def _storage_root(storage_dir: Path) -> Path:
    root = Path(storage_dir)
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[2] / root
    return root.resolve()


def save_original_pdf(pdf_bytes: bytes, storage_dir: Path) -> str:
    """Persist bytes under a server-generated key and return that relative key."""
    root = _storage_root(storage_dir)
    root.mkdir(parents=True, exist_ok=True)

    # Exclusive creation prevents accidental overwrites, even in the unlikely
    # event of a UUID collision. The client filename is never used here.
    for _ in range(3):
        storage_key = f"{uuid4().hex}.pdf"
        target = root / storage_key
        try:
            with target.open("xb") as output:
                output.write(pdf_bytes)
                output.flush()
            return storage_key
        except FileExistsError:
            continue
        except Exception:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                logger.exception("Failed to remove partial PDF after a storage write error")
            raise

    raise FileExistsError("Could not allocate a unique PDF storage name.")


def remove_original_pdf(storage_key: str, storage_dir: Path) -> None:
    """Remove only a generated PDF key beneath the configured storage root."""
    try:
        parsed = UUID(Path(storage_key).stem)
    except (TypeError, ValueError, AttributeError):
        logger.error("Refusing to remove invalid PDF storage key")
        return

    if Path(storage_key).name != storage_key or Path(storage_key).suffix.lower() != ".pdf":
        logger.error("Refusing to remove invalid PDF storage key")
        return

    if storage_key != f"{parsed.hex}.pdf":
        logger.error("Refusing to remove invalid PDF storage key")
        return

    root = _storage_root(storage_dir)
    target = (root / f"{parsed.hex}.pdf").resolve()
    if root not in target.parents:
        logger.error("Refusing to remove PDF outside configured storage directory")
        return

    try:
        target.unlink(missing_ok=True)
    except OSError:
        logger.exception("Failed to remove uncommitted uploaded PDF")


def resolve_original_pdf(storage_key: str | None, storage_dir: Path) -> Path | None:
    """Resolve a stored generated key, rejecting traversal and out-of-root links."""
    if not isinstance(storage_key, str) or not storage_key.endswith(".pdf"):
        return None

    try:
        parsed = UUID(Path(storage_key).stem)
    except (TypeError, ValueError, AttributeError):
        return None

    # Only the exact canonical key format produced by save_original_pdf is valid.
    if storage_key != f"{parsed.hex}.pdf" or Path(storage_key).name != storage_key:
        return None

    root = _storage_root(storage_dir)
    try:
        candidate = (root / storage_key).resolve(strict=True)
    except (OSError, RuntimeError):
        return None

    if candidate.parent != root or not candidate.is_file():
        return None
    return candidate
