"""Adapter sync exceptions, DTOs, Cosign cryptographic verification, and endpoint parsing."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final
from uuid import UUID

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from cryptography.hazmat.primitives.serialization import load_pem_public_key

logger = logging.getLogger(__name__)


DEFAULT_VLLM_ADMIN_ENDPOINT: Final[str] = "http://127.0.0.1:8001"
_FORBIDDEN_ADMIN_DB_ROLES: Final[frozenset[str]] = frozenset(
    {"postgres", "supabase_admin", "rdsadmin", "cloudsqlsuperuser"}
)
_SAFE_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ALLOWED_STORAGE_SCHEMES: Final[frozenset[str]] = frozenset({"gs", "s3", "memory"})


class AdapterSyncError(RuntimeError):
    """Base error raised by AdapterSyncSidecar."""


class AdapterStagingCapacityError(AdapterSyncError):
    """Raised fail-closed when staging filesystem free space is below required capacity."""


class AdapterVerificationError(AdapterSyncError):
    """Raised fail-closed when cartridge metadata, SHA-256, or LoRA policy checks fail."""


class CosignVerificationError(AdapterVerificationError):
    """Raised fail-closed when cosign cryptographic signature verification fails."""


class MultiPodAtomicLoadError(AdapterSyncError):
    """Raised when loading across all vLLM pods fails and rollback has been executed."""


@dataclass(frozen=True)
class LoadedPodCartridge:
    """Tracks a verified LoRA cartridge currently loaded across all vLLM pods."""

    tenant_id: UUID
    domain_id: str
    artifact_id: str
    weights_sha256: str
    base_model_revision_sha256: str
    staged_dir: Path
    pod_endpoints: tuple[str, ...]
    training_scope_ceiling: tuple[str, ...]
    lora_rank: int


@dataclass(frozen=True)
class AdapterSyncReport:
    """Summary of a single AdapterSyncSidecar reconciliation cycle."""

    tenant_id: UUID
    active_in_db: tuple[str, ...]
    loaded_artifacts: tuple[str, ...]
    newly_loaded: tuple[str, ...]
    unloaded_retired: tuple[str, ...]
    failed_artifacts: Mapping[str, str] = field(default_factory=dict)
    pod_count: int = 1


def sign_blob_for_cosign(
    private_key: Any, payload: bytes, *, as_sigstore_bundle: bool = False
) -> str:
    """Signs ``payload`` with ECDSA, Ed25519, or RSA, returning ``.sig`` or ``.bundle``."""
    if isinstance(private_key, ec.EllipticCurvePrivateKey):
        digest_alg: hashes.HashAlgorithm = (
            hashes.SHA384() if private_key.curve.key_size >= 384 else hashes.SHA256()
        )
        raw_sig = private_key.sign(payload, ec.ECDSA(digest_alg))
    elif isinstance(private_key, ed25519.Ed25519PrivateKey):
        raw_sig = private_key.sign(payload)
    elif isinstance(private_key, rsa.RSAPrivateKey):
        raw_sig = private_key.sign(payload, padding.PKCS1v15(), hashes.SHA256())
    else:
        raise TypeError(f"Unsupported private key type for cosign signing: {type(private_key)!r}")

    sig_b64 = base64.b64encode(raw_sig).decode("ascii")
    if not as_sigstore_bundle:
        return sig_b64

    sha256_b64 = base64.b64encode(hashlib.sha256(payload).digest()).decode("ascii")
    pub_der_b64 = base64.b64encode(
        private_key.public_key().public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).decode("ascii")
    bundle = {
        "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
        "verificationMaterial": {
            "publicKey": {
                "rawBytes": pub_der_b64,
            }
        },
        "messageSignature": {
            "messageDigest": {
                "algorithm": "SHA2_256",
                "digest": sha256_b64,
            },
            "signature": sig_b64,
        },
    }
    return json.dumps(bundle, separators=(",", ":"), sort_keys=True)


class CosignBlobVerifier:
    """Verifies ``cosign`` detached ``.sig`` & Sigstore ``.bundle`` signatures fail-closed."""

    def __init__(
        self,
        trusted_public_keys_pem: Mapping[str, str | bytes] | None = None,
        *,
        trusted_ca_certs_pem: Sequence[str | bytes] | None = None,
        cosign_binary: str | None = None,
        cosign_public_key_paths: Mapping[str, Path] | None = None,
    ) -> None:
        self._public_keys: dict[str, Any] = {}
        for key_id, raw_pem in (trusted_public_keys_pem or {}).items():
            pem_bytes = raw_pem.encode("utf-8") if isinstance(raw_pem, str) else bytes(raw_pem)
            self._public_keys[str(key_id)] = load_pem_public_key(pem_bytes)
        self._ca_certs: list[x509.Certificate] = []
        for raw_ca in trusted_ca_certs_pem or ():
            ca_bytes = raw_ca.encode("utf-8") if isinstance(raw_ca, str) else bytes(raw_ca)
            self._ca_certs.append(x509.load_pem_x509_certificate(ca_bytes))
        self._cosign_binary = cosign_binary
        self._cosign_key_paths = dict(cosign_public_key_paths or {})

    @property
    def has_trusted_keys(self) -> bool:
        return bool(
            self._public_keys or self._ca_certs or (self._cosign_binary and self._cosign_key_paths)
        )

    def _extract_leaf_key_from_bundle(self, bundle: Mapping[str, Any]) -> Any | None:
        ver_mat = bundle.get("verificationMaterial")
        if not isinstance(ver_mat, Mapping):
            return None

        pub_obj = ver_mat.get("publicKey")
        if isinstance(pub_obj, Mapping) and pub_obj.get("rawBytes"):
            try:
                embedded_der = base64.b64decode(str(pub_obj["rawBytes"]).strip(), validate=True)
                embedded_key = serialization.load_der_public_key(embedded_der)
            except Exception as exc:
                raise CosignVerificationError(
                    f"Malformed verificationMaterial.publicKey in bundle: {exc}"
                ) from exc
            if self._public_keys:
                trusted_ders = {
                    k.public_bytes(
                        encoding=serialization.Encoding.DER,
                        format=serialization.PublicFormat.SubjectPublicKeyInfo,
                    )
                    for k in self._public_keys.values()
                }
                if embedded_der not in trusted_ders:
                    raise CosignVerificationError(
                        "Bundle verificationMaterial.publicKey does not match any trusted key."
                    )
                return None
            if not self._ca_certs:
                return embedded_key

        if not self._ca_certs:
            return None
        raw_cert_b64 = ""
        cert_obj = ver_mat.get("certificate")
        if isinstance(cert_obj, Mapping):
            raw_cert_b64 = str(cert_obj.get("rawBytes") or "").strip()
        elif isinstance(ver_mat.get("x509CertificateChain"), Mapping):
            certs = ver_mat["x509CertificateChain"].get("certificates") or []
            if isinstance(certs, list) and certs and isinstance(certs[0], Mapping):
                raw_cert_b64 = str(certs[0].get("rawBytes") or "").strip()
        if not raw_cert_b64:
            return None
        try:
            leaf_der = base64.b64decode(raw_cert_b64, validate=True)
            leaf_cert = x509.load_der_x509_certificate(leaf_der)
        except Exception as exc:
            raise CosignVerificationError(f"Malformed X.509 certificate in bundle: {exc}") from exc

        now = datetime.now(UTC)
        if now < leaf_cert.not_valid_before_utc or now > leaf_cert.not_valid_after_utc:
            raise CosignVerificationError("Bundle X.509 signing certificate is outside validity.")

        for ca_cert in self._ca_certs:
            try:
                leaf_cert.verify_directly_issued_by(ca_cert)
                return leaf_cert.public_key()
            except Exception as exc:
                logger.debug(
                    "Bundle leaf certificate did not match CA candidate (%s)",
                    type(exc).__name__,
                )
                continue
        raise CosignVerificationError(
            "Bundle X.509 certificate is not signed by any trusted CA root."
        )

    def _extract_raw_signature_and_bundle_key(
        self, signature_text: str, payload: bytes
    ) -> tuple[bytes, Any | None]:
        cleaned = signature_text.strip()
        if not cleaned:
            raise CosignVerificationError("Missing or empty cosign signature.")

        if cleaned.startswith("{"):
            try:
                bundle = json.loads(cleaned)
            except json.JSONDecodeError as exc:
                raise CosignVerificationError(f"Malformed Sigstore JSON bundle: {exc}") from exc
            if not isinstance(bundle, Mapping):
                raise CosignVerificationError("Sigstore bundle root must be a JSON object.")
            msg_sig = bundle.get("messageSignature")
            if not isinstance(msg_sig, Mapping):
                raise CosignVerificationError("Sigstore bundle missing 'messageSignature' section.")
            msg_digest = msg_sig.get("messageDigest")
            if not isinstance(msg_digest, Mapping):
                raise CosignVerificationError(
                    "Sigstore bundle missing required 'messageDigest' object."
                )
            alg = str(msg_digest.get("algorithm") or "SHA2_256").upper()
            if alg not in {"SHA2_256", "SHA256"}:
                raise CosignVerificationError(
                    f"Unsupported Sigstore messageDigest algorithm: {alg!r}"
                )
            expected_digest_b64 = str(msg_digest.get("digest") or "").strip()
            actual_digest_b64 = base64.b64encode(hashlib.sha256(payload).digest()).decode("ascii")
            if not expected_digest_b64 or expected_digest_b64 != actual_digest_b64:
                raise CosignVerificationError(
                    "Sigstore bundle messageDigest mismatch against .safetensors payload."
                )
            raw_sig_b64 = str(msg_sig.get("signature") or "").strip()
            if not raw_sig_b64:
                raise CosignVerificationError("Sigstore bundle missing base64 'signature' field.")
            try:
                sig_bytes = base64.b64decode(raw_sig_b64, validate=True)
            except Exception as exc:
                raise CosignVerificationError(
                    f"Invalid base64 signature in Sigstore bundle: {exc}"
                ) from exc
            return sig_bytes, self._extract_leaf_key_from_bundle(bundle)

        try:
            return base64.b64decode(cleaned, validate=True), None
        except Exception as exc:
            raise CosignVerificationError(f"Invalid base64 cosign signature: {exc}") from exc

    def verify(
        self,
        payload: bytes,
        signature_text: str,
        *,
        key_id: str = "default",
    ) -> None:
        """Verifies ``signature_text`` over ``payload`` using ``key_id``; raises on any failure."""
        if not self.has_trusted_keys:
            raise CosignVerificationError(
                "No trusted cosign public keys configured; failing closed."
            )

        if self._cosign_binary and key_id in self._cosign_key_paths:
            key_path = self._cosign_key_paths[key_id]
            cleaned_sig = signature_text.strip()
            is_bundle = cleaned_sig.startswith("{")
            with tempfile.TemporaryDirectory(prefix="scout_cosign_") as tmp:
                tmp_dir = Path(tmp)
                blob_file = tmp_dir / "artifact.safetensors"
                sig_file = tmp_dir / ("artifact.bundle" if is_bundle else "artifact.sig")
                blob_file.write_bytes(payload)
                sig_file.write_text(cleaned_sig, encoding="utf-8")
                sig_flag = "--bundle" if is_bundle else "--signature"
                cmd = [
                    self._cosign_binary,
                    "verify-blob",
                    "--offline",
                    "--key",
                    str(key_path),
                    sig_flag,
                    str(sig_file),
                    str(blob_file),
                ]
                try:
                    proc = subprocess.run(
                        cmd, capture_output=True, text=True, check=False, timeout=15
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise CosignVerificationError(
                        f"cosign verify-blob execution failed ({type(exc).__name__}): {exc}"
                    ) from exc
                if proc.returncode != 0:
                    raise CosignVerificationError(
                        f"cosign verify-blob failed (exit {proc.returncode}): "
                        f"{proc.stderr or proc.stdout}"
                    )
                return

        sig_bytes, bundle_pub_key = self._extract_raw_signature_and_bundle_key(
            signature_text, payload
        )
        pub_key = bundle_pub_key if bundle_pub_key is not None else self._public_keys.get(key_id)
        if pub_key is None:
            raise CosignVerificationError(
                f"Untrusted or unknown cosign key_id '{key_id}'; known keys: "
                f"{sorted(self._public_keys)}"
            )
        try:
            if isinstance(pub_key, ec.EllipticCurvePublicKey):
                digest_alg: hashes.HashAlgorithm = (
                    hashes.SHA384() if pub_key.curve.key_size >= 384 else hashes.SHA256()
                )
                pub_key.verify(sig_bytes, payload, ec.ECDSA(digest_alg))
            elif isinstance(pub_key, ed25519.Ed25519PublicKey):
                pub_key.verify(sig_bytes, payload)
            elif isinstance(pub_key, rsa.RSAPublicKey):
                pub_key.verify(sig_bytes, payload, padding.PKCS1v15(), hashes.SHA256())
            else:
                raise CosignVerificationError(
                    f"Unsupported cosign public key algorithm: {type(pub_key).__name__}"
                )
        except InvalidSignature as exc:
            raise CosignVerificationError(
                f"Invalid cosign cryptographic signature for key_id '{key_id}'."
            ) from exc


def parse_vllm_endpoints_from_env(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Resolves vLLM pod endpoints from SCOUT_VLLM_ENDPOINTS or SCOUT_VLLM_ADMIN_ENDPOINT."""
    env = os.environ if environ is None else environ
    raw_multi = str(env.get("SCOUT_VLLM_ENDPOINTS") or "").strip()
    if raw_multi:
        parts = tuple(ep.strip() for ep in raw_multi.split(",") if ep.strip())
        if parts:
            return parts
    raw_single = str(env.get("SCOUT_VLLM_ADMIN_ENDPOINT") or "").strip()
    if raw_single:
        return (raw_single,)
    return (DEFAULT_VLLM_ADMIN_ENDPOINT,)
