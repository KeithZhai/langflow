r"""Tests for the MongoDB Atlas knowledge base backend.

Two kinds of test live here:

* Unit tests that need no database: config, URI validation, SSRF gates.
* Integration tests against a real Atlas Local container. They skip unless
  ``LANGFLOW_TEST_MONGODB_ATLAS_URI`` is set. To run them locally::

      docker run -d -p 27017:27017 \
        -e MONGODB_INITDB_ROOT_USERNAME=lf -e MONGODB_INITDB_ROOT_PASSWORD=<pick one> \
        mongodb/mongodb-atlas-local
      export LANGFLOW_TEST_MONGODB_ATLAS_URI='mongodb://lf:<pass>@localhost:27017/?directConnection=true'

Numbers like (1.4) point to the MongoDB Atlas unhappy-path list in the plan.
"""

from __future__ import annotations

import os
from uuid import uuid4

import pytest
from lfx.base.knowledge_bases.backends import mongodb
from lfx.base.knowledge_bases.backends.mongodb import MongoDBBackend
from lfx.utils import ssrf_protection
from lfx.utils.ssrf_protection import SSRFProtectionError

ATLAS_URI = os.getenv("LANGFLOW_TEST_MONGODB_ATLAS_URI", "")
needs_atlas = pytest.mark.skipif(not ATLAS_URI, reason="set LANGFLOW_TEST_MONGODB_ATLAS_URI to an Atlas Local URI")


def make_backend(
    uri: str | None,
    *,
    source: str = "environment",
    db_name: str | None = None,
    kb_name: str = "kb",
    user_id=None,
    **config,
) -> MongoDBBackend:
    """A backend whose variable lookups return ``uri`` and ``db_name`` without a variable service."""
    backend = MongoDBBackend(kb_name, backend_config=config, user_id=user_id or uuid4())
    uri_variable = config.get("uri_variable") or mongodb.DEFAULT_URI_VARIABLE

    async def fake_lookup(name: str):
        if name == uri_variable and uri:
            return uri, source
        if name == mongodb.DEFAULT_DB_NAME_VARIABLE and db_name:
            return db_name, "environment"
        return None, "missing"

    backend.resolve_secret_with_source = fake_lookup  # type: ignore[method-assign]
    return backend


@pytest.fixture(autouse=True)
def _strict_ssrf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same SSRF settings on every machine, whatever the developer's env says."""
    monkeypatch.setenv("LANGFLOW_SSRF_PROTECTION_ENABLED", "true")
    for name in ("LANGFLOW_SSRF_ALLOWED_HOSTS", "LANGFLOW_KB_ALLOWED_HOSTS", "LANGFLOW_CONNECTOR_SSRF_ALLOW_LOOPBACK"):
        monkeypatch.delenv(name, raising=False)


# ---- PR 1: connection and config ------------------------------------------


class TestConfig:
    async def test_missing_uri_names_the_variable(self):  # 1.2
        result = await make_backend(None).test_connection()
        assert not result.ok
        assert "MONGODB_ATLAS_URI" in result.message
        assert "MONGODB_URI'" not in result.message

    async def test_custom_variable_name_is_used(self):
        result = await make_backend(None, uri_variable="MY_ATLAS").test_connection()
        assert "'MY_ATLAS'" in result.message

    @pytest.mark.parametrize("uri", ["http://cluster0.example.net", "cluster0.example.net", "postgres://u:p@h/db"])
    async def test_wrong_scheme_is_invalid(self, uri: str):  # 1.3
        result = await make_backend(uri).test_connection()
        assert not result.ok
        assert "invalid" in result.message
        assert "mongodb+srv://" in result.message

    async def test_malformed_uri_is_invalid_and_not_echoed(self):  # 1.3, 6.3
        uri = "mongodb://user:s3cret-pass@host:notaport/"  # pragma: allowlist secret
        result = await make_backend(uri).test_connection()
        assert not result.ok
        assert "invalid" in result.message
        assert "s3cret-pass" not in result.message

    async def test_db_name_defaults_to_langflow(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(mongodb, "validate_mongodb_uri", lambda *_: None)
        backend = make_backend("mongodb://db.example.com")
        await backend.ensure_ready()
        assert backend.store_location == ("db.example.com", "langflow")

    async def test_db_name_from_variable(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(mongodb, "validate_mongodb_uri", lambda *_: None)
        backend = make_backend("mongodb://u:p@db.example.com/?x=1", db_name="kbs")  # pragma: allowlist secret
        await backend.ensure_ready()
        # Two KBs on one cluster and database compare equal, and no credential leaks into the location.
        assert backend.store_location == ("db.example.com", "kbs")

    async def test_not_registered_yet(self):
        from lfx.base.knowledge_bases.backends.registry import create_backend

        with pytest.raises(ValueError, match="not registered"):
            create_backend("mongodb", "kb")


class TestDestinationPolicy:
    async def test_tenant_host_needs_allow_list(self):
        result = await make_backend("mongodb://db.example.com", source="variable").test_connection()
        assert not result.ok
        assert result.details["type"] == "SSRFProtectionError"
        assert "LANGFLOW_KB_ALLOWED_HOSTS" in result.message

    async def test_allow_listed_tenant_host_passes_gate_one(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("LANGFLOW_KB_ALLOWED_HOSTS", "db.example.com")
        monkeypatch.setattr(ssrf_protection, "resolve_hostname", lambda _h: ["93.184.216.34"])
        mongodb.validate_mongodb_uri("mongodb://db.example.com", "V", "variable")

    @pytest.mark.parametrize("host", ["169.254.169.254", "10.0.0.5"])
    async def test_internal_addresses_are_refused_even_from_env(self, host: str):
        with pytest.raises(SSRFProtectionError):
            mongodb.validate_mongodb_uri(f"mongodb://{host}:27017", "V", "environment")

    async def test_hostname_resolving_to_metadata_is_refused(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(ssrf_protection, "resolve_hostname", lambda _h: ["169.254.169.254"])
        with pytest.raises(SSRFProtectionError):
            mongodb.validate_mongodb_uri("mongodb://evil.example.com", "V", "environment")

    async def test_tenant_cannot_use_tls_file_options(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("LANGFLOW_KB_ALLOWED_HOSTS", "db.example.com")
        with pytest.raises(SSRFProtectionError, match="TLS file options"):
            mongodb.validate_mongodb_uri("mongodb://db.example.com/?tlsCAFile=/etc/passwd", "V", "variable")


@needs_atlas
class TestAtlasLocalConnection:
    async def test_connection_succeeds(self):
        backend = make_backend(ATLAS_URI, db_name="lf_test")
        try:
            result = await backend.test_connection()
        finally:
            await backend.teardown()
        assert result.ok, result.message
        assert "lf_test" in result.message

    async def test_wrong_password_says_auth_failed_without_secret(self, monkeypatch: pytest.MonkeyPatch):  # 1.4, 6.3
        from pymongo.uri_parser import parse_uri

        parsed = parse_uri(ATLAS_URI)
        if not parsed["username"]:
            pytest.skip("Atlas Local container runs without auth")
        bad_uri = ATLAS_URI.replace(f":{parsed['password']}@", ":wrong-pass-123@")
        logged: list[str] = []
        monkeypatch.setattr(mongodb.logger, "warning", lambda fmt, *a: logged.append(fmt % a))
        backend = make_backend(bad_uri)
        try:
            result = await backend.test_connection()
        finally:
            await backend.teardown()
        assert not result.ok
        assert "authentication failed" in result.message
        for text in (result.message, *logged):
            assert "wrong-pass-123" not in text

    async def test_unreachable_host_fails_fast(self, monkeypatch: pytest.MonkeyPatch):  # 1.5, 1.6, 1.7
        import time

        monkeypatch.setattr(mongodb, "SERVER_SELECTION_TIMEOUT_MS", 500)
        backend = make_backend("mongodb://127.0.0.1:1/?directConnection=true")
        start = time.monotonic()
        try:
            result = await backend.test_connection()
        finally:
            await backend.teardown()
        assert not result.ok
        assert "Network Access" in result.message
        assert time.monotonic() - start < 5
