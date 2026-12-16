"""MongoDB Atlas Vector Search backend for Knowledge Bases.

Like OpenSearch, ``backend_config`` holds variable *names*, never secrets. Each
name is looked up as a Langflow variable first, then as a server env var:

* ``uri_variable``: the connection string. Default ``MONGODB_ATLAS_URI``.
  (Not ``MONGODB_URI``: that name is reserved and blocked from tenant lookups.)
* ``db_name_variable``: the database name. Default ``MONGODB_ATLAS_DB_NAME``,
  and ``langflow`` when that is unset too.

Each knowledge base gets its own collection and vector search index.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlsplit

from lfx.base.knowledge_bases.backends.base import BackendType, BaseVectorStoreBackend, TestConnectionResult
from lfx.base.knowledge_bases.backends.destination_policy import enforce_kb_destination
from lfx.log.logger import logger
from lfx.utils.ssrf_protection import SSRFProtectionError, validate_connector_hostname_for_ssrf

if TYPE_CHECKING:
    from langchain_core.vectorstores import VectorStore

DEFAULT_URI_VARIABLE = "MONGODB_ATLAS_URI"
DEFAULT_DB_NAME_VARIABLE = "MONGODB_ATLAS_DB_NAME"
DEFAULT_DB_NAME = "langflow"
# Give up after 5 s, so a paused cluster or a blocked IP fails fast instead of hanging.
SERVER_SELECTION_TIMEOUT_MS = 5_000
# URI options that make pymongo read files on the server. A tenant must not set them.
_FILE_OPTIONS = frozenset({"tlscafile", "tlscertificatekeyfile", "tlscrlfile"})
# Atlas answers a wrong user or password with one of these codes.
_AUTH_FAILED_CODES = frozenset({18, 8000})


def read_mongodb_uri_from_env() -> str | None:
    """The deployment-level connection string, or None when MongoDB Atlas isn't set up."""
    import os

    return os.getenv(DEFAULT_URI_VARIABLE, "").strip() or None


def validate_mongodb_uri(uri: str, uri_variable: str, uri_source: str) -> None:
    """Refuse a connection string that is malformed or points somewhere it must not.

    Blocking (an SRV URI does a DNS lookup), so run it off the event loop. Errors
    never repeat the URI, because it holds the password.
    """
    from pymongo.errors import ConfigurationError
    from pymongo.uri_parser import parse_uri

    invalid = f"MongoDB connection string from variable {uri_variable!r} is invalid."
    if not uri.startswith(("mongodb://", "mongodb+srv://")):
        msg = f"{invalid} It must start with mongodb+srv:// or mongodb://."
        raise ValueError(msg)
    options = {key.casefold() for key, _ in parse_qsl(uri.partition("?")[2].replace(";", "&"))}
    if uri_source != "environment" and options & _FILE_OPTIONS:
        msg = f"{invalid} TLS file options read server files and are only allowed in a server env var."
        raise SSRFProtectionError(msg)
    # Gate 1: a host a tenant wrote must be on LANGFLOW_KB_ALLOWED_HOSTS (see destination_policy).
    seed = urlsplit(uri).hostname or ""
    enforce_kb_destination(f"mongodb://{seed}", source=uri_source, description=f"Langflow variable {uri_variable!r}")
    try:
        nodes = parse_uri(uri)["nodelist"]  # resolves SRV records into the real hosts
    except (ConfigurationError, ValueError) as exc:  # bad URI, bad port, or a failed SRV lookup
        raise ValueError(invalid) from exc
    # Gate 2: no node may be a private, loopback or cloud-metadata address (SSRF).
    for host, _port in nodes:
        validate_connector_hostname_for_ssrf(host)


class MongoDBBackend(BaseVectorStoreBackend):
    """MongoDB Atlas Vector Search as a Langflow KB backend."""

    backend_type = BackendType.MONGODB

    async def _resolve_secrets(self) -> None:
        """Resolve and check the connection string and database name. Runs once, in ``ensure_ready``."""
        uri_variable = self.backend_config.get("uri_variable") or DEFAULT_URI_VARIABLE
        uri, source = await self.resolve_secret_with_source(uri_variable)
        if not uri:
            msg = f"MongoDB Atlas needs the {uri_variable!r} Langflow variable (or env var) set to a connection string."
            raise ValueError(msg)
        await asyncio.to_thread(validate_mongodb_uri, uri.strip(), uri_variable, source)
        db_variable = self.backend_config.get("db_name_variable") or DEFAULT_DB_NAME_VARIABLE
        self._uri = uri.strip()
        self._db_name = await self.resolve_secret(db_variable) or DEFAULT_DB_NAME
        self._client: Any = None

    @property
    def store_location(self) -> tuple[Any, ...]:
        """The cluster host and database. Never includes credentials."""
        return (urlsplit(self._uri).hostname, self._db_name)

    def _get_client(self) -> Any:
        """Build the async client on first use. Connecting happens lazily, on the first command."""
        if self._client is None:
            from pymongo import AsyncMongoClient

            self._client = AsyncMongoClient(
                self._uri, serverSelectionTimeoutMS=SERVER_SELECTION_TIMEOUT_MS, appname="langflow-kb"
            )
        return self._client

    def _build_vector_store(self) -> VectorStore:
        msg = "MongoDB Atlas reads and writes are not available in this build yet."
        raise NotImplementedError(msg)

    async def test_connection(self) -> TestConnectionResult:
        """Ping the cluster and list the database's collections, with a plain-words error on failure."""
        try:
            await self.ensure_ready()
            await self._get_client()[self._db_name].list_collection_names()
        except Exception as exc:  # noqa: BLE001 — every failure becomes a result, never a 500
            # The raw error goes to the server log only. pymongo never puts the password in it.
            logger.warning("MongoDB Atlas test connection failed: %s: %s", type(exc).__name__, exc)
            return TestConnectionResult(
                ok=False, message=explain_connection_error(exc), details={"type": type(exc).__name__}
            )
        return TestConnectionResult(ok=True, message=f"Connected to MongoDB Atlas database {self._db_name!r}")

    async def teardown(self) -> None:
        """Close the client's connection pool."""
        client, self._client = getattr(self, "_client", None), None
        if client is not None:
            await client.close()
        self._vector_store = None


def explain_connection_error(exc: Exception) -> str:
    """Turn a connection failure into a message that is safe to show and says what to fix."""
    if isinstance(exc, ValueError):  # our own config and SSRF messages, already safe
        return str(exc)
    if isinstance(exc, ImportError):  # checked before the import below, which would fail the same way
        return "MongoDB Atlas needs the pymongo package. Install Langflow's 'mongodb' extra."
    from pymongo.errors import OperationFailure, ServerSelectionTimeoutError

    if isinstance(exc, OperationFailure) and exc.code in _AUTH_FAILED_CODES:
        return "MongoDB Atlas authentication failed. Check the user name and password in the connection string."
    if isinstance(exc, ServerSelectionTimeoutError):
        return (
            "Could not reach the MongoDB Atlas cluster. Check that it isn't paused and that this "
            "server's IP address is on the Atlas Network Access list."
        )
    return "MongoDB Atlas connection failed. See the server log for details."
