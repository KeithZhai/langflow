"""MongoDB Atlas Vector Search backend for Knowledge Bases.

Like OpenSearch, ``backend_config`` holds variable *names*, never secrets. Each
name is looked up as a Langflow variable first, then as a server env var:

* ``uri_variable``: the connection string. Default ``MONGODB_ATLAS_URI``.
  (Not ``MONGODB_URI``: that name is reserved and blocked from tenant lookups.)
* ``db_name_variable``: the database name. Default ``MONGODB_ATLAS_DB_NAME``,
  and ``langflow`` when that is unset too.
* ``similarity``: ``cosine`` (default), ``euclidean`` or ``dotProduct``.
* ``collection_name``: superuser-only override, like OpenSearch's ``index_name``.

Each knowledge base gets its own collection (owner-scoped ``lf_<hash>``, so two
users' same-named KBs never share one) and its own vector search index. Each
chunk is stored as ``{_id, text, embedding, metadata}``.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qsl, urlsplit

from lfx.base.knowledge_bases.backends.base import (
    METADATA_KEY_JOB_ID,
    BackendConfigurationError,
    BackendType,
    BaseVectorStoreBackend,
    IngestedDocument,
    TestConnectionResult,
)
from lfx.base.knowledge_bases.backends.destination_policy import enforce_kb_destination
from lfx.base.knowledge_bases.backends.naming import resolve_storage_name
from lfx.log.logger import logger
from lfx.utils.ssrf_protection import SSRFProtectionError, validate_connector_hostname_for_ssrf

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from langchain_core.documents import Document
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
_UNAUTHORIZED_CODE = 13

INDEX_NAME = "lf_vector_index"
EMBEDDING_FIELD = "embedding"
# Metadata keys a search or delete can filter on. Atlas only filters on fields the
# index declares, so the memory base keys must be here from the start.
FILTER_FIELDS = (METADATA_KEY_JOB_ID, "session_id", "end_user_id", "flow_id")
# Langflow's metric names for each Atlas similarity.
_METRICS = {"cosine": "cosine", "euclidean": "l2", "dotProduct": "inner_product"}
# Chunks per bulk write. Small enough that a retry after a dropped connection is cheap.
WRITE_BATCH_SIZE = 500
# Out of disk on a dedicated cluster. A shared tier says "over your space quota" with
# Atlas's generic 8000 instead, which it also uses for throttling, so the text decides.
_OUT_OF_DISK_CODE = 14031
# The server's "document over 16 MB" (BSONObjectTooLarge); pymongo raises DocumentTooLarge when it sees it first.
_TOO_LARGE_CODE = 10334
# $vectorSearch looks at this many candidates per result (Atlas recommends 10-20x),
# capped at Atlas's maximum of 10,000.
CANDIDATES_PER_RESULT = 20
MAX_CANDIDATES = 10_000
# Atlas builds an index in the background. Wait this long on the first upload before writing anyway.
INDEX_READY_TIMEOUT_S = 60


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
    # A deploy stages chunks in a hidden collection of its own (collection_name reads staging_token).
    supports_staging = True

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
        """The cluster host, database and collection. Never includes credentials."""
        return (urlsplit(self._uri).hostname, self._db_name, self.collection_name)

    @property
    def collection_name(self) -> str:
        """This KB's own collection: owner-scoped, or a staging copy's hidden one."""
        if self.staging_token:
            return self._staging_name()
        return resolve_storage_name(
            kb_name=self.kb_name,
            owner_id=self._coerce_user_uuid(),
            override=self.backend_config.get("collection_name"),
            override_key="collection_name",
            backend="MongoDBBackend",
            storage="collection",
        )

    @property
    def _similarity(self) -> str:
        similarity = self.backend_config.get("similarity") or "cosine"
        if similarity not in _METRICS:
            msg = f"MongoDB Atlas similarity must be one of {', '.join(_METRICS)}; got {similarity!r}."
            raise ValueError(msg)
        return similarity

    @property
    def distance_metric(self) -> str:
        """The metric a new index gets. ``get_distance_metric`` reads an existing one."""
        return _METRICS[self._similarity]

    async def get_distance_metric(self) -> str:
        """The metric of the index Atlas actually holds, falling back to the config."""
        await self.ensure_ready()
        vector = await self._index_vector_field()
        return _METRICS.get(vector["similarity"], vector["similarity"]) if vector else self.distance_metric

    def _collection(self) -> Any:
        return self._get_client()[self._db_name][self.collection_name]

    async def _index_vector_field(self) -> dict[str, Any] | None:
        """The vector field of this KB's index, or None if the index doesn't exist yet."""
        async for index in await self._collection().list_search_indexes(INDEX_NAME):
            definition = index.get("latestDefinition") or {}
            return next((f for f in definition.get("fields", []) if f.get("type") == "vector"), None)
        return None

    async def ensure_index(self, dimension: int) -> None:
        """Create this KB's collection and vector index on the first upload. Safe to call again.

        Like OpenSearch and Postgres, the index waits for the first upload because only
        then is the embedding dimension known. When Atlas refuses (no rights, or the
        tier's index limit), the user sees a short message and the raw error is logged.
        """
        if getattr(self, "_index_dimension", None) == dimension:
            return
        if self.staging_token:
            # Nothing searches a staging collection, so it gets no index: an index there
            # would only use up the tier's index quota. The collection appears on first write.
            self._index_dimension = dimension
            return
        from pymongo.errors import CollectionInvalid, OperationFailure
        from pymongo.operations import SearchIndexModel

        await self.ensure_ready()
        vector = await self._index_vector_field()
        if vector is None:
            fields = [
                {"type": "vector", "path": EMBEDDING_FIELD, "numDimensions": dimension, "similarity": self._similarity},
                *({"type": "filter", "path": f"metadata.{key}"} for key in FILTER_FIELDS),
            ]
            model = SearchIndexModel(definition={"fields": fields}, name=INDEX_NAME, type="vectorSearch")
            try:
                with contextlib.suppress(CollectionInvalid):  # another upload created it first
                    await self._get_client()[self._db_name].create_collection(self.collection_name)
                await self._collection().create_search_index(model)
            except OperationFailure as exc:
                logger.error("MongoDB Atlas refused the vector index for KB %s: %s", self.kb_name, exc)
                if exc.code == _UNAUTHORIZED_CODE:
                    msg = "The MongoDB Atlas user can't create collections or search indexes. It needs readWrite."
                else:
                    msg = "MongoDB Atlas refused to create the vector index for this knowledge base."
                raise BackendConfigurationError(msg) from exc
            await self._wait_until_queryable()
        elif vector["numDimensions"] != dimension:
            msg = (
                f"Knowledge base {self.kb_name!r} was built with {vector['numDimensions']}-dimension embeddings, "
                f"but the current model makes {dimension}. Use the original embedding model or a new knowledge base."
            )
            raise BackendConfigurationError(msg)
        self._index_dimension = dimension

    async def _wait_until_queryable(self) -> None:
        """Poll until Atlas can search the new index, up to ``INDEX_READY_TIMEOUT_S``."""
        deadline = time.monotonic() + INDEX_READY_TIMEOUT_S
        while time.monotonic() < deadline:
            async for index in await self._collection().list_search_indexes(INDEX_NAME):
                if index.get("queryable"):
                    return
            await asyncio.sleep(1)
        # Not fatal: writes work while the index builds, and search says "still indexing".
        logger.warning("MongoDB Atlas index for KB %s is still building after %ss", self.kb_name, INDEX_READY_TIMEOUT_S)

    def _get_client(self) -> Any:
        """Build the async client on first use. Connecting happens lazily, on the first command."""
        if self._client is None:
            from pymongo import AsyncMongoClient

            self._client = AsyncMongoClient(
                self._uri, serverSelectionTimeoutMS=SERVER_SELECTION_TIMEOUT_MS, appname="langflow-kb"
            )
        return self._client

    def _build_vector_store(self) -> VectorStore:
        # This backend talks to Atlas through pymongo directly and overrides every method
        # that would use a LangChain store, so there is no store to build.
        msg = "MongoDBBackend has no LangChain vector store; use the backend's own methods."
        raise NotImplementedError(msg)

    async def add_documents(self, docs: list[Document]) -> int | None:
        """Embed ``docs`` and upsert them. Returns how many chunks were new."""
        if not docs:
            return 0
        await self.ensure_ready()
        if self.embedding_function is None:
            msg = "An embedding function is required to add documents to MongoDB Atlas."
            raise ValueError(msg)
        vectors = await self.embedding_function.aembed_documents([doc.page_content for doc in docs])
        embedded = [
            IngestedDocument(id=doc.id, content=doc.page_content, metadata=doc.metadata, embedding=list(vector))
            for doc, vector in zip(docs, vectors, strict=True)
        ]
        await self.add_embedded_documents(embedded)
        return self._last_upserted

    async def _write_embedded(self, ids: list[str], docs: list[IngestedDocument]) -> None:
        """Upsert chunks by id, so writing the same chunk twice (a retry, a re-ingest) never duplicates it."""
        from pymongo import ReplaceOne
        from pymongo.errors import BulkWriteError, DocumentTooLarge, OperationFailure

        await self.ensure_index(len(docs[0].embedding or ()))
        self._last_upserted = 0
        for start in range(0, len(docs), WRITE_BATCH_SIZE):
            ops = [
                ReplaceOne(
                    {"_id": chunk_id},
                    {"text": doc.content, EMBEDDING_FIELD: doc.embedding, "metadata": doc.metadata or {}},
                    upsert=True,
                )
                for chunk_id, doc in zip(
                    ids[start : start + WRITE_BATCH_SIZE], docs[start : start + WRITE_BATCH_SIZE], strict=False
                )
            ]
            try:
                # Unordered: one bad chunk doesn't stop the rest of the batch.
                result = await self._collection().bulk_write(ops, ordered=False)
            except (BulkWriteError, DocumentTooLarge, OperationFailure) as exc:
                if (permanent := self._write_error(exc)) is None:
                    raise  # transient: the ingestion helper retries it
                raise permanent from exc
            self._last_upserted += result.upserted_count

    def _write_error(self, exc: Exception) -> BackendConfigurationError | None:
        """Map a permanent write failure to a short BackendConfigurationError, or None to retry it.

        Network drops and throttling are left as they are, so the ingestion helper's backoff
        retries them; upserts by id make those retries safe. Atlas's raw text goes to the log only.
        """
        from pymongo.errors import BulkWriteError, DocumentTooLarge

        codes = (
            {e.get("code") for e in exc.details.get("writeErrors", [])} if isinstance(exc, BulkWriteError) else set()
        )
        codes.add(getattr(exc, "code", None))
        if isinstance(exc, DocumentTooLarge) or _TOO_LARGE_CODE in codes:
            msg = "A chunk is larger than MongoDB's 16 MB document limit. Use a smaller chunk size."
        elif _OUT_OF_DISK_CODE in codes or "space quota" in str(exc).lower():
            msg = "MongoDB Atlas refused the write: the cluster's storage is full."
        elif _UNAUTHORIZED_CODE in codes:
            msg = "The MongoDB Atlas user can't write to this database. It needs readWrite."
        else:
            return None
        logger.error("MongoDB Atlas write failed for KB %s: %s", self.kb_name, exc)
        return BackendConfigurationError(msg)

    def normalize_score(self, score: float) -> float:
        """Atlas's vectorSearchScore is already higher-is-better (0 to 1 for cosine)."""
        return float(score)

    async def similarity_search(
        self,
        query: str,
        k: int,
        *,
        filter: dict[str, Any] | None = None,  # noqa: A002 — matches the base class
        with_scores: bool = False,
    ) -> list[tuple[Document, float]]:
        """Search with ``$vectorSearch``. Filters on indexed keys run inside the search, others after it."""
        from langchain_core.documents import Document

        await self.ensure_ready()
        if self.embedding_function is None:
            msg = "An embedding function is required to search MongoDB Atlas."
            raise ValueError(msg)
        indexed, other = _translate_where(filter or {})
        vector_field = await self._queryable_vector_field()
        if vector_field is None or k < 1:
            return []  # nothing uploaded yet, so there's no index and nothing to find
        query_vector = await self.embedding_function.aembed_query(query)
        if len(query_vector) != vector_field["numDimensions"]:
            msg = (
                f"Knowledge base {self.kb_name!r} holds {vector_field['numDimensions']}-dimension embeddings, "
                f"but the current model makes {len(query_vector)}."
            )
            raise BackendConfigurationError(msg)
        # A filter applied after the search can drop results, so fetch more and trim to k at the end.
        limit = min(k * CANDIDATES_PER_RESULT, MAX_CANDIDATES) if other else k
        search: dict[str, Any] = {
            "index": INDEX_NAME,
            "path": EMBEDDING_FIELD,
            "queryVector": list(query_vector),
            "numCandidates": min(max(limit, k * CANDIDATES_PER_RESULT), MAX_CANDIDATES),
            "limit": limit,
        }
        if indexed:
            search["filter"] = indexed
        pipeline = [
            {"$vectorSearch": search},
            *([{"$match": other}] if other else []),
            {"$limit": k},
            {"$project": {EMBEDDING_FIELD: 0, "score": {"$meta": "vectorSearchScore"}}},
        ]
        rows = await (await self._collection().aggregate(pipeline)).to_list()
        return [
            (
                Document(id=r["_id"], page_content=r.get("text", ""), metadata=r.get("metadata", {})),
                r["score"] if with_scores else 0.0,
            )
            for r in rows
        ]

    async def _queryable_vector_field(self) -> dict[str, Any] | None:
        """The index's vector field once Atlas can search it. None when there's no index yet."""
        async for index in await self._collection().list_search_indexes(INDEX_NAME):
            if not index.get("queryable"):
                # Atlas builds indexes in the background: say so instead of returning a silent empty result.
                msg = "MongoDB Atlas is still indexing this knowledge base. Try the search again in a minute."
                raise RuntimeError(msg)
            fields = (index.get("latestDefinition") or {}).get("fields", [])
            return next((f for f in fields if f.get("type") == "vector"), None)
        if await self._collection().find_one({}, {"_id": 1}) is not None:
            # Chunks but no index: someone deleted it in the Atlas UI. The next upload rebuilds it.
            logger.error("MongoDB Atlas vector index is missing for KB %s", self.kb_name)
            msg = "This knowledge base's vector index is missing in MongoDB Atlas. Upload a file to rebuild it."
            raise BackendConfigurationError(msg)
        return None

    async def delete_by(self, where: dict[str, Any]) -> None:
        """Delete the chunks matching a flat filter: one ingestion job, one session, one end user."""
        if not where:
            return  # an empty filter would delete everything; that's delete_collection's job
        await self.ensure_ready()
        indexed, other = _translate_where(where)
        await self._collection().delete_many({**indexed, **other})

    async def count(self) -> int:
        """Number of chunks. A KB nothing was uploaded to has no collection and counts 0."""
        await self.ensure_ready()
        return await self._collection().count_documents({})

    async def read_only_count(self) -> int | None:
        """Like ``count`` but None when the collection doesn't exist. Never creates anything."""
        await self.ensure_ready()
        names = await self._get_client()[self._db_name].list_collection_names(filter={"name": self.collection_name})
        return await self.count() if names else None

    async def storage_size_bytes(self) -> int:
        """Disk used by the chunks plus their regular indexes, as Atlas reports it. 0 if unknown."""
        await self.ensure_ready()
        try:
            stats = await self._get_client()[self._db_name].command("collStats", self.collection_name)
        except Exception as exc:  # noqa: BLE001 — a size is informational; never fail a page over it
            logger.debug("MongoDB Atlas collStats failed for KB %s: %s", self.kb_name, exc)
            return 0
        return int(stats.get("storageSize", 0)) + int(stats.get("totalIndexSize", 0))

    async def delete_collection(self) -> None:
        """Drop this KB's collection. Atlas drops its vector index with it, leaving nothing behind."""
        await self.ensure_ready()
        await self._collection().drop()
        self._index_dimension = None  # a later upload must build a fresh index

    # These two return ``_stream``'s generator itself rather than wrapping it in another
    # ``async for``: a wrapper's close would not reach the inner generator, and its cursor
    # would stay open on the server until garbage collection.
    def iter_documents(
        self, *, batch_size: int = 5000, include_embeddings: bool = False
    ) -> AsyncIterator[list[IngestedDocument]]:
        """Stream every chunk in batches, so a large KB is never loaded into memory at once."""
        return self._stream({}, batch_size=batch_size, include_embeddings=include_embeddings)

    def iter_job_documents(
        self, job_id: str | None, *, batch_size: int = 5000, after_id: str | None = None
    ) -> AsyncIterator[list[IngestedDocument]]:
        """Stream one job's chunks (every chunk when ``job_id`` is None) with vectors, in ``_id`` order.

        ``after_id`` resumes after the last chunk a copy already handled. Sorting by ``_id``
        uses the collection's built-in index and gives the same order on every run.
        """
        query: dict[str, Any] = {} if job_id is None else {f"metadata.{METADATA_KEY_JOB_ID}": str(job_id)}
        if after_id is not None:
            query["_id"] = {"$gt": after_id}
        return self._stream(query, batch_size=batch_size, include_embeddings=True)

    async def count_job(self, job_id: str) -> int:
        """How many chunks one ingestion job wrote."""
        await self.ensure_ready()
        return await self._collection().count_documents({f"metadata.{METADATA_KEY_JOB_ID}": str(job_id)})

    async def _stream(
        self, query: dict[str, Any], *, batch_size: int, include_embeddings: bool
    ) -> AsyncIterator[list[IngestedDocument]]:
        """Read ``query``'s chunks in ``_id`` order, ``batch_size`` at a time, through one server cursor."""
        await self.ensure_ready()
        projection = None if include_embeddings else {EMBEDDING_FIELD: 0}
        cursor = self._collection().find(query, projection, batch_size=batch_size).sort("_id", 1)
        try:
            batch: list[IngestedDocument] = []
            async for row in cursor:
                batch.append(
                    IngestedDocument(
                        id=row["_id"],
                        content=row.get("text", ""),
                        metadata=row.get("metadata", {}),
                        embedding=row.get(EMBEDDING_FIELD) if include_embeddings else None,
                    )
                )
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch
        finally:
            # Runs when the caller stops early or is cancelled too, so the server cursor never lingers.
            await cursor.close()

    def staging(self, token: str) -> MongoDBBackend:
        """The base class's staging copy, typed as this class."""
        return cast("MongoDBBackend", super().staging(token))

    async def merge_staging(self, token: str, *, limit: int | None = None) -> int:
        """Move one deploy's staged chunks into this live collection with ``$merge``, then drop staging.

        ``$merge`` runs inside Atlas, so no chunk passes through Langflow. Upserting by ``_id``
        makes a rerun safe. Without ``limit`` everything moves in one step; with it, the
        ``limit`` lowest ids move and leave staging, and staging is dropped once empty.
        """
        if limit is not None and limit < 1:
            msg = f"limit must be at least 1, got {limit}"
            raise ValueError(msg)
        await self.ensure_ready()
        staged = self.staging(token)
        source = self._get_client()[self._db_name][staged.collection_name]
        ids: list[Any] = []
        if limit is not None:
            ids = [d["_id"] async for d in source.find({}, {"_id": 1}, sort=[("_id", 1)], limit=limit)]
        if not await self._merge_into_live(source, {"_id": {"$in": ids}} if limit is not None else None):
            await source.drop()  # nothing staged, or an earlier run already merged it all
            return 0
        if limit is None:
            moved = await source.count_documents({})
            await source.drop()
            return moved
        # Merge before delete: a cut between the two leaves chunks in both, and the rerun re-upserts them.
        await source.delete_many({"_id": {"$in": ids}})
        if await source.find_one({}, {"_id": 1}) is None:
            await source.drop()
        return len(ids)

    async def _merge_into_live(self, source: Any, match: dict[str, Any] | None) -> bool:
        """Upsert ``source``'s chunks (all, or those ``match`` picks) into this collection, inside Atlas.

        ``source`` is any collection on this KB's cluster, in any database. Returns False,
        writing nothing, when ``source`` is empty.
        """
        first = await source.find_one({}, {EMBEDDING_FIELD: 1}, sort=[("_id", 1)])
        if first is None:
            return False
        # Builds the live index on a first deploy, and refuses a dimension the live index doesn't have.
        await self.ensure_index(len(first[EMBEDDING_FIELD]))
        into = {"db": self._db_name, "coll": self.collection_name}
        merge = {"into": into, "on": "_id", "whenMatched": "replace", "whenNotMatched": "insert"}
        pipeline = [{"$match": match}] if match is not None else []
        await (await source.aggregate([*pipeline, {"$merge": merge}])).to_list()
        return True

    async def copy_from(self, source: BaseVectorStoreBackend, *, batch_size: int = WRITE_BATCH_SIZE) -> int:
        """Copy every chunk of ``source``, with its vector, into this KB. Returns how many were copied.

        Two paths, chosen here:

        * Same Atlas cluster and same connection string: one ``$merge`` inside Atlas, so no
          chunk passes through Langflow. The target's user runs it, so it must be able to
          read the source database; an identical connection string guarantees that.
        * Anything else (another cluster, other credentials, another backend type): stream
          ``source.iter_documents`` in ``batch_size`` batches and upsert each one. Memory
          holds one batch at a time.

        Both upsert by chunk id, so rerunning a copy that stopped halfway never duplicates.
        """
        await self.ensure_ready()
        await source.ensure_ready()
        if isinstance(source, MongoDBBackend) and source._uri == self._uri:  # noqa: SLF001 - same class
            if source.store_location == self.store_location:
                return await self.count()  # copying a KB onto itself changes nothing
            coll = self._get_client()[source._db_name][source.collection_name]  # noqa: SLF001 - same class
            await self._merge_into_live(coll, None)
            return await coll.count_documents({})
        copied = 0
        # Every backend's iter_documents is an async generator; aclosing ends its read cursor on failure.
        reader = source.iter_documents(batch_size=batch_size, include_embeddings=True)
        batches = cast("AsyncGenerator[list[IngestedDocument], None]", reader)
        async with contextlib.aclosing(batches):
            async for batch in batches:
                await self.add_embedded_documents(batch)
                copied += len(batch)
        return copied

    async def get_documents_by_ids(self, ids: list[str]) -> list[Document]:
        """Read chunks by id. Ingestion uses this to skip chunks it already stored."""
        from langchain_core.documents import Document

        if not ids:
            return []
        await self.ensure_ready()
        cursor = self._collection().find({"_id": {"$in": list(dict.fromkeys(ids))}}, {EMBEDDING_FIELD: 0})
        return [
            Document(id=d["_id"], page_content=d.get("text", ""), metadata=d.get("metadata", {})) async for d in cursor
        ]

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


def _translate_where(where: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a flat ``{key: value}`` filter into (inside-search filter, after-search ``$match``).

    Keys the index declares (``FILTER_FIELDS``) run inside ``$vectorSearch``. Any other key
    runs as a ``$match`` after it. Every value must be a plain scalar and every key a plain
    name, so a caller can't smuggle in an operator like ``{"$ne": None}`` or a dotted path.
    """
    indexed: dict[str, Any] = {}
    other: dict[str, Any] = {}
    for key, value in where.items():
        if not isinstance(key, str) or not key or key.startswith("$") or "." in key or "\0" in key:
            msg = f"Invalid metadata filter key {key!r}."
            raise ValueError(msg)
        if value is not None and not isinstance(value, str | int | float | bool):
            msg = f"Metadata filter {key!r} must be a plain value, not {type(value).__name__}."
            raise ValueError(msg)
        # $eq matches the value as a whole, even a string that starts with "$".
        (indexed if key in FILTER_FIELDS else other)[f"metadata.{key}"] = {"$eq": value}
    return indexed, other
