# MongoDB Atlas as a knowledge base provider

MongoDB Atlas Vector Search is a remote provider for knowledge bases and memory
bases, next to OpenSearch and Postgres pgvector. The backend is
`lfx/base/knowledge_bases/backends/mongodb.py` (`MongoDBBackend`). It talks to
Atlas through `pymongo`'s `AsyncMongoClient` directly and does not build a
LangChain vector store.

This note records how the backend works, the decisions behind it, and its limits.
The UI provider card is not part of this change, so the API is the way to create
an Atlas knowledge base until it ships.

## Configuration

The backend never stores a connection string. It reads Langflow variables, with
the environment as the fallback, the same way OpenSearch does.

| `backend_config` key | Default | Meaning |
|---|---|---|
| `uri_variable` | `MONGODB_ATLAS_URI` | Name of the variable that holds the `mongodb+srv://` or `mongodb://` connection string |
| `db_name_variable` | `MONGODB_ATLAS_DB_NAME` | Name of the variable that holds the database name. When the variable is unset, the database is `langflow` |
| `similarity` | `cosine` | Vector metric: `cosine`, `euclidean` or `dotProduct` |
| `collection_name` | owner-scoped | Superuser only. Points a knowledge base at an existing collection |

Before it connects, the backend checks the connection string:

* The scheme is `mongodb` or `mongodb+srv`.
* TLS options that read a local file (`tlsCAFile`, `tlsCertificateKeyFile` and
  similar) are refused, because a tenant must not make the server read its files.
* Every host, after SRV resolution, passes the knowledge base destination policy
  (`LANGFLOW_KB_ALLOWED_HOSTS`) and the connector SSRF check.

Errors that reach the UI or API never contain the connection string. Atlas's own
error text is written to the server log only.

## Storage layout

Each knowledge base and memory base gets its own collection, named `lf_`
followed by 24 hexadecimal characters derived from the owner and the name, the
same naming as OpenSearch indexes and pgvector tables. A chunk is one document:

```json
{"_id": "<chunk id>", "text": "...", "embedding": [0.1, ...], "metadata": {"job_id": "...", "...": "..."}}
```

Each collection has one Atlas Vector Search index, `lf_vector_index`. It indexes
`embedding` with the configured similarity and adds filter fields for
`metadata.job_id`, `metadata.session_id`, `metadata.end_user_id` and
`metadata.flow_id`, which memory base retrieval filters on.

## Lifecycle

```mermaid
sequenceDiagram
  participant U as User
  participant L as Langflow
  participant A as Atlas
  U->>L: Create KB (backend_type mongodb)
  L->>A: ping (test_connection)
  Note over A: nothing created yet
  U->>L: Upload a file
  L->>A: create collection + vector index (width of the first vector)
  L->>A: bulk upsert chunks by _id
  U->>L: Search
  L->>A: $vectorSearch (+ $match for other filters)
  U->>L: Delete KB
  L->>A: drop collection (drops its index too)
```

* **Index on first upload.** The index is built when the first chunks arrive,
  because the vector width is known only then. This matches OpenSearch and
  pgvector. Creating a knowledge base only checks the connection.
* **Index build lag.** Atlas builds a search index asynchronously. The first
  upload waits up to 60 seconds for the index to become queryable. A search that
  arrives earlier gets a "still indexing" error instead of empty results.
* **Rights.** The database user needs the built-in `readWrite` role on the whole
  database. It includes the `createSearchIndexes` action; a `readWrite` grant
  scoped to single collections is not enough for search indexes.
* **Writes** are unordered bulk upserts keyed by chunk id, in batches of 500. A
  retry or a re-ingest overwrites instead of duplicating. Permanent errors (out of
  disk, a chunk over 16 MB, missing write rights) raise
  `BackendConfigurationError`, which the ingestion helper does not retry.
* **Search** uses `$vectorSearch` with `numCandidates` set to 20 times the result
  count, up to 10,000. Filters on the four indexed fields go into the search
  stage. Other metadata filters go into a `$match` after it.
* **Index deleted by hand.** If someone deletes the index in the Atlas UI, search
  reports that the index is missing and the next upload rebuilds it.

## Copying chunks

Three operations move chunks, and each picks the cheapest safe path.

| Operation | Same connection string | Anything else |
|---|---|---|
| Deploy (`staging` and `merge_staging`) | `$merge` inside Atlas from a hidden staging collection | Not applicable: staging is always on the target's cluster |
| `copy_from(source)` | `$merge` inside Atlas, across databases if needed | Stream `iter_documents` in batches and upsert each one |
| `relocate-kb` | Skipped when the source and target are the same store | Batched copy through Langflow, with count checks |

`$merge` runs as the target's database user, which must be able to read the
source database. Only an identical connection string guarantees that, so the same
host with other credentials takes the streamed path. Every path upserts by chunk
id, so a rerun after a failure never duplicates chunks.

Staging collections get no search index, because nothing searches them and an
index there would use up the cluster's index quota.

## Tier limits

Atlas limits the number of search indexes per cluster on its shared tiers, and
each knowledge base uses one. Langflow does not hard-code those limits and shows
no warning ahead of time. When Atlas refuses an index, the upload fails and the
server log has Atlas's message. Choosing a tier that fits the number of knowledge
bases is up to whoever runs the cluster.

## Deploys and migration

* The deploy packager keeps `uri_variable`, `db_name_variable`, `similarity` and
  `collection_name`. Anything else, an inline connection string above all, is
  dropped, and strict packaging refuses it.
* The instance migration lists the MongoDB variable names a knowledge base reads
  and asks the admin to set them on the new instance. It never prints their values.
* `relocate-kb --to mongodb` maps metrics as `cosine` to `cosine`, `l2` to
  `euclidean` and `inner_product` to `dotProduct`. When a move would change
  rankings, the refusal names the `similarity` that keeps the source's metric.

## Testing

The integration tests run against a real Atlas Local container
(`mongodb/mongodb-atlas-local`) and skip without one:

| Variable | Used by |
|---|---|
| `LANGFLOW_TEST_MONGODB_ATLAS_URI` | Every live test |
| `LANGFLOW_TEST_MONGODB_ATLAS_URI_2` | Cross-cluster copy tests (a second container) |
| `LANGFLOW_RUN_PGVECTOR_INTEGRATION_TESTS`, `PGVECTOR_CONNECTION_STRING` | The SQLite to MongoDB to Postgres relocation test |

Atlas Local needs `directConnection=true` in its connection string.

Test files:

* `src/backend/tests/unit/base/knowledge_bases/test_mongodb_backend.py`: the backend.
* `src/backend/tests/unit/test_mongodb_kb_api.py`: create, ingest, search and delete through the API.
* `src/backend/tests/unit/base/knowledge_bases/test_relocation_mongodb.py`: relocate-kb.

## Not included

* The UI provider card and the memory base modal option.
* The EE control plane and `langflow_ctl` allow lists, which live in their own repositories.
