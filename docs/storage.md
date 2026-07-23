# Memory and cache storage

Memory backends persist conversation records, retrieve recent turns, search
relevant history, and store summaries. Cache backends store normalized
`AIResponse` objects for exact and semantic reuse.

Built-in memory:

- `InMemoryMemory`
- `SQLiteMemory`
- `PostgreSQLMemory`
- `ChromaMemory`
- `PineconeMemory`
- `QdrantMemory`

Built-in cache:

- `InMemoryCache`
- `SQLiteCache`
- `RedisCache`

Use PostgreSQL, Redis, or a hosted vector database when multiple application
processes need shared state.

