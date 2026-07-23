# Plugin development

Publish extension objects through Python entry points:

```toml
[project.entry-points."cyra.memory"]
weaviate = "cyra_memory_weaviate:WeaviateMemory"
```

Supported groups are `cyra.providers`, `cyra.memory`, `cyra.caches`, and
`cyra.guards`. Keep plugin imports side-effect free, use Cyra's public protocols,
and expose optional dependencies from the plugin package rather than adding them
to Cyra core.

