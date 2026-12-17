# spacy-resf-infra

Domain-agnostic infrastructure primitives (`SpacyError`, MurmurHash2/3, `PreshMap`, `RegistryHub`, `.cfg` `Config`, and bounded JSON/JSONL/MessagePack/YAML/zlib codecs) for [`spacy-resf`](https://github.com/luxiant/spacy).

Most users should depend on `spacy-resf` directly unless they need only these foundational utilities without NLP domain types.

## Usage

```toml
[dependencies]
spacy-resf-infra = "1.0"
```

```rust
use spacy_infra::hash::hash_string;
use spacy_infra::map::PreshMap;

fn main() {
    let mut map = PreshMap::new();
    let key = hash_string("spaCy");
    map.insert(key, "ok");
    assert_eq!(map.get(key), Some(&"ok"));
}
```

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
