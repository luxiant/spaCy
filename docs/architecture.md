# spaCy Rust 포팅 아키텍처 (`docs/architecture.md`)

이 문서는 Rust 기반 spaCy 포팅 프로젝트의 워크스페이스 구조, 단방향 계층 경계, `spacy-infra` 기반 계층, `spacy-core` 1~3계층, `spacy-language` 4계층, 그리고 `spacy-rules` 5~6계층(규칙 매처, 지식 베이스, 비신경망 규칙 파이프라인, 외부 사전 적재, 언어 별칭 및 영어 언어 모듈)의 공개 계약, 전역 설계 불변식, 이연 항목 현황, 그리고 후속 `ml`·`training` 아크로 이어지는 진입 경계를 기술합니다. 본 문서의 모든 설계 근거는 `docs/decisions/` 아래 결정 원장의 확정 항목(`DQ-1`~`DQ-110`, `F-1`~`F-2`, `O-1`~`O-4`, 기각 3종)과 일치합니다.

---

## 1. 워크스페이스 및 계층 구조 (`DQ-1`, `DQ-4`, `DQ-28`, `DQ-58`, `DQ-85`)

프로젝트는 멀티 크레이트 Cargo Workspace 구조를 채택하며(`DQ-1`), 루트 `Cargo.toml`의 `members = [".", "crates/spacy-infra", "crates/spacy-core", "crates/spacy-language", "crates/spacy-rules", "crates/xtask"]`로 6개 크레이트를 관리합니다. 리포지토리 루트 패키지는 워크스페이스 루트이자 최상위 파사드 크레이트 `spacy`(`src/lib.rs`)를 겸합니다(`DQ-4`). `infra` 아크의 기반 프리미티브는 `crates/spacy-infra`에, `core` 아크의 1~3계층 도메인·어휘·문서 컨테이너는 `crates/spacy-core`에(`DQ-28`), `language` 아크의 4계층 언어 기본값·토크나이저·파이프라인 실행 엔진은 `crates/spacy-language`에(`DQ-58`), `rules` 아크의 5계층 규칙 매처·지식 베이스와 비신경망 6계층 규칙 파이프라인·영어 언어 모듈은 `crates/spacy-rules`에 배치하며(`DQ-85`), 저장소 원장 검증과 통합 품질 게이트는 순수 Rust 크레이트 `crates/xtask`가 전담합니다(`DQ-6`).

### 단방향 계층 의존성 다이어그램

```mermaid
flowchart TD
    spacy["spacy (최상위 파사드 크레이트 · src/lib.rs)"]
    rules["crates/spacy-rules (rules 아크 완료 · 5계층 매처·KB 및 6계층 비신경망 규칙 파이프·en)"]
    ml["ML · 텐서 · Vectors · EditTreeLemmatizer · spacy::load (후속 ml 아크)"]
    training["7계층 학습 · 평가 · 시각화 · CLI (후속 training 아크)"]
    language["crates/spacy-language (language 아크 완료 · 4계층 8개 모듈)"]
    core["crates/spacy-core (core 아크 완료 · 1~3계층 도메인·어휘·문서)"]
    infra["crates/spacy-infra (infra 아크 완료 · 6개 기반 모듈)"]
    xtask["crates/xtask (원장 검증 및 통합 CI 실행기)"]

    spacy --> rules
    spacy --> language
    spacy --> core
    spacy --> infra
    rules --> language
    rules --> core
    rules --> infra
    ml --> rules
    ml --> language
    ml --> core
    ml --> infra
    training --> ml
    training --> rules
    training --> language
    language --> core
    language --> infra
    core --> infra
    xtask -. "저장소 메타 · 원장 · 표지 검증 (독립 도구)" .-> infra
    xtask -. "원장 · 표지 검증" .-> core
    xtask -. "원장 · 표지 검증" .-> language
    xtask -. "원장 · 표지 검증" .-> rules
```

### 계층 경계 및 승인 외부 의존성 규칙 (`DQ-3`, `DQ-58`, `DQ-59`, `DQ-63`, `DQ-85`)

1. **단방향 의존성 유지**: 최상위 파사드 `spacy`는 `spacy-rules`, `spacy-language`, `spacy-core`, `spacy-infra`에 의존하고, `spacy-rules`는 `spacy-language`, `spacy-core`, `spacy-infra`에만 의존하며, `spacy-language`는 `spacy-core`와 `spacy-infra`에만, `spacy-core`는 `spacy-infra`에만 단방향으로 의존합니다(`spacy -> spacy-rules -> spacy-language -> spacy-core -> spacy-infra`). 하위 크레이트는 어떠한 상위 크레이트에도 의존하지 않습니다.
2. **승인 외부 의존성 8종 통제 및 백엔드 격리**: 모든 외부 크레이트는 워크스페이스 루트 `[workspace.dependencies]` 한 곳에서만 선언하며, 불필요한 패치 고정과 상한 핀을 피합니다(`DQ-3`). `rules` 아크(`rules-1`·`rules-2`)에서는 신규 외부 크레이트를 단 1건도 추가하지 않고 기존 승인 8종만 재사용했습니다. 외부 크레이트의 타입과 에러는 공개 API 시그니처 밖으로 노출하지 않고 내부 래퍼와 `SpacyError` 뒤로 완전히 격리합니다.

| 외부 크레이트 | 사용 크레이트 | 용도 및 격리 경계 | 관련 원장 항목 |
|---|---|---|---|
| `thiserror` | `spacy-infra` | `SpacyError` 통합 에러 열거형의 `Display` 및 `Error` 구현 | `DQ-7`, `DQ-8` |
| `serde` | `spacy-infra`, `spacy-core`, `spacy-language`, `spacy-rules` | 워크스페이스 전역 직렬화 트레이트(`Serialize`, `Deserialize`) | `DQ-15`, `DQ-25`, `DQ-85` |
| `serde_json` | `spacy-infra` | JSON·JSONL 직렬화 및 `.cfg` 리터럴 파싱(`SpacyError::Serialization`/`Config` 뒤로 격리) | `DQ-15`, `DQ-16`, `DQ-24` |
| `rmp-serde` | `spacy-infra` | MessagePack 직렬화(`SpacyError::Serialization` 뒤로 격리) | `DQ-15`, `DQ-16` |
| `serde-saphyr` | `spacy-infra` | YAML 직렬화(`SpacyError::Serialization` 뒤로 격리) | `DQ-15`, `DQ-16` |
| `flate2` | `spacy-infra` | `.gz` 투명 압축·해제 및 `DocBin`용 `zlib_compress`/`zlib_decompress`(`spacy-infra::serde` 내부 완전 격리) | `DQ-17`, `DQ-55` |
| `tracing` | `spacy-language`, `spacy-rules` | 내부 구조화 진단 이벤트(`[W###]` 경고, debug/trace) 파사드 전용(구독자 크레이트 미포함, 공개 시그니처 노출 0건) | `DQ-59`, `DQ-85`, `O-2` |
| `fancy-regex` | `spacy-language`, `spacy-rules` | lookbehind 및 `\UXXXXXXXX` 이스케이프 호환 토크나이저·매처 정규식 엔진(`SearchMatcher`/`FindIterMatcher`/`CompiledRegex` 불투명 래퍼 뒤로 격리) | `DQ-63`, `DQ-70`, `DQ-85`, `DQ-87` |

3. **최상위 파사드 단일 진입점 (`DQ-4`, `DQ-81`, `DQ-82`, `DQ-83`, `DQ-96`, `DQ-110`)**: 외부 소비자는 루트 `spacy` 크레이트 하나만 의존하면 별도의 `prelude` 모듈 없이 1~6계층(비신경망 규칙 파이프 포함) 공개 API를 일관된 경로로 사용할 수 있습니다. `src/lib.rs`는 `spacy_infra`의 6개 모듈(`config`, `error`, `hash`, `map`, `registry`, `serde`), `spacy_core`의 도메인·어휘·문서 모듈(`attrs`, `lex_attrs`, `lexeme`, `morphology`, `parts_of_speech`, `strings`, `structs`, `symbols`, `tokens`, `typedefs`, `vectors`, `vocab`), `spacy_language`의 핵심 모듈(`defaults`, `language`, `pipe_analysis`, `tokenizer`), 그리고 `spacy_rules`로 출처를 일원화한 6개 공개 모듈(`kb`, `lang`, `lookups`, `matcher`, `pipeline`, `util`)과 통합 조립 진입점(`blank`, `blank_with_options`, `from_config`, `from_config_with_options`, `load_from_disk`, `load_from_disk_with_options`) 및 5~6계층 핵심 타입·편의 함수를 재노출합니다(`DQ-110`). `spacy::util`은 `spacy_rules::util`을 출처로 삼아 1계층 저수준 직렬화 보조 함수, 4계층 설정·모델 로더, 5계층 `filter_spans`/`filter_match_spans`, 그리고 6계층 `LANG_ALIASES`/`resolve_lang_alias` 및 내장 언어·팩토리 통합 로더를 단일 경로로 제공합니다(`DQ-81`, `DQ-96`, `DQ-109`). 기존 `spacy::registry`는 `spacy_infra::registry` 경로를 무충돌로 유지하며, 패키지 기반 사전학습 모델 로더인 최상위 `spacy::load`는 후속 `ml` 아크까지 미노출 상태를 유지합니다(`DQ-83`).
4. **도구 크레이트 분리**: `crates/xtask`는 라이브러리 배포 표면에 포함되지 않는 워크스페이스 전용 개발 도구로서, `cargo xtask check-ledger`와 `cargo xtask ci`를 외부 스크립트 런타임 없이 실행합니다.

---

## 2. Explosion 원본 생태계와 Rust 대체 매핑

아래 표는 `infra`, `core`, `language`, `rules` 네 아크에서 구현을 완료한 Rust 대체 매핑, 의도적으로 기각한 항목 3종, 그리고 후속 `ml`·`training` 아크로 분리한 영역을 정리합니다.

| 원본 생태계 대상 | 분류 | Rust 대체 거처 및 전략 | 관련 원장 항목 |
|---|---|---|---|
| `cymem` | `infra` 완료 | 별도 메모리 풀 래퍼를 두지 않고 `Vec`, `Box`, `Arc` 기반의 Rust 표준 소유권 모델을 사용합니다. | `DQ-9`, `O-3` |
| `murmurhash` | `infra` 완료 | `spacy_infra::hash`에 MurmurHash2 64A, MurmurHash3 32/128비트, `SPACY_STRING_HASH_SEED`를 순수 안전 Rust로 구현합니다. | `DQ-10`, `DQ-11` |
| `preshed` | `infra` 완료 | `spacy_infra::map`에 `PreshMap<V>`, `PreshCounter`, `BloomFilter`를 순수 안전 Rust로 구현합니다. | `DQ-12`, `DQ-13`, `DQ-14`, `DQ-19` |
| `srsly` | `infra` · `core` 완료 | `spacy_infra::serde`에 JSON, 스트리밍 JSONL, MessagePack, YAML, `.gz` 투명 압축·해제, 그리고 `DocBin`용 `zlib_compress`/`zlib_decompress`를 구현합니다. | `DQ-15`, `DQ-16`, `DQ-17`, `DQ-55`, `O-4` |
| `catalogue` | `infra` 완료 | `spacy_infra::registry`에 강타입 `Registry<T>`와 동적 팩토리 허브 `RegistryHub`를 표준 `BTreeMap` 기반으로 구현합니다. | `DQ-21`, `DQ-22`, `DQ-23` |
| `confection` | `infra` 완료 | `spacy_infra::config`에 순수 Rust `.cfg` 파서·직렬화기, 중립 데이터 모델, 변수 보간, 재귀 병합, 오버라이드, 상향식 `@` 블록 해석을 구현합니다. | `DQ-24`, `DQ-25`, `DQ-26`, `DQ-27` |
| `spacy` 1계층 (`symbols`, `attrs`, `parts_of_speech`, `structs`, 저수준 `util`) | `core` 완료 | `spacy_core`의 1계층 6개 모듈에 원본 정수 ID·비트플래그 호환 상수와 열거형(`Pos` 21종, `AttrId` 89종, `symbols` 457종), 평면 레코드(`LexemeData`, `TokenData`), 및 `exclude` 직렬화 보조 함수를 구현합니다. | `DQ-28`~`DQ-31`, `DQ-41`, `DQ-42`, `DQ-43` |
| `spacy` 2계층 (`StringStore`, `lex_attrs`, `Lexeme`, `Morphology`, `Lookups`, `Vectors`, `Vocab`) | `core` 완료 | `spacy_core`의 2계층 7개 모듈에 락 분리 기반 스레드 안전 `StringStore`·`Morphology`·`Vocab`, 무의존성 Unicode `lex_attrs`, `BloomFilter` 결합 `Lookups`, 및 `O-4` 경계 자리표시자 `Vectors`를 구현합니다. | `DQ-32`~`DQ-40`, `DQ-42`, `DQ-51` |
| `spacy` 3계층 (`Doc`, `Token`, `Span`, `MorphAnalysis`, `SpanGroup`, `Retokenizer`, `Underscore`, `DocBin`) | `core` 완료 | `spacy_core::tokens` 8개 하위 모듈에 단일 소유 `Doc`, 경량 `Copy` 뷰(`Token<'a>`, `Span<'a>`)와 가변 뷰(`TokenMut<'a>`), `MorphAnalysis`, 자기 참조 배제 `SpanGroup`, 원자적 `Retokenizer`, `Underscore` 확장 뷰, `AttrArray`, 및 `.spacy` `DocBin`을 구현합니다. | `DQ-43`~`DQ-56` |
| `spacy` 4계층 (`defaults`, `lang/xx`, `Tokenizer`, `pipe_analysis`, `Pipe`, `Language`, `from_config`, `util`, `spacy::blank`) | `language` 완료 | `crates/spacy-language` 8개 영역(`diag`, `defaults`, `lang`, `tokenizer`, `pipe_analysis`, `pipeline`, `language`, `util`)에 `tracing` 구조화 진단 파사드, 언어 중립 기본값과 `xx` 레지스트리, `fancy-regex` 비파괴적 2단계 `Tokenizer`, 순수 `pipe_analysis`, 객체 안전 `Pipe`와 `FactoryRegistry`, `std::thread::scope` 병렬 `Language` 오케스트레이터, `from_config`·`exclude` 직렬화, 및 `spacy::blank`·상위 로더를 구현합니다. | `DQ-58`~`DQ-84`, `O-2` |
| `spacy` 5계층 (`levenshtein`, `Matcher`, `PhraseMatcher`, `DependencyMatcher`, `filter_spans`, `KnowledgeBase`, `Candidate`, `InMemoryLookupKB`) | `rules` 완료 | `crates/spacy-rules`의 `matcher`·`kb`·`util` 모듈에 순수 안전 Rust 편집 거리와 `TokenPattern`, 결정론적 NFA `Matcher`, `BTreeMap` 트라이 `PhraseMatcher`, 20종 Semgrex `DependencyMatcher`, `filter_spans`, 그리고 객체 안전 `KnowledgeBase`와 `InMemoryLookupKB`(`O-4` 벡터 경계 유지)를 구현합니다. | `DQ-85`~`DQ-97`, `O-4` |
| `spacy` 비신경망 6계층 (`Sentencizer`, `merge_entities`, `merge_subtokens`, `EntityRuler`, `AttributeRuler`, `SpanRuler`, `Lemmatizer`, 외부 `lookups` 적재, `LANG_ALIASES`, `lang/en`) | `rules` 완료 | `crates/spacy-rules`의 `pipeline`·`lookups`·`lang`·`util` 모듈과 루트 진입점에 비신경망 규칙 파이프 7종, 대용량 사전 비내장 원칙에 따른 외부 `.json`/`.msgpack`/`.gz` 표제어 사전 적재·검증 규약, `LANG_ALIASES`(73개 정규 코드, 94개 별칭), 영어 언어 규칙팩(`EnLanguage` 및 순수 `noun_chunks`), 및 내장 언어·팩토리 통합 조립 진입점을 구현합니다. | `DQ-98`~`DQ-110` |
| Python `pickle` | 기각 | 임의 바이트코드 실행에 따른 보안 위험과 Rust 런타임 부적합성 때문에 지원을 기각합니다. | `rej:pickle-serialization` |
| `catalogue` `entry_points` | 기각 | 외부 패키지 런타임 자동 스캔은 정적 링크 중심의 Rust 크레이트 구조와 맞지 않으므로 기각합니다. | `rej:catalogue-entry-points` |
| 리플렉션 기반 `fill_config` | 기각 | Rust는 런타임 함수 시그니처 리플렉션을 지원하지 않으므로 `Default + Serialize` 구조체, `LanguageDefaults`, `FactoryMeta::default_config`, 그리고 `Config::merge` 조합으로 대체합니다. | `rej:reflection-fill-config` |
| ML·텐서 계층 (`blis`, `thinc`, `msgpack_numpy`, `Vectors` 실구현, 신경망 파이프, `EditTreeLemmatizer`, `spacy::load`) | 후속 `ml` 아크 | 행렬·텐서 연산, 단어 벡터 저장소와 `O-4`(`msgpack_numpy`) 바이너리 확장, 신경망 `Pipe` 구현(`Tok2Vec`, `Tagger`, `Morphologizer`, `DependencyParser`, `EntityRecognizer`, `TextCategorizer`, `SpanCategorizer`, `EntityLinker`, `EditTreeLemmatizer`), 및 패키지 기반 최상위 `spacy::load`를 구축합니다. | `DQ-40`, `DQ-46`, `DQ-83`, `DQ-94`, `DQ-105`, `O-4` |
| 7계층 학습·평가·시각화·CLI (`Example`, `Corpus`, `Scorer`, `score` 평가 메서드, `Language` 학습·평가 루프, `displacy`, `cli`) | 후속 `training` 아크 | `Example`·`Corpus`·`Scorer`·옵티마이저 기반 학습·평가 메서드(`initialize`, `update`, `evaluate`, `rehearse`, `resume_training`, 컴포넌트별 `score`)와 시각화·CLI 도구를 분리 구축합니다. | `DQ-76`, `DQ-98` |

---

## 3. `spacy-infra` 6개 모듈 경계와 공개 계약

`crates/spacy-infra`는 `#![deny(unsafe_code)]` 아래 다음 6개 공개 모듈로 구성되며, 외부 크레이트 타입과 에러를 공개 시그니처 밖으로 노출하지 않습니다(`DQ-3`, `DQ-7`).

### 3-1. `spacy_infra::error` (`DQ-7`, `DQ-8`, `DQ-20`, `DQ-29`, `O-1`)

- **책임**: 워크스페이스 전역에서 공유하는 통합 에러 열거형 `SpacyError`와 결과 별칭 `pub type Result<T> = std::result::Result<T, SpacyError>`를 제공합니다.
- **공개 계약**: `#[non_exhaustive]` 열거형으로서 `Io(std::io::Error)`, `Serialization { format, message }`, `InvalidInput(String)`, `UnknownVocabulary { vocabulary, value }`, `Unimplemented { deferred_id }`, `Internal(String)`, `Registry(String)`, `Config(String)`, 그리고 `Domain { code: &'static str, message: String }`의 9개 변형을 정의합니다(`DQ-29`). `SpacyError::domain(code, message)` 생성자와 `SpacyError::code(&self) -> Option<&'static str>` 조회 메서드를 통해 Python spaCy 도메인 에러 코드(`E001`, `E002`, `E007`, `E018`, `E025`, `E031`, `E048`, `E052`~`E054`, `E088`, `E150`, `E180`~`E185`, `E853`, `E942`~`E944`, `E956`, `E958`~`E960`, `E967`, `E984`, `E985`, `E991`~`E993`, `E997`, `E1005`, `E1042` 등)를 `[<code>] <message>` 형식으로 일관되게 보고합니다(`O-1` 소비 종료).
- **격리 및 출력 규약**: 표준 라이브러리의 `std::io::Error`를 제외한 모든 외부 크레이트 에러는 내부에서 문자열 메시지로 변환해 격리하며, `Display` 출력에는 내부 원장 표지(`DD:`)를 포함하지 않습니다.

### 3-2. `spacy_infra::hash` (`DQ-10`, `DQ-11`)

- **책임**: 외부 C++ 빌드나 `unsafe` 코드 없이 리틀 엔디언 바이트 디코딩으로 `hash32`, `hash64`, `hash128`, `hash_string`, `SPACY_STRING_HASH_SEED`를 제공합니다.
- **호환성 기준**: Explosion 원본 `murmurhash` 구현 및 `spacy/strings.pyx`의 시드(`1`)와 대조한 골든 테스트 벡터로 비트 단위 완전 일치를 검증합니다.

### 3-3. `spacy_infra::map` (`DQ-12`, `DQ-13`, `DQ-14`, `DQ-19`)

- **책임**: 사전 해싱된 `u64` 키를 재해싱 없이 결정론적으로 조회하는 `PreshMap<V>`(자체 `IdentityHasher` 및 `BuildIdentityHasher` 결합), 빈도 누적용 `PreshCounter`, 그리고 근사 집합 검사용 `BloomFilter`를 제공합니다.
- **설계 세칙**: 세 구조체 모두 내부 락 없이 `&mut self` 외부 가변성과 자동 `Send + Sync` 경계를 유지합니다(`DQ-14`). `BloomFilter`는 `Vec<u64>` 전체 64비트와 생성 시드 기반의 Kirsch-Mitzenmacher 이중 해싱을 사용합니다(`DQ-19`).

### 3-4. `spacy_infra::serde` (`DQ-15`, `DQ-16`, `DQ-17`, `DQ-55`)

- **책임**: JSON, JSONL, MessagePack, YAML의 메모리 직렬화·역직렬화(`*_dumps`, `*_loads`), 파일 입출력(`read_*`, `write_*`), 그리고 원시 바이트열용 `zlib_compress`와 `zlib_decompress` 보조 함수를 제공합니다.
- **스트리밍 및 압축 계약**: `read_jsonl`은 `BufReader` 기반의 지연 스트리밍 `Iterator<Item = Result<T>>`를 반환합니다. JSON, JSONL, MessagePack 파일 입출력은 `.gz` 확장자에 대해 `flate2`로 투명하게 압축·해제합니다(`DQ-17`). `zlib_compress`와 `zlib_decompress`는 `flate2::Compression::default()`(레벨 6)를 사용해 `spacy_core::tokens::serialize::DocBin`에 zlib 스트림을 제공하며, `flate2` 의존성을 `spacy-infra` 내부로 완전히 격리합니다(`DQ-55`).
- **백엔드 격리**: `serde_json`, `rmp-serde`, `serde-saphyr`, `flate2`의 에러와 내부 타입은 모두 `SpacyError::Serialization`과 `SpacyError::Io` 뒤로 격리합니다.

### 3-5. `spacy_infra::registry` (`DQ-21`, `DQ-22`, `DQ-23`, `rej:catalogue-entry-points`)

- **책임**: 링커 섹션 크레이트나 `unsafe` 코드 없이 표준 `BTreeMap` 기반의 명시적 레지스트리 이중 층위(`Registry<T>`, `RegistryHub`)를 제공합니다.
- **공개 계약**: `Registry<T>`는 계층적 네임스페이스 아래 단일 타입 항목을 결정론적으로 관리하며 중복 등록을 `SpacyError::Registry`로 거부합니다(`register_or_replace`로 명시적 교체 구분). `RegistryHub`는 설정 파일의 `@` 블록을 인스턴스화하는 동적 팩토리 허브로서 `resolve`와 타입 안전 다운캐스트 `resolve_as<T>`를 제공합니다.

### 3-6. `spacy_infra::config` (`DQ-24`, `DQ-25`, `DQ-26`, `DQ-27`, `rej:reflection-fill-config`)

- **책임**: 새로운 외부 설정 크레이트를 추가하지 않고 spaCy v3 `.cfg` 파일과 호환되는 파서, 직렬화기, 중립 설정 모델(`Config`, `ConfigSection`, `ConfigValue`), 변수 보간, 재귀 병합, 오버라이드, 및 상향식 `@` 블록 해석(`ResolvedConfig`)을 제공합니다.
- **호환 계약**: 대문자 Python 리터럴(`True`, `False`, `None`), 따옴표 없는 일반 베어 문자열, `${section:key}`·`${key}`·`${section}`·`$$` 이스케이프, 부모 섹션 필수 선언(`*` 세그먼트 예외), `Config::merge(&self, updates: &Config)`의 `updates` 우선 적용 및 상이한 `@` 블록 통째 교체, 인라인 JSON `@` 객체의 상향식 해석, 그리고 `apply_overrides`의 미존재 섹션 오류 거부를 보장합니다(`DQ-27`).

---

## 4. `spacy-core` 1~3계층 아키텍처와 공개 계약 (`DQ-28`~`DQ-56`)

`crates/spacy-core`는 `#![deny(unsafe_code)]` 아래 1계층 기반 도메인, 2계층 문자열·어휘, 그리고 3계층 문서·토큰 컨테이너 및 직렬화의 3단 계층을 단방향으로 구성합니다.

### 4-1. 1계층 — 기반 도메인 상수, 평면 레코드, 및 저수준 직렬화 보조

- **`typedefs` (`DQ-30`)**: `HashId = u64`, `AttrT = u64`, `FlagsT = u64`, `SymbolId = u64` 타입 별칭을 정의합니다.
- **`parts_of_speech` (`DQ-30`, `DQ-31`)**: Universal Dependencies 품사 21종을 `#[repr(u64)]` 닫힌 열거형 `Pos`(`NoTag = 0`, `Adj = 84` .. `Space = 103`)로 정의하며 미지 값을 기본값으로 접지 않는 명시적 `from_u64`/`from_name` 변환을 제공합니다.
- **`symbols` (`DQ-31`)**: 원본 `spacy/symbols.pxd`의 예약 심볼 457종(`0..457`, `IDS` 테이블 포함)과 양방향 조회 함수(`id_from_name`, `name_from_id`)를 정적 테이블로 제공합니다.
- **`attrs` (`DQ-30`, `DQ-31`, `DQ-42`)**: 원본 `spacy/attrs.pxd`의 전체 89종(`NullAttr = 0`, 불리언 플래그 `1..=63`, `Cluster = 72`, `Prob = 82`, `SentEnd = 456`, `"IS_OOV"` 별칭 포함)을 `#[repr(u64)]` 열거형 `AttrId`와 대소문자 비구분 조회(`from_name`, `intify_attr`)로 제공합니다.
- **`structs` (`DQ-31`, `DQ-42`, `DQ-43`, `DQ-44`, `DQ-46`)**:
  - `LexemeData`: 64비트 불리언 플래그 비트필드(`flags`), 순위(`id`, 기본 `OOV_RANK = u64::MAX`), 문자 길이(`length`), 7종 해시(`orth`, `lower`, `norm`, `shape`, `prefix`, `suffix`, `lang`), 및 스칼라(`prob = -20.0`, `sentiment = 0.0`, `l2_norm = 0.0`)와 `EMPTY_LEXEME` 상수를 정의합니다.
  - `TokenData`: `Vocab` 내부 락 없이 `O(1)`으로 어휘 속성을 조회할 수 있도록 고정 크기 `Copy` 레코드인 `lex: LexemeData` 스냅샷을 직접 내장합니다(`DQ-43`). 또한 `spacy`, 유니코드 문자 오프셋 `idx`와 UTF-8 바이트 오프셋(`byte_idx`, `byte_len`, `ws_byte_len`), 구문 트리 캐시(`l_kids`, `r_kids`, `l_edge`, `r_edge`), 상대 오프셋 `head: i32`, 3상태 `sent_start: i8`(`0`/`1`/`-1`), `pos: Pos`, 그리고 `ent_iob: u8`(`0..=3`) 및 어노테이션 해시 필드를 보관합니다.
- **`util` (`DQ-41`, `DQ-81`)**: 상위 `Language`를 알지 못하는 저수준 `exclude` 필터링 기반 MessagePack 번들(`to_bytes_map`, `from_bytes_map`) 및 디렉터리 입출력(`to_disk_dir`, `from_disk_dir`, `ensure_path`)만 분리 배치하여 4계층과의 순환 의존성을 구조적으로 차단하며, 4계층 `spacy_language::util`이 이 모듈을 통째로 재노출하여 최상위 `spacy::util` 단일 경로를 완성합니다.

### 4-2. 2계층 — 문자열 인터닝, 어휘 속성, 형태소, 룩업, 자리표시자 벡터, 및 공유 `Vocab`

- **`strings::StringStore` (`DQ-32`, `DQ-33`, `DQ-34`, `DQ-42`)**: `RwLock` + `PreshMap<Arc<str>>` + 삽입 순서 `Vec<HashId>` 기반의 스레드 안전 양방향 문자열 저장소입니다. `0..457` 예약 심볼 LUT를 내장하여 초기 `len() == 0`을 유지하면서도 `"" -> 0` 및 예약 심볼을 즉시 해석하고, 해시 충돌 시 `SpacyError::Internal`을, 미등록 ID 조회 시 `SpacyError::Domain` (`E018`)을 반환합니다. `with_str` 무복사 조회, MessagePack `to_bytes`/`from_bytes`, JSON 파일 `to_disk`/`from_disk`, 및 역직렬화 시 기존 항목 보존 병합을 제공합니다.
- **`lex_attrs` (`DQ-36`, `DQ-42`)**: 외부 유니코드·정규식 크레이트 없이 Unicode 15.1.0 `P*`·`Sc`·`Lt`·숫자 정적 범위 테이블 이진 탐색과 순수 Rust `like_email`·`like_url` 스캐너로 언어 중립 어휘 속성 20종과 주입 가능한 `LexAttrGetters`를 제공합니다.
- **`lexeme::Lexeme` (`DQ-35`, `DQ-42`)**: `LexemeData` 스냅샷과 `Arc<StringStore>`를 보유하는 경량 불변 조회 객체로서, `is_oov()`는 `data.id == OOV_RANK` 기준으로 판정하고 `_` 접미사 문자열 해석을 `Result<Arc<str>>`로 제공합니다.
- **`morphology::Morphology` (`DQ-37`, `DQ-42`)**: 공유 `Arc<StringStore>`와 독립 `RwLock` 위에서 UD FEATS 문자열을 결정론적으로 정규화·인터닝합니다. `""`과 `"_"`는 `symbols::UNDERSCORE`(`456`)로 수용하며, `0`과 `456` 외 미등록 ID 조회 시 `E018`을 반환합니다.
- **`lookups` (`DQ-38`, `DQ-42`)**: 외부 직렬화 타입을 격리한 중립 `LookupValue`, 문자열·`HashId` 겸용 `LookupKey` 트레이트, `BTreeMap<HashId, LookupValue>`와 `BloomFilter`(기본 `DEFAULT_TABLE_BLOOM_BITS = 8192`)를 결합한 `Table`, 그리고 `&mut self` 외부 가변성의 `Lookups`(`E158`/`E159`, `lookups.bin` 부재 시 빈 상태 성공)를 제공합니다.
- **`vectors::Vectors` (`DQ-40`, `DQ-42`)**: 빈 상태 메타데이터(`name`, `width = 0`, `n_keys = 0`) 조회와 빈 페이로드 직렬화 왕복만 허용하고, 실제 벡터 추가·조회·크기 변경 및 비어 있지 않은 벡터 페이로드 역직렬화는 `SpacyError::Unimplemented { deferred_id: "O-4" }`를 반환합니다.
- **`vocab::Vocab` (`DQ-35`, `DQ-36`, `DQ-39`, `DQ-42`, `DQ-51`)**: `strings(Arc<StringStore>)`, `lexemes(RwLock<LexemeTable>)`, `morphology(Morphology)`, `lookups(RwLock<Lookups>)`, `lex_attr_getters(LexAttrGetters)`, `stop_words(RwLock<BTreeSet<String>>)`, `extensions(RwLock<ExtensionRegistry>)`, `vectors(Vectors)`, 및 `WritingSystem`으로 락 경계를 분리한 스레드 안전 어휘 컨테이너입니다. 캐시 미스 시 `lexemes` 읽기 락을 해제한 뒤 문자열 인터닝과 어휘 속성 계산을 수행하고 짧은 쓰기 락으로 이중 검사 삽입하여 교착 상태를 구조적으로 차단하며(`DQ-39`), 문서 생성 경로에서는 `get_lexeme_data_batch`로 워밍업 어휘의 락 획득 횟수를 문서당 1회로 축소합니다.

### 4-3. 3계층 — `spacy_core::tokens` 8개 하위 모듈과 문서·직렬화 계약

- **`doc::Doc` (`DQ-43`~`DQ-48`, `DQ-50`, `DQ-54`)**: `&mut self` 외부 가변성과 `Send + Sync`를 만족하는 단일 소유 문서 컨테이너로서 `Arc<Vocab>`, `Vec<TokenData>`, 원문 무손실 캐시 `text: String`, `char_len`, `has_unknown_spaces`, `cats: BTreeMap<String, f64>`, `spans: BTreeMap<String, SpanGroup>`, 및 `user_data: BTreeMap<UserDataKey, ExtValue>`를 소유합니다.
  - `Doc::from_words`는 빈 토큰(`E031`)과 길이 불일치(`E027`)를 거부하고, `spaces = None` 시 `has_unknown_spaces = true`와 전체 후행 공백을 기록하며, `len >= 1`일 때 `tokens[0].sent_start = 1`을 초기화합니다.
  - `char_span`은 `AlignmentMode::{Strict, Contract, Expand}` 3종을 지원하고, `refresh_lexemes()`로 `Vocab` 변경분을 기존 문서 스냅샷에 명시적으로 동기화합니다.
  - `has_annotation`은 빈 문서 `true`, `SentStart`의 `len <= 1` `true` 및 `1..len` 검사, `Head`의 `Dep` 치환을 따릅니다. `set_head`는 범위 검증(`E026`/`E190`)과 비투영 트리 최대 10회 수렴 캐시 재계산만 수행해 `sent_start`를 보존하며, 명시적 `set_sent_starts_from_heads()`와 미설정 문장 경계 거부(`sents()` -> `E030`)를 제공합니다.
  - `set_ents`는 `SetEntsDefault::{Outside, Missing, Blocked, Unmodified}` 4종을 지원하며 빈·범위 이탈 스팬(`E035`), 미라벨 개체(`E084`), 겹침(`E1010`)을 변경 전 원자적으로 거부합니다.
- **`token::{Token<'a>, TokenMut<'a>}` 및 `span::Span<'a>` (`DQ-45`, `DQ-46`)**: 읽기 전용 경량 `Copy` 뷰 `Token<'a>({ doc, i })`와 `Span<'a>({ doc, start, end, label, kb_id, id })`는 원문 슬라이스를 무할당 `&'a str`로, `StringStore` 경유 문자열을 `Result<Arc<str>>`로 제공합니다. `Token`은 잠금 없는 어휘 속성 조회, `norm_`의 `lex.norm` 폴백, 순환 방어 `ancestors`와 구문 트리 탐색을 제공하며, `Span::root`는 원본 spaCy의 깊이 최소화 및 구두점·공백 패널티와 순환 감지(`E039`)를 구현합니다. 단일 토큰 수정은 `TokenMut<'a>`로 제공하며 `Dep` 어노테이션이 있는 문서의 `set_sent_start`는 `E043`으로 차단합니다. `Doc`·`Token`·`Span`의 벡터·유사도 연산은 `O-4` 미구현 경계를 유지합니다.
- **`morphanalysis::MorphAnalysis` (`DQ-46`)**: `Vocab::morphology`와 연동하여 `from_str`/`from_map`/`from_key`, 다중 값 분리 `get(field)`, `to_dict`, 및 빈 형태소(`0`/`456` -> `""`) 표시를 제공합니다.
- **`span_group::{SpanRecord, SpanGroup}` (`DQ-47`, `DQ-50`)**: `Doc` 역참조를 배제한 고정 크기 `Copy` 레코드 `SpanRecord` 배열과 `name`·`attrs: BTreeMap<String, ExtValue>`를 소유합니다. 겹침과 중복을 허용하되 인접 경계(`[0, 2)`와 `[2, 4)`)를 겹침으로 오판하지 않는 `has_overlap()`, 등록 시 범위 검증(`E035`), 그리고 결정론적 순수 MessagePack `{ name, attrs, spans }` 직렬화를 제공합니다.
- **`retokenize::Retokenizer` (`DQ-48`, `DQ-49`)**: `Drop` 암묵 커밋을 배제하고 기본 클로저 트랜잭션 `doc.retokenize(|rt| ...)`와 `#[must_use]` 독립 빌더 `Retokenizer`를 병행 제공합니다. `apply`는 변경 전 배치 전체의 범위·겹침·충돌(`E199`/`E035`/`E102`/`E122`), 병합 소멸 토큰을 가리키는 `SplitHead::Token`(`E123`), 원문 일치(`E117`), `heads`·속성 길이 일치(`E115`)를 원자적으로 검증하며, 적용 시 `span.root` 속성 상속, 원문 무손실 불변식, 구문 트리 캐시, `ents` IOB 정합성, 및 `Doc::spans`의 비어 있는·비어 있지 않은 스팬 경계를 일관되게 재매핑합니다.
- **`underscore` (`DQ-50`~`DQ-53`)**: MessagePack `bin`/`array`를 무손실로 구분하는 중립 `ExtValue`(및 `LookupValue` 상호 변환, `from_serializable`/`deserialize_as`), 문자 오프셋 기반의 `UserDataKey::Extension`(`Doc` `(None, None)`, `Token` `(Some(idx), None)`, `Span` `(Some(start_char), Some(end_char))`)·`Custom`, 전역 싱글턴을 배제한 `Vocab` 내장 `ExtensionRegistry`, 3분류 강타입 `ExtensionSpec::{Default, Property, Method}`, 그리고 `Underscore<'a>`·`UnderscoreMut<'a>`(`E090`/`E046`/`E047`/`E119`, `remove_extension` 시 기존 `user_data` 보존)를 제공합니다.
- **`serialize::{AttrArray, DocBin}` (`DQ-54`, `DQ-55`)**:
  - `AttrArray`는 외부 텐서 크레이트 없이 연속 `Vec<u64>`로 `Doc::to_array`/`to_array_single`/`from_array`를 지원하며 음수 `HEAD`와 `SENT_START`(`-1`)를 2의 보수 `u64`로 인코딩·복원합니다(`from_array`에서 `Head`와 비영 `Dep` 동시 적재 시 `sent_start` 자동 도출).
  - `Doc::to_bytes`/`from_bytes`는 `spacy_core::util`의 `exclude` 번들(빈 `tensor` `b""`, 비어 있지 않은 `tensor` `O-4`)로, `Doc::to_disk`/`from_disk`는 단일 파일 직접 입출력으로 동작하며 비어 있지 않은 `Doc` 대상 역직렬화는 `E033`을 반환합니다.
  - `DocBin`은 기본 13종 속성(`ORTH` 인덱스 0 고정·`SPACY` 제거·오름차순 정규화), 순수 little-endian `u64`/`i32` 바이너리 배열, 정렬 문자열 테이블, `BTreeMap<String, Vec<u8>>` 스팬 그룹 맵, 선택적 `user_data`, 및 `spacy_infra::serde::zlib_compress`/`zlib_decompress`로 결정론적 `.spacy` 컨테이너를 구현합니다. 손상된 zlib 입력은 `E1014`, `merge` 속성·`store_user_data` 불일치는 `E166`, 비어 있지 않은 텐서 페이로드는 `O-4` 오류를 반환합니다.

---

## 5. `spacy-language` 4계층 아키텍처와 공개 계약 (`DQ-58`~`DQ-84`, `O-2`)

`crates/spacy-language`는 `#![deny(unsafe_code)]` 아래 다음 8개 영역(`diag`, `defaults`, `lang`, `tokenizer`, `pipe_analysis`, `pipeline`, `language`, `util`)과 크레이트 루트 `blank` 진입점으로 구성됩니다. 외부 크레이트 `tracing`과 `fancy-regex`의 타입·에러는 내부 모듈과 불투명 래퍼 뒤로 완전히 격리하며, 프로세스 전역 가변 싱글턴을 배제합니다. 또한 원본 Python spaCy 4개 영역 실측 대조로 확정한 정적 속성 허용 테이블, 에러·경고 코드 매핑, `RegistryHub` 뉴타입 래퍼, 역직렬화 순서, 및 메타·설정 동기화 세부 규약은 `DQ-84`에 통합 수록하여 기준을 유지합니다.

### 5-1. `diag` — 내부 구조화 진단 파사드 (`DQ-59`, `O-2` 소비 종료)

- **책임**: 이연 항목 `O-2`를 소비하여 `tracing` 파사드 기반의 내부 진단 헬퍼(`emit_warning`, `emit_warning_event`, `emit_debug`, `emit_trace`)를 제공합니다.
- **격리 계약**: `tracing-subscriber` 같은 구독자 크레이트를 추가하지 않으며, 어떤 `tracing` 타입도 공개 API에 노출하지 않습니다. spaCy 경고 코드가 대응하는 상황(`W113`, `W119`, `W123` 등)에서는 `emit_warning`으로 `[W###]` 이벤트를 발행하고, 원본에 `W###` 코드가 존재하지 않는 `pipe_analysis` 누락 요구 속성 경고에서는 `emit_warning_event("pipe_analysis.missing_requires", ...)`로 구조화 경고 이벤트를 발행합니다.

### 5-2. `defaults` — 언어 중립 기본값, 정규식 규칙, 예외, 및 어휘/토크나이저 조립 (`DQ-60`, `DQ-61`, `DQ-70`)

- **소유 구조와 확장 트레이트**: Python spaCy의 `BaseDefaults` 클래스 상속 계층을 소유 구조체 `LanguageDefaults`와 `Send + Sync` 확장 트레이트 `LanguageSpec`(`lang_code`, `defaults`)으로 치환했습니다.
- **언어 중립 데이터**: `char_classes`(유니코드 문자 클래스 패턴, 업스트림 `_units` 문자열 원문 보존), `punctuation`(접두·접미·접요 규칙 목록), `exceptions`(`base_exceptions` 176건 및 `url_pattern`), `norm_exceptions`(`BASE_NORMS` 45종), 그리고 `default_config`(원본 spaCy v3 `default_config.cfg` 원문)을 호스팅합니다.
- **조립 및 컴파일 헬퍼**: `compile_prefix_regex`, `compile_suffix_regex`, `compile_infix_regex` 자유 함수는 빈·공백 전용 목록을 `SpacyError::InvalidInput`으로 거부하고, `LanguageDefaults::compile_*_regex` 메서드는 빈 목록에서 `Ok(None)`을 반환합니다. `create_vocab`은 `BASE_NORMS`를 기본 `AttrId::Norm` 조회에 결합하되 호출자가 `lex_attr_getters`에 등록한 커스텀 계산기를 우선 적용하며, `create_tokenizer`는 컴파일된 매처와 규칙으로 `Tokenizer`를 조립합니다.

### 5-3. `lang` — 다국어 기본 언어 `xx` 및 명시적 `LanguageRegistry` (`DQ-61`, `DQ-62`, `DQ-70`)

- **다국어 `XxLanguage`**: `lang_code() == "xx"`와 `[nlp] lang = "xx"`가 설정된 `LanguageDefaults`를 제공합니다.
- **전역 싱글턴 배제 레지스트리**: `LanguageRegistry`는 표준 `BTreeMap<String, Arc<dyn LanguageSpec>>` 위에서 `&mut self` 외부 가변성과 `Send + Sync`를 만족합니다. 중복 등록은 `SpacyError::Registry`로 거부하고 `register_or_replace`로 명시적 교체를 분리하며, 미등록 언어 조회(`LanguageRegistry::get`, 불변 `builtin_language_spec`)는 정확한 언어 코드만 허용하고 `SpacyError::Domain` (`E048`)을 반환합니다(`LANG_ALIASES`는 후속 `rules` 아크로 분리).

### 5-4. `tokenizer` — `fancy-regex` 기반 비파괴적 2단계 `Tokenizer` (`DQ-63`~`DQ-70`)

- **불투명 매처 래퍼**: `fancy-regex` v0.21.0을 `SearchMatcher`와 `FindIterMatcher` 뒤로 격리합니다(`fancy-regex`가 `\UXXXXXXXX` 8자리 16진수 이스케이프와 고정 폭 lookbehind를 원문 그대로 컴파일하므로 원본 패턴 문자열을 변환 없이 보존합니다). `token_match`와 `url_match`는 바이트 오프셋 `0` 시작 매치만 인정하고, `Custom` 콜백이 반환한 오프셋은 범위 이탈·`start > end`·비UTF-8 문자 경계를 검증해 패닉 대신 `SpacyError::InvalidInput`을 반환합니다.
- **비파괴적 2단계 분할 및 캐시 분리**: 입력 문자 수 `2^30` 이상은 `E025`로 거부하고, 임의의 유효 UTF-8 입력에 대해 `doc.text() == text` 원문 무손실 불변식을 유지합니다. 1단계 접사·공백 분할과 2단계 `ORTH` 해시 시퀀스 트라이(`BTreeMap<HashId, ...>`) + 최장·좌측 우선 비겹침 필터링으로 `faster_heuristics`(기본값 `true`) 및 공백·접사 포함 특수 예외를 처리합니다. 규칙 변경은 `&mut self` 외부 가변성으로 스테이징 후 캐시를 무효화하고, 추론(`tokenize`, `pipe`, `explain`)은 `&self`와 `RwLock<PreshMap<CachedTokens>>`(상한 `DEFAULT_MAX_CACHE_SIZE = 10_000`)로 멀티스레드 동시 실행을 지원합니다.
- **특수 예외 검증·`explain()`·직렬화**: `add_special_case`는 빈 키·빈 서브토큰·`orth` 연결 불일치에 `E997`, 빈 서브토큰 `orth`에 `E031`, `AttrId::Norm` 외 속성에 `E1005`를 반환합니다. `explain()`은 내부 캐시를 우회하면서 공백 토큰을 건너뛰고 비공백 토큰을 대상으로 원본 7종 라벨(`SPECIAL-1..N`, `TOKEN_MATCH`, `URL_MATCH`, `PREFIX`, `SUFFIX`, `INFIX`, `TOKEN`)을 산출합니다. 직렬화는 spaCy 8종 키(`"vocab"`, `"prefix_search"`, `"suffix_search"`, `"infix_finditer"`, `"token_match"`, `"url_match"`, `"exceptions"`, `"faster_heuristics"`)와 단일 파일 `to_disk`/`from_disk`를 사용하며, 비제외 `Custom` 콜백은 `SpacyError::Serialization`으로 거부합니다.

### 5-5. `pipe_analysis` — 독립 순수 파이프라인 분석 (`DQ-71`)

- **단방향 독립성**: `Language`에 직접 의존하지 않는 순수 함수 모듈(`validate_attrs`, `dot_to_dict`, `analyze_pipes`)과 결정론적 `BTreeMap` 기반 보고서(`PipeAnalysisReport`, `PipeSummary`, `AttrAnalysis`)를 제공합니다.
- **정적 속성 검증과 요구 속성 추적**: `validate_attrs`는 원본 실측에 따른 `DOC_ATTRS`(52종)·`TOKEN_ATTRS`(78종) 정적 정렬 테이블과 사용자 확장 경로(`doc._.*`, `token._.*`, `span._.*`)를 허용하고, 잘못된 선언은 원본 6종 에러 코드(`E180`~`E185`)로 거부합니다. `analyze_pipes`는 토크나이저 기본 속성을 암묵 주입하지 않고 파이프라인 선행 컴포넌트의 `assigns`만 누적 추적해 미충족 요구 속성을 `problems`에 기록하며, `warn == true`일 때 `diag::emit_warning_event("pipe_analysis.missing_requires", ...)` 이벤트를 발행합니다.

### 5-6. `pipeline` — 객체 안전 `Pipe` 트레이트 및 명시적 `FactoryRegistry` (`DQ-72`, `DQ-73`)

- **객체 안전 `Pipe: Send + Sync` 계약**: `&mut Doc` 제자리 수정 기반의 `call(&self, doc: &mut Doc) -> Result<()>`와 기본 구현을 갖춘 `pipe_batch(&self, docs: &mut [Doc]) -> Result<()>`를 제공하여, 컴포넌트 실행 실패 시에도 호출자(`Language`)가 `Doc` 소유권을 복제 없이 보존하여 `ErrorHandler`에 전달할 수 있게 합니다. `name`, `is_trainable`, `labels`, `cfg`, `is_serializable`, 다운캐스트(`as_any`, `as_any_mut`), 그리고 `exclude` 기반 `to_bytes`/`from_bytes`/`to_disk`/`from_disk` 기본 구현(`is_serializable() == false` 시 `SpacyError::Serialization`, `true` 시 `cfg()` 기반 기본 직렬화 및 단일 파일 `to_disk`/`from_disk`, 복합 컴포넌트는 디렉터리 방식으로 재정의 가능)을 제공합니다.
- **전역 싱글턴 배제 팩토리 계층**: `FactoryMeta`, 읽기 전용 `FactoryContext<'a>`(파이프라인과 `Language` 간 역참조·대여 충돌 차단), 상태 없는 함수형 래퍼 `FunctionPipe`(`is_serializable() == false`), 그리고 `&mut self` 외부 가변성과 `Send + Sync`를 만족하는 명시적 `FactoryRegistry`를 제공합니다. 등록 시 `validate_attrs`로 속성을 검증하고 빈 이름·공백·중복은 `SpacyError::Registry`, 이름 내 `.` 포함은 `E853`, 미등록 팩토리 생성은 `E002`, 미등록 메타 조회는 `E967`을 반환하며, 인스턴스화 시 `meta.default_config` 위에 사용자 `pipe_cfg`를 재귀 병합합니다.

### 5-7. `language` — `Language` 오케스트레이터, 병렬 `pipe`, `from_config`, 및 직렬화 (`DQ-74`~`DQ-80`)

- **소유 구조와 동시성 경계 (`DQ-74`)**: `Language`는 `lang`, `vocab: Arc<Vocab>`, `tokenizer`, `components: Vec<PipeEntry>`, `disabled: BTreeSet<String>`, `config`, `meta: LanguageMeta`(`extra: BTreeMap<String, ExtValue>` 포함), `max_length`(기본 `1_000_000`), `batch_size`(기본 `1000`), `factories: FactoryRegistry`, `error_handler: ErrorHandler`를 소유합니다. 최상위 락을 두지 않고 추론·조회 경로는 `&self`와 `Send + Sync`로 `Arc<Language>` 멀티스레드 공유 실행을 지원하며, 파이프라인 변경 경로는 `&mut self` 외부 가변성으로 분리합니다.
- **실행 엔진과 동적 제어 (`DQ-75`, `DQ-76`)**: `make_doc`은 유니코드 문자 수(`chars().count()`) 기준으로 `max_length`를 검증하고 초과 시 `E088`을 반환합니다. `call`, `process_doc`, `call_with_disable`(미존재 `disable` 이름 무시)는 컴포넌트 실패 시 `ErrorHandler`를 호출하며 `Err`는 즉시 전파하고 `Ok(())`는 복구 후 계속 진행합니다. 임시 비활성화는 `&mut self`의 `disable_pipe`/`enable_pipe`/`disable_pipes`/`enable_pipes`(`W096` 미발행, 미존재 `E001`)와 내부 `Drop` 복원 가드로 패닉 시에도 `disabled`·`config`·`meta`를 원복하는 `with_select_pipes`(`E991`/`E992`/`E001`)를 제공합니다. 동적 CRUD는 `PipePosition`(`First`, `Last`, `Before(PipeTarget)`, `After(PipeTarget)`)과 `AddPipeOptions`로 `add_pipe`(`W119` 경고 후 config `"name"` 키 무시), `add_pipe_instance`, `add_pipe_from_source`(`W113`/`E944`), `remove_pipe`, `replace_pipe`, `rename_pipe`를 제공하며(`E001`, `E007`, `E959`, `E960`, `E967`), 7계층 학습·평가 메서드는 `training` 아크로 분리합니다.
- **무의존성 병렬 `pipe` 및 `pipe_tuples` (`DQ-77`)**: `pipe`, `pipe_with_options`, 그리고 컨텍스트 타입에 `Send` 제약을 요구하지 않는 `pipe_tuples`는 지연 이터레이터를 반환하고 각 배치에서 활성 컴포넌트의 `pipe_batch`를 순차 호출합니다. `PipeOptions::batch_size == Some(0)`은 `SpacyError::InvalidInput`으로 거부하며, `n_process`는 `1` 단스레드, `0` 가용 코어 자동 사용, `> 1` 지정 워커 수로 `std::thread::scope` 위에서 `&self`를 공유 실행한 뒤 입력 순서대로 결정론적으로 재조립합니다.
- **`from_config` 조립 및 `config`/`meta` 자동 동기화 (`DQ-78`, `DQ-79`)**: `Language::from_config`와 `from_config_with_options`는 `[nlp] lang` 검증(`E985`, `E993`, `E958`), 언어 기본 설정 + 사용자 `config` 재귀 병합 + `overrides` + `Config::interpolate()`, 주입 `Vocab` 언어 검증(`E150`), `RegistryHub` 연동 공개 뉴타입 래퍼 3종(`TokenizerFactory`, `BeforeCreationCallback` [`E943`], `LanguageCallback` [`E942`])을 통한 `@tokenizers`·`[nlp]` 생애주기 콜백 해석, 기본 `[nlp.vectors]`(`@vectors = "spacy.Vectors.v1"` 단독) 통과 및 그 외 커스텀·비어 있지 않은 벡터 설정의 `O-4` 거부, `[nlp] pipeline` 순서의 `factory` 및 로컬 디렉터리 `source` 복사(`E956`, `E984`, `E050`, `E944`), 그리고 `disabled`·`enable`·`exclude` 해석(`E1042`, `W123`)을 수행합니다. 모든 파이프라인 변경과 역직렬화 경로에서 `LanguageMeta` 동적 필드(`pipeline`, `components`, `disabled`, `labels`, `vectors`)와 `self.config`(`nlp.pipeline`, `nlp.disabled`, `nlp.batch_size`, `components.*`, `training.score_weights`, 존재 시 `initialize.components`)를 자동 동기화하면서 사용자 지정 `meta` 필드를 보존합니다.
- **`exclude` 기반 직렬화 및 `load_from_disk` (`DQ-80`)**: `to_bytes`, `from_bytes`, `to_disk`, `from_disk`는 `meta.json`(`"meta"`), `config.cfg`(`"config"`), `vocab`, `tokenizer`(`"vocab"` 제외), 및 `is_serializable() == true` 컴포넌트(`"vocab"` 제외, `FunctionPipe` 등 비직렬화 컴포넌트는 상태 저장 건너뜀)를 결정론적으로 직렬화합니다. 역직렬화는 알파벳순이 아닌 명시적 순서(`config.cfg` -> `meta.json` -> `vocab` -> `tokenizer` -> 직렬화 가능 `components`)로 실행해 `vocab` 선행 복원을 보장하며, 제외되지 않은 필수 항목 누락을 명시적 오류(`from_disk`/`load_from_disk`: `E052`/`E053`/`E054`, `from_bytes`: `SpacyError::Serialization`)로 거부합니다. `Language::load_from_disk`는 `meta.json`과 `config.cfg` 검증, 조립, 상태 복원을 단일 경로로 제공합니다(`options.meta` 명시 제공 또는 `"meta"` 제외 시에는 `meta.json` 부재 허용).

### 5-8. `util` 및 `blank` 상위 로더 (`DQ-81`, `DQ-82`, `DQ-83`)

- **`spacy_language::util`**: `pub use spacy_core::util::*;`로 1계층 저수준 보조 함수를 재노출하고, `get_lang_class`(`E048`), `get_lang_class_from_registry`, `load_config`(`E053`), `load_config_from_str`, `load_model_from_config`, 그리고 `Language::load_from_disk`와 단일 경로로 통합된 `load_model_from_path`를 제공합니다.
- **`blank` 및 `blank_with_options`**: `LanguageSpec::defaults().config`와 사용자 `config`를 병합하고 `[nlp] lang` 불일치를 `E958`로 거부한 뒤 `Language::from_config_with_options` 단일 경로로 `Language`를 생성합니다. 최상위 `spacy::load`는 `ml` 아크로 분리하여 미노출을 유지합니다(`DQ-83`).

---

## 6. `spacy-rules` 5~6계층 아키텍처와 공개 계약 (`DQ-85`~`DQ-110`)

`crates/spacy-rules`는 `#![deny(unsafe_code)]`와 단방향 의존성(`spacy-rules -> spacy-language -> spacy-core -> spacy-infra`) 아래 신규 외부 크레이트 추가 없이 5계층 규칙 매칭·지식 베이스(`matcher`, `kb`), 비신경망 6계층 규칙 파이프라인(`pipeline`), 외부 사전 적재(`lookups`), 언어 별칭 및 영어 언어 모듈(`lang`), 내부 진단(`diag`), 그리고 통합 조립 진입점(`util` 및 크레이트 루트)으로 구성됩니다(`DQ-85`, `DQ-98`, `DQ-109`).

### 6-1. 5계층 규칙 매칭 엔진 (`matcher` · `DQ-86`~`DQ-91`, `DQ-97`)

- **`levenshtein` (`DQ-86`, `DQ-97`)**: 순수 안전 Rust 유니코드 스칼라 기반 편집 거리 `levenshtein(a, b)`과 `levenshtein_compare(a, b, max_dist)`를 제공합니다. `max_dist < 0`일 때는 두 번째 인자 `pattern_text`의 유니코드 문자 길이 `n`을 기준으로 `max(2, (0.3 * n as f64).round_ties_even() as usize)`(Python `round()` 은행가 반올림 경계 일치)를 산출해 대소문자를 구분하여 비교합니다.
- **공통 토큰 패턴 스키마 (`pattern` · `DQ-87`, `DQ-97`)**: `TokenPattern`, `PatternOp`, `AttrMatcher`, `ExtMatcher`, 불투명 정규식 래퍼 `CompiledRegex`(`fancy-regex` 격리), 및 JSON/`ExtValue` 상호 변환을 제공합니다. `validate = false`에서는 37종 속성(`schemas.py` 35종 + `PREFIX`·`SUFFIX`)과 `"OP": "1"`·대소문자 비구분 키 정규화를 허용하고, `validate = true`에서는 원본 엄격 스키마(`PREFIX`·`SUFFIX` 제외, 전소문자 또는 전대문자 키만 허용, `ENT_IOB` 딕셔너리 연산자 불허)를 적용합니다. `REGEX`·`FUZZY*` 내부 `IN`/`NOT_IN` 중첩 구문, 한 속성 내 다중 연산자 `All` AND 결합, `REGEX` 부분 일치, `MORPH` 다중값 전개 집합 비교, 및 에러 코드 6종(`E152`, `E153`, `E011`, `E126`, `E012`, `E154`)을 지원합니다.
- **`Matcher`·`PhraseMatcher`·`filter_spans` (`DQ-88`, `DQ-89`, `DQ-90`, `DQ-97`)**:
  - `Copy` 타입 `Match`, `GreedyMode::{First, Longest}`, `MatchOptions`(`greedy`, `allow_missing`), 및 빈 스팬 제외·전체 범위 겹침 검사·안정 정렬 기반의 `filter_spans`·`filter_match_spans`를 제공합니다.
  - `Matcher`는 결정론적 안전 Rust NFA로 수량자(`!`, `?`, `+`, `*`, `{n}`, `{n,m}`)를 평가하고, `PhraseMatcher`는 결정론적 `BTreeMap<HashId, TrieNode>` 트라이와 `remove` 시 빈 분기 정리를 구현합니다.
  - 두 매처 모두 규칙 변경은 `&mut self`, 추론(`call`, `call_span`)은 `&self`와 `Send + Sync`로 분리하며, `on_match` 콜백이 등록된 규칙이 일치할 때 읽기 전용 `call`을 호출하면 무음 누락 없이 `SpacyError::InvalidInput`을 반환해 `call_mut` 사용을 강제합니다. `on_match` 콜백이 등록된 매처의 직렬화는 `SpacyError::Serialization`으로 거부합니다. `call_span`은 문서 절대 인덱스를 반환하며, 빈 매처 `[W036]` 경고는 원본과 동일하게 `Matcher`만 발행하고 미등록 키 삭제는 모든 매처에서 `E175`를 반환합니다.
- **`DependencyMatcher` (`DQ-91`, `DQ-97`)**: `DepRelOp`에 기본 12종과 방향성 자식·부모 연산자 8종(`>+`, `>-`, `>++`, `>--`, `<+`, `<-`, `<++`, `<--`)을 합한 원본 Semgrex 연산자 20종 전체를 수용합니다. `RIGHT_ATTRS`의 `OP`는 `One`/`"1"`/`Exact(1)`과 `Not`(`"!"`)만 허용하고 그 외 수량자는 등록 시 `E1016`으로 거부하며, `call_span`도 문서 절대 인덱스로 통일했습니다.

### 6-2. 5계층 지식 베이스 (`kb` · `DQ-92`~`DQ-95`, `DQ-97`, `O-4`)

- **객체 안전 트레이트와 `Candidate` (`DQ-92`)**: `KnowledgeBase: Send + Sync` 트레이트, `Candidate`(`entity_freq: f32` 및 `entity_vector()` `O-4` 경계), 및 자유 함수 `get_candidates`·`get_candidates_batch`를 제공합니다.
- **`InMemoryLookupKB` (`DQ-93`, `DQ-94`, `DQ-95`, `DQ-97`)**: `BTreeMap` 기반 결정론적 저장소로 엔티티·별칭 CRUD를 구현합니다. 중복 등록 시 `[W018]`/`[W017]`/`[W024]` 경고 발행 후 무시하고, `remove_entity`(`E134`)는 별칭에서 해당 후보를 제거한 뒤 빈 별칭 엔트리도 정리하며, `remove_alias`는 `E176`, `set_entities`는 슬라이스 길이 불일치 `E140`을 우선 검증하고 기존 테이블을 초기화합니다. 사전 확률은 누적 합 `> 1.00001`과 개별 값 `< 0.0`·`> 1.0`·`!is_finite()`에 모두 `E133`을 반환합니다. `entity_vector_length > 0` 생성, 비어 있지 않은 벡터 입력, 벡터 조회 및 비어 있지 않은 벡터 페이로드 역직렬화는 모두 `SpacyError::Unimplemented { deferred_id: "O-4" }`를 반환합니다. 직렬화는 `to_bytes`/`from_bytes` 4종 키 번들(`"header"`, `"entity_vectors"`, `"entries"`, `"aliases"`)과 `exclude` 지원 디렉터리 `to_disk`/`from_disk`(`"contents"` + `"strings.json"`, `E928`/`E929`)를 제공합니다.

### 6-3. 비신경망 6계층 규칙 파이프라인 (`pipeline` · `DQ-98`~`DQ-105`)

- **모듈 통합 및 내장 팩토리 등록 (`DQ-98`)**: `spacy_rules::pipeline`은 `pub use spacy_language::pipeline::*;`으로 4계층 파이프라인 기반 타입을 함께 재노출하고, 7종 비신경망 규칙 팩토리(`"sentencizer"`, `"merge_entities"`, `"merge_subtokens"`, `"entity_ruler"`, `"attribute_ruler"`, `"span_ruler"`, `"lemmatizer"`)를 등록하는 `register_builtin_factories`와 `builtin_factory_registry`를 제공합니다. 모든 컴포넌트는 `Pipe: Send + Sync`를 구현하여 설정·패턴 수정은 `&mut self`, 추론(`call`, `pipe_batch`)은 `&self`로 분리하며 7계층 평가 메서드(`score`)는 후속 `training` 아크로 분리합니다.
- **`Sentencizer` (`DQ-99`)**: 128종 `DEFAULT_PUNCT_CHARS` 기반 `BTreeSet<String>`과 `overwrite`(기본 `false`)를 소유하며, 연속 구두점·닫는 따옴표·말미 구두점 처리, `Dep` 어노테이션 문서에서의 `E043` 전파 유지, `cfg()` 동기화, 및 `exclude` 기반 MessagePack `to_bytes`/`from_bytes`와 단일 JSON 파일 `to_disk`/`from_disk`(`.json` 호환 폴백 포함)를 구현합니다.
- **`merge_entities`·`merge_subtokens` (`DQ-100`)**: 자유 함수와 비직렬화(`is_serializable() == false`, `retokenizes = true`) 강타입 `Pipe` 구조체 `MergeEntities`·`MergeSubtokens`(기본 `label = "subtok"`)을 병행 제공합니다. 단일 `Doc::retokenize` 트랜잭션으로 원자적 병합을 수행하며, `merge_entities`는 `ent.root`의 `tag`·`dep`·`ent_type`을 전달하고, `merge_subtokens`는 미파싱 문서(`Dep` 부재)를 무변경 통과시키며 매치 구간을 `[start, min(end + 1, doc.len()))`로 클램핑한 뒤 `filter_match_spans`를 적용합니다.
- **매처 기반 규칙 컴포넌트 3종 (`DQ-101`~`DQ-104`)**:
  - 공통으로 강타입 패턴 모델과 원본 JSON/JSONL(`.gz` 투명 압축 포함) 입출력을 병행 제공하고 외부 타입 노출과 비직렬화 `on_match` 콜백을 배제해 `is_serializable() == true`를 보장합니다.
  - `EntityRuler` (`DQ-102`): `Matcher` + `PhraseMatcher` + 내장 `Tokenizer`(`with_tokenizer`, `add_phrase_docs` 지원), `EntityRulerPattern`, `ent_id_sep`(기본 `"||"`), 팩토리 키 `"overwrite_ents"`, `W036`/`E097`/`E1024`/`E1023`/`E146`, 길이·시작 위치 우선 비겹침 병합, 및 `.jsonl(.gz)`·디렉터리 직렬화를 구현합니다.
  - `AttributeRuler` (`DQ-103`): `Matcher`(`allow_missing = true`)와 등록 순번 오름차순 규칙 적용, 음수 포함 `index` 오프셋(`E1001`), `TokenMut` 11종 속성 + `"_"` 사용자 확장 지원, `ORTH`/`TEXT`·미지원 속성·형식 오류 엄격 거부(`SpacyError::InvalidInput`, 잘못된 `ENT_IOB` `E1025`), `load_from_tag_map` 및 `load_from_morph_rules`, 그리고 `vocab`/`patterns` 직렬화를 구현합니다.
  - `SpanRuler` (`DQ-104`): `SpanGroup`(`spans_key` 기본 `Some("ruler")`)과 선택적 `doc.ents`(`annotate_ents`, 겹침 시 `E854`) 갱신, 구조체 기본 `overwrite = false` 및 팩토리 기본 `overwrite = true`, 3종 등록 필터(`"spacy.first_longest_spans_filter.v1"`, `"spacy.prioritize_new_ents_filter.v1"`, `"spacy.prioritize_existing_ents_filter.v1"`)의 교체형 적용, 및 `SpanFilterPolicy::Custom` 직렬화 시 `SpacyError::Serialization` 거부를 구현합니다.
- **`Lemmatizer` (`DQ-105`)**: 비신경망 모드 `LemmatizerMode::{Lookup, Rule}`(미지원 모드 `E1003`), 컴포넌트 소유 `Lookups`, 직렬화 가능 전략 `LemmatizerLangRules::{Default, English}`, 단일 `"lemmatizer"` 팩토리(`default_config["mode"] = Null`로 영어는 `"rule"`+`English`, 그 외 언어는 `"lookup"` 자동 선택 및 `cfg()`에 구체 모드 기록), 필수 테이블 누락 시 실행 `E1004`·비제외 역직렬화 `E912`, 존재하는 빈 테이블 진단 경고 후 폴백, `rule` 모드 `POS` 미설정 `[W108]` 경고, 그리고 `vocab`/`lookups` 직렬화를 구현합니다. 신경망 `EditTreeLemmatizer`는 후속 `ml` 아크로 분리합니다.

### 6-4. 외부 사전 적재(`lookups`), 언어 별칭(`LANG_ALIASES`), 영어 모듈(`en`), 및 통합 조립 (`DQ-106`~`DQ-110`)

- **`spacy_rules::lookups` (`DQ-106`)**: `pub use spacy_core::lookups::*;`을 재노출하고, 대용량 사전(`spacy-lookups-data`) 비내장 원칙에 따라 `.json`, `.json.gz`, `.msgpack`, `.msgpack.gz`, `lookups.bin`을 결정론적으로 적재·검증하는 `load_table_from_file`, `load_lookups_from_dir`, `validate_lemmatizer_lookups`와 `Lemmatizer::from_lookups_dir`/`load_lookups_from_dir`를 제공합니다. 경로 부재, 비디렉터리·빈 디렉터리, 손상 페이로드, 스키마 불일치는 모두 명시적 `SpacyError`로 거부합니다.
- **`spacy_rules::lang` 및 `lang::en` (`DQ-107`, `DQ-108`)**:
  - `LANG_ALIASES`(73개 정규 코드 키, 94개 별칭 매핑)와 `resolve_lang_alias`를 제공하고, `get_lang_spec_from_registry`는 사용자 `LanguageRegistry`에 직접 등록된 코드를 먼저 조회한 뒤 미등록 시에만 별칭을 적용하며 미등록 코드는 `E048`로 거부합니다.
  - `EnLanguage: LanguageSpec`은 영어 `TOKENIZER_INFIXES`(및 기본 접두·접미사, `fancy-regex` 무수정 컴파일 검증), 326개 `STOP_WORDS`, 988건 `TOKENIZER_EXCEPTIONS`(`BASE_EXCEPTIONS` 176 + 영어 812), 영어 `like_num`(`NUM_WORDS` 42, `ORDINAL_WORDS` 41, 분수·서수), `EN_NORM_EXCEPTIONS`(&[]) + `BASE_NORMS`(45종) 결합, `english_is_base_form`, 그리고 순수 함수 `syntax_iterators::noun_chunks(&Doc) -> Result<Vec<SpanRecord>>`(`Dep` 누락 시 `E029`)을 제공합니다.
- **전역 싱글턴 배제 통합 조립 진입점 (`DQ-109`, `DQ-110`)**: `spacy_rules` 루트와 `spacy_rules::util`은 호출자가 레지스트리를 생략(`None`)했을 때만 `builtin_language_registry()`(`xx`, `en`)와 `builtin_factory_registry()`(7종 규칙 팩토리)를 기본 주입하는 `blank`, `blank_with_options`, `from_config`, `from_config_with_options`, `load_from_disk`, `load_from_disk_with_options`, `util::get_lang_class*`, `util::load_model_from_config`, `util::load_model_from_path`를 제공합니다. 호출자가 명시적으로 전달한 `lang_registry`·`factory_registry`는 덮어쓰지 않고 보존하며, 최상위 `spacy`(`src/lib.rs`)가 이 경로를 단일 파사드로 재노출합니다.

---

## 7. 전역 아키텍처 불변식 및 설계 원칙

1. **Python spaCy 동등 경험 (`F-1`)**: 공개 타입명, `_` 접미사 조회 관례, 비트 호환 해시, `.cfg` 문법, `[E###]`·`[W###]` 진단 코드 체계, `Tokenizer::explain()` 7종 라벨, `.spacy` 직렬화 규약, 5계층 매처·지식 베이스, 비신경망 6계층 규칙 파이프 7종, `LANG_ALIASES`와 영어 규칙팩, 그리고 `spacy::blank("en")`·`from_config`·`load_from_disk` 실행 흐름에서 Python spaCy 사용자가 최소한의 학습 비용으로 동일한 결과를 얻도록 설계합니다.
2. **시점 중립성 및 외부 의존성 통제 (`F-2`, `DQ-3`)**: 워크스페이스 전역에서 `edition = "2024"`와 안정 도구 체인을 유지하며, nightly 기능과 실험적 피처를 금지합니다. 모든 외부 의존성은 루트 `[workspace.dependencies]` 한 곳에서만 선언하고, 외부 크레이트의 타입과 에러는 내부 래퍼와 `SpacyError` 뒤로 격리합니다.
3. **표준 소유권과 무패닉 안전성 규율 (`DQ-9`)**: 모든 크레이트 루트에 `#![deny(unsafe_code)]`를 선언하며, Rust 표준 소유권과 대여 규칙을 사용합니다. 프로덕션 코드에서는 `unsafe`, `.unwrap()`, `// INVARIANT:` 없는 `.expect()`, `panic!()`, `todo!()`, `unimplemented!()`, 에러를 삼키는 `let _ = ...`, 미지 값을 기본값으로 덮는 `.unwrap_or_default()`를 금지하고 모든 실패를 `Result<T, SpacyError>`로 전파합니다.
4. **외부 가변성, 락 분리, 및 결정론 (`DQ-14`, `DQ-23`, `DQ-39`, `DQ-51`, `DQ-62`, `DQ-66`, `DQ-73`, `DQ-74`, `DQ-89`, `DQ-98`, `DQ-101`, `DQ-109`)**: 전역 가변 싱글턴을 전면 배제합니다. `Doc`, `SpanGroup`, `Table`, `Lookups`, `DocBin`, `Registry`, `Config`, `LanguageRegistry`, `FactoryRegistry`, `Language`, `Matcher`, `PhraseMatcher`, `DependencyMatcher`, `InMemoryLookupKB`, 및 7종 규칙 컴포넌트는 `&mut self` 외부 가변성과 `&self` `Send + Sync` 추론 경계를 유지합니다. 다중 문서·스레드가 공유하는 `StringStore`·`Morphology`·`Vocab` 및 `Tokenizer` 내부 청크 캐시만 독립된 `RwLock` 경계와 중첩 락 금지 규약으로 보호합니다. 직렬화·순회·병렬 재조립 경로는 `BTreeMap`·`BTreeSet`·명시적 순서 인덱스·고정 시드 해셔만 사용하여 완전한 결정론을 보장합니다.
5. **공개 리포지토리 추적 경계 및 검증 자동화 (`DQ-5`, `DQ-6`, `DQ-18`)**: `docs/decisions/`와 `docs/architecture.md`는 Git 추적 대상에 포함해 누구나 `cargo xtask ci` 5단계(`fmt`, `clippy`, `test`, `doc`, `check-ledger`)를 동일하게 재현할 수 있도록 보장합니다.

---

## 8. 이연 현황 및 후속 아크 진입 경계

### 이연 항목 현황 (`docs/decisions/deferred.json`)

| ID | 제목 | 현재 상태 | 현황 요약 및 재개 조건 (`reopen_trigger`) |
|---|---|---|---|
| `O-1` | Python spaCy 에러 코드 체계 매핑 도입 | **닫힘 (소비)** | `core-1`에서 `DQ-29`(`SpacyError::Domain`, `code()`)로 소비하여 공식 종료했습니다. |
| `O-2` | `tracing` 기반 구조화 로깅 도입 | **닫힘 (소비)** | `language-1`에서 `DQ-59`(`tracing` 파사드 도입 및 `[W###]` 구조화 진단 헬퍼, 구독자 크레이트 미포함)로 소비하여 공식 종료했으며, `spacy-language` 및 `spacy-rules`의 경고·진단 경로(`W017`, `W018`, `W024`, `W036`, `W108`, `W113`, `W119`, `W123`, 구조화 경고 이벤트)에서 실사용하고 있습니다. |
| `O-3` | 외부 아레나 할당기(`bumpalo` 등) 도입 여부 재검토 | 살아 있음 | `core-2` 릴리스 벤치마크(`DQ-56`, `tests/bench_o3.rs`) 실측 결과, 워밍업 `Vocab` 기준 20토큰 문서 10,000건 배치 생성이 **초당 421만 토큰(`4.21M tokens/sec`, 문서당 평균 `4.752 us`)**, 10,000토큰 단일 문서 워밍업 생성이 **초당 1,932만 토큰(`0.518 ms`)** 을 달성하여 기준치(`1.00M tokens/sec`)를 크게 상회했습니다. 이에 따라 외부 아레나 할당기를 도입하지 않고, 향후 상태 전이 파서 단계의 병목 검증을 대비해 `"살아 있음"` 상태를 유지합니다. |
| `O-4` | `srsly` `msgpack_numpy` 바이너리 확장 타입 지원 | 살아 있음 | 후속 `ml` 아크에서 텐서 데이터 구조와 단어 벡터·엔티티 벡터·모델 가중치의 MessagePack 적재를 구현할 때 재개합니다. 현재 `Vectors`, `Doc`/`Token`/`Span` 벡터 연산, `InMemoryLookupKB`·`Candidate` 엔티티 벡터, 비어 있지 않은 `tensor` 페이로드, 및 커스텀·비어 있지 않은 `[nlp.vectors]` 설정은 모두 `SpacyError::Unimplemented { deferred_id: "O-4" }` 경계를 유지합니다. |

### 후속 아크 진입 경계

- **후속 `ml` 아크 (행렬 · 텐서 · `O-4` · `Vectors` 실구현 · 신경망 파이프 · `EditTreeLemmatizer` · `spacy::load`)**: `blis`·`thinc` 대체 텐서·신경망 계층, `O-4`(`msgpack_numpy`) 바이너리 확장 및 실제 `Vectors`·`InMemoryLookupKB` 벡터 행렬·유사도 연산, 신경망 기반 `Pipe` 컴포넌트(`Tok2Vec`, `Tagger`, `Morphologizer`, `DependencyParser`, `EntityRecognizer`, `TextCategorizer`, `SpanCategorizer`, `EntityLinker`, `EditTreeLemmatizer`), 그리고 패키지명 기반 사전학습 모델 적재용 최상위 `spacy::load`(`DQ-83`)를 정식 옵션 시그니처와 함께 도입합니다.
- **후속 `training` 아크 (7계층 학습 · 평가 · 시각화 · CLI)**: `Example`, `Corpus`, `Scorer`, 컴포넌트별 `score` 평가 메서드(`DQ-98`), 옵티마이저 기반 `Language` 학습·평가 루프(`initialize`, `update`, `evaluate`, `rehearse`, `resume_training`, `DQ-76`), `Tokenizer::score`, `displacy`, 및 `cli` 도구를 4~6계층 위에 단방향으로 구축합니다.
