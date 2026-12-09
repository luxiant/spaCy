# spaCy Rust 포팅 아키텍처 (`docs/architecture.md`)

이 문서는 Rust 기반 spaCy 포팅 프로젝트의 워크스페이스 구조, 계층 경계, `spacy-infra`와 `spacy-core` 1~3계층의 공개 계약, 전역 설계 불변식, 이연 현황, 그리고 차기 4계층 파이프라인 아크로 이어지는 진입 경계를 기술합니다. 본 문서의 모든 설계 근거는 `docs/decisions/` 아래 결정 원장의 확정 항목과 일치합니다.

---

## 1. 워크스페이스 및 계층 구조 (`DQ-1`, `DQ-4`, `DQ-28`)

프로젝트는 멀티 크레이트 Cargo Workspace 구조를 채택하며(`DQ-1`), 루트 `Cargo.toml`의 `members = [".", "crates/spacy-infra", "crates/spacy-core", "crates/xtask"]`로 4개 크레이트를 관리합니다. 리포지토리 루트 패키지는 워크스페이스 루트이자 최상위 파사드 크레이트 `spacy`(`src/lib.rs`)를 겸합니다(`DQ-4`). `infra` 아크의 기반 프리미티브는 `crates/spacy-infra`에, `core` 아크의 1~3계층 자연어 처리 도메인 자료구조와 직렬화 계층은 `crates/spacy-core`에 배치하며(`DQ-28`), 저장소 검증과 통합 품질 게이트는 순수 Rust 크레이트 `crates/xtask`가 전담합니다(`DQ-6`).

### 단방향 계층 의존성 다이어그램

```mermaid
flowchart TD
    spacy["spacy (최상위 파사드 크레이트 · src/lib.rs)"]
    pipeline["4계층 파이프라인 · 5계층 규칙 (차기 아크 · Tokenizer/Language/Matcher)"]
    ml["ML · 텐서 계층 (후속 아크 · blis/thinc 대체)"]
    core["crates/spacy-core (core 아크 구현 완료 · 1~3계층 도메인·어휘·문서)"]
    infra["crates/spacy-infra (infra 아크 완료 · 6개 기반 모듈)"]
    xtask["crates/xtask (원장 검증 및 통합 CI 실행기)"]

    spacy --> pipeline
    spacy --> ml
    spacy --> core
    spacy --> infra
    pipeline --> core
    pipeline --> infra
    ml --> core
    ml --> infra
    core --> infra
    xtask -. "저장소 메타 검증 (독립 도구)" .-> infra
    xtask -. "원장·표지 검증" .-> core
```

### 계층 경계 및 외부 의존성 규칙

1. **단방향 의존성 유지**: 최상위 파사드 `spacy`는 `spacy-core`와 `spacy-infra`에 의존하고, `spacy-core`는 `spacy-infra`에만 단방향으로 의존합니다(`spacy` -> `spacy-core` -> `spacy-infra`). `spacy-infra`는 어떠한 자연어 처리 도메인 타입이나 상위 크레이트에도 의존하지 않습니다.
2. **외부 의존성 6종 통제 및 압축 백엔드 격리**: 워크스페이스 루트 `[workspace.dependencies]`는 승인된 외부 크레이트 6종(`thiserror`, `serde`, `serde_json`, `rmp-serde`, `serde-saphyr`, `flate2`)만 선언합니다. `spacy-core`는 내부 `spacy-infra`와 기존 `serde`만 소비하며, `flate2`는 `spacy-infra::serde` 내부로만 격리하여 압축 구현 세부 사항이 상위 크레이트로 번지지 않도록 차단합니다(`DQ-3`, `DQ-55`).
3. **최상위 파사드 단일 진입점**: 외부 소비자는 루트 `spacy` 크레이트 하나만 의존하면 내부 계층의 공개 API를 별도의 `prelude` 모듈 없이 일관된 경로로 사용할 수 있습니다. `src/lib.rs`는 `spacy_infra`의 6개 모듈(`error`, `hash`, `map`, `serde`, `registry`, `config`)과 핵심 타입(`Result`, `SpacyError`, `Registry`, `RegistryHub`, `FactoryFn`, `FactoryOutput`, `Config`, `ConfigSection`, `ConfigValue`, `ResolvedConfig`, `ResolvedNode`, `ResolvedSection`, `zlib_compress`, `zlib_decompress`)에 더해, `spacy_core`의 1~3계층 14개 모듈(`typedefs`, `parts_of_speech`, `symbols`, `attrs`, `structs`, `util`, `strings`, `lex_attrs`, `lexeme`, `morphology`, `lookups`, `vectors`, `vocab`, `tokens`)과 핵심 공개 타입 전량을 재노출합니다.
4. **도구 크레이트 분리**: `crates/xtask`는 라이브러리 배포 표면에 포함되지 않는 워크스페이스 전용 개발 도구로서, `cargo xtask check-ledger`와 `cargo xtask ci`를 외부 스크립트 런타임 없이 실행합니다.

---

## 2. Explosion 원본 생태계와 Rust 대체 매핑

아래 표는 `infra` 아크와 `core` 아크(1~3계층)에서 구현을 완료한 Rust 대체 매핑, 의도적으로 기각한 항목 3종, 그리고 후속 아크로 분리한 영역을 정리합니다.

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
| Python `pickle` | 기각 | 임의 바이트코드 실행에 따른 보안 위험과 Rust 런타임 부적합성 때문에 지원을 기각합니다. | `rej:pickle-serialization` |
| `catalogue` `entry_points` | 기각 | 외부 패키지 런타임 자동 스캔은 정적 링크 중심의 Rust 크레이트 구조와 맞지 않으므로 기각합니다. | `rej:catalogue-entry-points` |
| 리플렉션 기반 `fill_config` | 기각 | Rust는 런타임 함수 시그니처 리플렉션을 지원하지 않으므로 `Default + Serialize` 구조체와 `Config::merge` 조합으로 대체합니다. | `rej:reflection-fill-config` |
| `Tokenizer`, `pipe_analysis`, `Language`, `Pipe`, `spacy::blank` | 차기 4계층 파이프라인 아크 | 3계층 `Doc`·`Vocab`과 `spacy_infra::config`·`registry`를 결합하여 토크나이저와 파이프라인 실행 엔진을 구축합니다. | `DQ-41`, `O-2` |
| `Matcher`, `PhraseMatcher`, `DependencyMatcher`, `EntityRuler`, KB, 언어 규칙 | 후속 `rules` 아크 | 5계층 규칙 매처, 지식 베이스, 그리고 개별 언어 규칙 데이터팩을 분리하여 구축합니다. | `F-1` |
| `blis`, `thinc`, `msgpack_numpy` | 후속 ML·텐서 아크 | 행렬 연산, 텐서 표현, 신경망 레이어, 단어 벡터 저장소, 및 `msgpack_numpy` 바이너리 확장을 별도 ML 계층에서 구축합니다. | `DQ-40`, `DQ-46`, `O-4` |

---

## 3. `spacy-infra` 6개 모듈 경계와 공개 계약

`crates/spacy-infra`는 `#![deny(unsafe_code)]` 아래 다음 6개 공개 모듈로 구성되며, 외부 크레이트 타입과 에러를 공개 시그니처 밖으로 노출하지 않습니다(`DQ-3`, `DQ-7`).

### 3-1. `spacy_infra::error` (`DQ-7`, `DQ-8`, `DQ-20`, `DQ-29`, `O-1`)

- **책임**: 워크스페이스 전역에서 공유하는 통합 에러 열거형 `SpacyError`와 결과 별칭 `pub type Result<T> = std::result::Result<T, SpacyError>`를 제공합니다.
- **공개 계약**: `#[non_exhaustive]` 열거형으로서 `Io(std::io::Error)`, `Serialization { format, message }`, `InvalidInput(String)`, `UnknownVocabulary { vocabulary, value }`, `Unimplemented { deferred_id }`, `Internal(String)`, `Registry(String)`, `Config(String)`, 그리고 `Domain { code: &'static str, message: String }`의 9개 변형을 정의합니다(`DQ-29`). `SpacyError::domain(code, message)` 생성자와 `SpacyError::code(&self) -> Option<&'static str>` 조회 메서드를 통해 Python spaCy 도메인 에러 코드(`E018`, `E030`, `E031`, `E043`, `E102`, `E166`, `E1010`, `E1014` 등)를 `[<code>] <message>` 형식으로 일관되게 보고합니다(`O-1` 소비 종료).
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
- **`util` (`DQ-41`)**: 상위 `Language`를 알지 못하는 저수준 `exclude` 필터링 기반 MessagePack 번들(`to_bytes_map`, `from_bytes_map`) 및 디렉터리 입출력(`to_disk_dir`, `from_disk_dir`, `ensure_path`)만 분리 배치하여 차기 4계층과의 순환 의존성을 구조적으로 차단합니다.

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

## 5. 전역 아키텍처 불변식 및 설계 원칙

1. **Python spaCy 동등 경험 (`F-1`)**: 공개 타입명, `_` 접미사 조회 관례, 비트 호환 해시, `.cfg` 문법, 에러 코드 체계, 그리고 `.spacy` 직렬화 규약에서 Python spaCy 사용자가 최소한의 학습 비용으로 동일한 결과를 얻도록 설계합니다.
2. **시점 중립성 및 외부 의존성 통제 (`F-2`, `DQ-3`)**: 워크스페이스 전역에서 `edition = "2024"`와 안정 도구 체인을 유지하며, nightly 기능과 실험적 피처를 금지합니다. 모든 외부 의존성은 루트 `[workspace.dependencies]` 한 곳에서만 선언하고, 외부 크레이트의 타입과 에러는 내부 래퍼와 `SpacyError` 뒤로 격리합니다.
3. **표준 소유권과 무패닉 안전성 규율 (`DQ-9`)**: 모든 크레이트 루트에 `#![deny(unsafe_code)]`를 선언하며, Rust 표준 소유권과 대여 규칙을 사용합니다. 프로덕션 코드에서는 `unsafe`, `.unwrap()`, `// INVARIANT:` 없는 `.expect()`, `panic!()`, `todo!()`, `unimplemented!()`, 에러를 삼키는 `let _ = ...`, 미지 값을 기본값으로 덮는 `.unwrap_or_default()`를 금지하고 모든 실패를 `Result<T, SpacyError>`로 전파합니다.
4. **외부 가변성, 락 분리, 및 결정론 (`DQ-14`, `DQ-23`, `DQ-39`, `DQ-51`)**: 개별 문서·컬렉션(`Doc`, `SpanGroup`, `Table`, `Lookups`, `DocBin`, `Registry`, `Config`)은 `&mut self` 외부 가변성과 `Send + Sync` 경계를 유지하고, 다중 문서가 공유하는 `StringStore`·`Morphology`·`Vocab`만 독립된 `RwLock` 경계와 중첩 락 금지 규약으로 보호합니다. 직렬화 및 순회 경로는 `BTreeMap`·`BTreeSet`·명시적 삽입 순서 벡터와 고정 시드 해셔만 사용하여 완전한 결정론을 보장합니다.
5. **공개 리포지토리 추적 경계 및 검증 자동화 (`DQ-5`, `DQ-6`, `DQ-18`)**: `docs/decisions/`와 `docs/architecture.md`는 Git 추적 대상에 포함해 누구나 `cargo xtask ci` 5단계(`fmt`, `clippy`, `test`, `doc`, `check-ledger`)를 동일하게 재현할 수 있도록 보장합니다.

---

## 6. 이연 현황 및 차기 아크 진입 경계

### 이연 항목 현황 (`docs/decisions/deferred.json`)

| ID | 제목 | 현재 상태 | 현황 요약 및 재개 조건 (`reopen_trigger`) |
|---|---|---|---|
| `O-1` | Python spaCy 에러 코드 체계 매핑 도입 | **닫힘 (소비)** | `core-1`에서 `DQ-29`(`SpacyError::Domain`, `code()`)로 소비하여 공식 종료했습니다. |
| `O-2` | `tracing` 기반 구조화 로깅 도입 | 살아 있음 | 차기 4계층 파이프라인 실행 경로(`Language`, `Pipe`)에서 구조화 진단 이벤트 발행이 필요해질 때 재개합니다. |
| `O-3` | 외부 아레나 할당기(`bumpalo` 등) 도입 여부 재검토 | 살아 있음 | `core-2` 릴리스 벤치마크(`DQ-56`, `tests/bench_o3.rs`) 실측 결과, 워밍업 `Vocab` 기준 20토큰 문서 10,000건 배치 생성이 **초당 421만 토큰(`4.21M tokens/sec`, 문서당 평균 `4.752 us`)**, 10,000토큰 단일 문서 워밍업 생성이 **초당 1,932만 토큰(`0.518 ms`)** 을 달성하여 기준치(`1.00M tokens/sec`)를 크게 상회했습니다. 이에 따라 `core-2`에서는 외부 아레나 할당기를 도입하지 않고, 향후 파서 상태 전이 단계의 병목 검증을 대비해 `"살아 있음"` 상태를 유지합니다. |
| `O-4` | `srsly` `msgpack_numpy` 바이너리 확장 타입 지원 | 살아 있음 | 후속 ML·텐서 아크에서 텐서 데이터 구조와 단어 벡터·모델 가중치의 MessagePack 적재를 구현할 때 재개합니다. 현재 `Vectors`, `Doc`/`Token`/`Span` 벡터 연산, 및 비어 있지 않은 `tensor` 페이로드는 모두 `SpacyError::Unimplemented { deferred_id: "O-4" }` 경계를 유지합니다. |

### 차기 아크 진입 경계

- **차기 4계층 파이프라인 아크 (`Tokenizer`, `pipe_analysis`, `Language`, `Pipe`, `spacy::blank`)**: `spacy-core` 1~3계층의 `Vocab`·`Doc`·`Token`·`Span`과 `spacy-infra`의 `RegistryHub`·`Config`를 소비하여 규칙 기반 `Tokenizer`, 컴포넌트 분석기(`pipe_analysis`), `Pipe` 트레이트, `Language` 오케스트레이터, 그리고 상위 로더(`spacy::blank`, `load_model`)를 구축합니다.
- **후속 `rules` 아크**: 5계층 패턴 매처(`Matcher`, `PhraseMatcher`, `DependencyMatcher`), `EntityRuler`, `KnowledgeBase`, 및 개별 언어 규칙 데이터팩을 독립 모듈 또는 크레이트로 분리해 확장합니다.
- **후속 `ml` 아크**: `blis`·`thinc` 대체 텐서 연산, 실제 `Vectors` 행렬 및 `Doc`/`Token`/`Span` 유사도 연산, 그리고 `O-4`(`msgpack_numpy`) 바이너리 확장을 구현합니다.
