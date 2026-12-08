# spaCy Rust 포팅 아키텍처 (`docs/architecture.md`)

이 문서는 Rust 기반 spaCy 포팅 프로젝트의 워크스페이스 구조, 계층 경계, 모듈별 공개 계약, 전역 설계 불변식, 그리고 후속 `core` 아크로 이어지는 진입 경계를 기술한다. 모든 설계 근거는 `docs/decisions/` 아래 결정 원장의 확정 항목과 일치한다.

---

## 1. 워크스페이스 및 계층 구조 (`DQ-1`, `DQ-4`)

프로젝트는 멀티 크레이트 Cargo Workspace 구조를 채택하며(`DQ-1`), 리포지토리 루트의 `Cargo.toml`이 최상위 파사드 크레이트 `spacy`(`src/lib.rs`)와 워크스페이스 루트를 겸한다(`DQ-4`). `infra` 아크에서 구축한 기반 프리미티브 전량은 단일 내부 크레이트 `crates/spacy-infra` 안에 모듈 단위로 통합되어 있으며, 저장소 검증과 통합 품질 게이트는 순수 Rust 크레이트 `crates/xtask`가 전담한다(`DQ-6`).

### 단방향 계층 의존성 다이어그램

```mermaid
flowchart TD
    spacy["spacy (최상위 파사드 크레이트 · src/lib.rs)"]
    core["spacy-core (후속 core 아크 · Vocab/Doc/Token/Span)"]
    ml["ML · 텐서 계층 (후속 아크 · blis/thinc 대체)"]
    infra["crates/spacy-infra (infra 아크 완료 · 6개 기반 모듈)"]
    xtask["crates/xtask (원장 검증 및 통합 CI 실행기)"]

    spacy --> core
    spacy --> ml
    spacy --> infra
    core --> infra
    ml --> infra
    xtask -. "저장소 메타 검증 (독립 도구)" .-> infra
```

### 계층 경계 규칙

1. **단방향 의존성 유지**: 상위 계층(`spacy-core`, ML·텐서 계층, 최상위 파사드 `spacy`)은 하위 기반 계층인 `spacy-infra`에 의존할 수 있으나, `spacy-infra`는 어떠한 자연어 처리 도메인 타입이나 상위 크레이트에도 의존하지 않는다.
2. **최상위 파사드 단일 진입점**: 외부 소비자는 루트 `spacy` 크레이트 하나만 의존하면 내부 계층의 공개 API를 일관된 경로로 사용할 수 있다. 현재 `src/lib.rs`는 `error`, `hash`, `map`, `serde`, `registry`, `config` 모듈과 함께 핵심 타입(`Result`, `SpacyError`, `Registry`, `RegistryHub`, `FactoryFn`, `FactoryOutput`, `Config`, `ConfigSection`, `ConfigValue`, `ResolvedConfig`, `ResolvedNode`, `ResolvedSection`)을 재노출한다.
3. **도구 크레이트 분리**: `crates/xtask`는 라이브러리 배포 표면에 포함되지 않는 워크스페이스 전용 개발 도구로서, `cargo xtask check-ledger`와 `cargo xtask ci`를 외부 스크립트 런타임 없이 실행한다.

---

## 2. Explosion 원본 생태계와 Rust 대체 매핑

`infra` 아크의 판별선은 자연어 처리 도메인 개념을 알지 못하는 최하위 기반 프리미티브와 원본 Explosion 생태계의 6개 기반 유틸리티를 Rust로 대체하는 데 있다. 아래 표는 `infra` 아크에서 완료한 6종 매핑, 의도적으로 기각한 항목 3종, 그리고 후속 아크로 배정한 대상을 정리한다.

| 원본 생태계 대상 | 분류 | Rust 대체 거처 및 전략 | 관련 원장 항목 |
|---|---|---|---|
| `cymem` | `infra` 완료 | 별도 메모리 풀 래퍼를 두지 않고 `Vec`, `Box`, `Arc` 기반의 Rust 표준 소유권 모델을 사용한다. | `DQ-9`, `O-3` |
| `murmurhash` | `infra` 완료 | `spacy_infra::hash`에 MurmurHash2 64A, MurmurHash3 32/128비트, `SPACY_STRING_HASH_SEED`를 순수 안전 Rust로 구현한다. | `DQ-10`, `DQ-11` |
| `preshed` | `infra` 완료 | `spacy_infra::map`에 `PreshMap<V>`, `PreshCounter`, `BloomFilter`를 순수 안전 Rust로 구현한다. | `DQ-12`, `DQ-13`, `DQ-14`, `DQ-19` |
| `srsly` | `infra` 완료 | `spacy_infra::serde`에 JSON, 스트리밍 JSONL, MessagePack, YAML 직렬화와 `.gz` 투명 압축·해제를 구현한다. | `DQ-15`, `DQ-16`, `DQ-17`, `O-4` |
| `catalogue` | `infra` 완료 | `spacy_infra::registry`에 강타입 `Registry<T>`와 동적 팩토리 허브 `RegistryHub`를 표준 `BTreeMap` 기반으로 구현한다. | `DQ-21`, `DQ-22`, `DQ-23` |
| `confection` | `infra` 완료 | `spacy_infra::config`에 순수 Rust `.cfg` 파서·직렬화기, 중립 데이터 모델, 변수 보간, 재귀 병합, 오버라이드, 상향식 `@` 블록 해석을 구현한다. | `DQ-24`, `DQ-25`, `DQ-26` |
| Python `pickle` | 기각 | 임의 바이트코드 실행에 따른 보안 위험과 Rust 런타임 부적합성 때문에 지원을 기각한다. | `rej:pickle-serialization` |
| `catalogue` `entry_points` | 기각 | 외부 패키지 런타임 자동 스캔은 정적 링크 중심의 Rust 크레이트 구조와 맞지 않으므로 기각한다. | `rej:catalogue-entry-points` |
| 리플렉션 기반 `fill_config` | 기각 | Rust는 런타임 함수 시그니처 리플렉션을 지원하지 않으므로 `Default + Serialize` 구조체와 `Config::merge` 조합으로 대체한다. | `rej:reflection-fill-config` |
| `StringStore`, `Vocab`, `Lexeme`, `Doc`, `Token`, `Span` | 후속 `core` 아크 | 도메인 어휘 및 문서 데이터 구조 계층에서 `spacy_infra`의 해시·사전 해시 맵·에러·설정을 소비해 구축한다. | `F-1`, `O-1`, `O-2`, `O-3` |
| `blis`, `thinc` | 후속 ML·텐서 아크 | 행렬 연산, 텐서 표현, 신경망 레이어 및 `msgpack_numpy` 확장 타입을 별도 ML 계층에서 구축한다. | `O-4` |

---

## 3. `spacy-infra` 6개 모듈 경계와 공개 계약

`crates/spacy-infra`는 `#![deny(unsafe_code)]` 아래 다음 6개 공개 모듈로 구성되며, 외부 크레이트 타입과 에러를 공개 시그니처 밖으로 노출하지 않는다(`DQ-3`, `DQ-7`).

### 3-1. `spacy_infra::error` (`DQ-7`, `DQ-8`, `DQ-20`)

- **책임**: 워크스페이스 전역에서 공유하는 통합 에러 열거형 `SpacyError`와 결과 별칭 `pub type Result<T> = std::result::Result<T, SpacyError>`를 제공한다.
- **공개 계약**: `#[non_exhaustive]` 열거형으로서 `Io(std::io::Error)`, `Serialization { format, message }`, `InvalidInput(String)`, `UnknownVocabulary { vocabulary, value }`, `Unimplemented { deferred_id }`, `Internal(String)`, `Registry(String)`, `Config(String)`의 8개 변형을 정의한다.
- **격리 및 출력 규약**: 표준 라이브러리의 `std::io::Error`를 제외한 모든 외부 크레이트 에러는 내부에서 문자열 메시지로 변환해 격리하며, `Display` 출력에는 내부 원장 표지(`DD:`)를 포함하지 않는다.

### 3-2. `spacy_infra::hash` (`DQ-10`, `DQ-11`)

- **책임**: 외부 C++ 빌드나 `unsafe` 코드 없이 리틀 엔디언 바이트 디코딩으로 `hash32`, `hash64`, `hash128`, `hash_string`, `SPACY_STRING_HASH_SEED`를 제공한다.
- **호환성 기준**: Explosion 원본 `murmurhash` 구현 및 `spacy/strings.pyx`의 시드(`1`)와 대조한 골든 테스트 벡터로 비트 단위 완전 일치를 검증한다.

### 3-3. `spacy_infra::map` (`DQ-12`, `DQ-13`, `DQ-14`, `DQ-19`)

- **책임**: 사전 해싱된 `u64` 키를 재해싱 없이 결정론적으로 조회하는 `PreshMap<V>`(자체 `IdentityHasher` 및 `BuildIdentityHasher` 결합), 빈도 누적용 `PreshCounter`, 그리고 근사 집합 검사용 `BloomFilter`를 제공한다.
- **설계 세칙**: 세 구조체 모두 내부 락 없이 `&mut self` 외부 가변성과 자동 `Send + Sync` 경계를 유지한다(`DQ-14`). `BloomFilter`는 원본 `preshed`의 워드당 하위 8비트 제한 및 고정 시드 특이점을 답습하지 않고 `Vec<u64>` 전체 64비트와 생성 시드 기반의 Kirsch-Mitzenmacher 이중 해싱을 사용한다(`DQ-19`).

### 3-4. `spacy_infra::serde` (`DQ-15`, `DQ-16`, `DQ-17`)

- **책임**: JSON, JSONL, MessagePack, YAML의 메모리 직렬화·역직렬화(`*_dumps`, `*_loads`)와 파일 입출력(`read_*`, `write_*`)을 제공한다.
- **스트리밍 및 압축 계약**: `read_jsonl`은 `BufReader` 기반의 지연 스트리밍 `Iterator<Item = Result<T>>`를 반환하여 대용량 코퍼스 처리 시 메모리 급증을 방지한다. JSON, JSONL, MessagePack 파일 입출력은 경로 확장자가 `.gz`일 때 `flate2`로 압축과 해제를 투명하게 수행한다.
- **백엔드 격리**: `serde_json`, `rmp-serde`, `serde-saphyr`, `flate2`의 에러와 내부 타입은 모두 `SpacyError::Serialization`과 `SpacyError::Io` 뒤로 격리한다.

### 3-5. `spacy_infra::registry` (`DQ-21`, `DQ-22`, `DQ-23`, `rej:catalogue-entry-points`)

- **책임**: 링커 섹션 크레이트나 `unsafe` 코드 없이 표준 `BTreeMap` 기반의 명시적 레지스트리 이중 층위를 제공한다.
- **공개 계약**:
  - `Registry<T>`: 계층적 네임스페이스(`Vec<String>`) 아래 단일 타입 항목을 결정론적 오름차순으로 관리한다. 빈 네임스페이스·공백 세그먼트·빈 이름을 거부하고, 기본 `register`는 중복 등록 시 기존 항목을 보존한 채 `SpacyError::Registry`를 반환하며 의도적 교체는 `register_or_replace`로 구분한다.
  - `RegistryHub`: 설정 파일의 `@` 블록을 인스턴스화하는 동적 팩토리 허브로서 `FactoryOutput = Box<dyn Any + Send + Sync>`와 `FactoryFn = Box<dyn Fn(ResolvedSection) -> Result<FactoryOutput> + Send + Sync>`를 관리한다. `resolve`와 타입 안전 다운캐스트 `resolve_as<T>`를 제공하며, 다운캐스트 실패 시 기대 타입명·네임스페이스·팩토리 이름을 포함한 `SpacyError::Registry`를 반환한다.

### 3-6. `spacy_infra::config` (`DQ-24`, `DQ-25`, `DQ-26`, `rej:reflection-fill-config`)

- **책임**: 새로운 외부 설정 크레이트를 추가하지 않고 spaCy v3 `.cfg` 파일과 호환되는 파서, 직렬화기, 중립 설정 모델, 변수 보간, 병합, 오버라이드, 및 상향식 `@` 블록 해석을 제공한다.
- **중립 모델 및 스키마 검증**: `serde_json::Value`를 공개 시그니처에서 완전히 격리하고 `Config`, `ConfigSection`, `ConfigValue`(`Null`, `Bool`, `Int`, `Float`, `String`, `Array`, `Section`)를 제공한다. `ConfigSection::from_serializable<T: Serialize>`와 `ConfigSection::deserialize_as<T: DeserializeOwned>`를 통해 `Default + Serialize` 구조체 기반의 정적 스키마 검증 경로를 제공한다.
- **`.cfg` 파싱 및 직렬화 계약**: 점 표기 중첩 섹션(`[a.b.c]`), `#` 및 `;` 주석, 들여쓰기 다중 줄 연속 값, `@` 레지스트리 키, `*` 위치 인자 섹션(`[section.*.item]`), JSON 리터럴과 대문자 Python 리터럴(`True`, `False`, `None`), 그리고 따옴표 없는 일반 베어 문자열과 `${...}` 변수 참조를 파싱한다. `"`, `[`, `{`로 시작하는 손상된 JSON 리터럴 후보, 부모 섹션이 누락된 중첩 헤더(`*` 세그먼트 예외), 그리고 부모 섹션 키와 하위 섹션 이름의 충돌은 줄 번호를 포함한 `SpacyError::Config`로 거부한다. `to_str()`는 `BTreeMap` 결정론적 순서로 `.cfg`를 출력하며 리터럴 `$`를 `$$`로 역이스케이프해 왕복 정합성을 유지한다.
- **보간, 병합, 오버라이드, 및 해석 계약**:
  - `Config::interpolate`: `${section.key}`, `${section:key}`, 동일 섹션 축약 `${key}`, 최상위 섹션 `${section}`, 연쇄 참조, 그리고 `$$` 리터럴 이스케이프를 지원한다. 단일 참조는 `Null`과 `Section`을 포함한 원래 타입을 보존하고, 문자열 템플릿 내부 복합 보간에서는 스칼라(`String`, `Int`, `Float`, `Bool`)만 허용하며 `Null`·`Array`·`Section` 삽입, 순환 참조, 미정의 경로, 단독 `$`, 미닫힘 `${`는 즉시 `SpacyError::Config`를 반환한다.
  - `Config::merge(&self, updates: &Config) -> Result<Config>`: 원본 `confection`의 우선순위 규약에 따라 `self`를 기본값으로 두고 `updates`를 우선 적용하여 재귀 병합한다. `updates` 측 섹션에 `@` 키가 있고 `self` 측과 등록 함수명이 다르거나 `self` 측에 `@` 키가 없으면 기존 키를 섞지 않고 `updates` 블록으로 교체한다.
  - `Config::apply_overrides`: 점 표기 경로로 기존 섹션의 값을 원자적으로 덮어쓰며, 섹션이 존재하지 않거나 비섹션 값과 충돌하면 중간 섹션을 자동 생성하지 않고 `SpacyError::Config`를 반환한다.
  - `Config::resolve(&self, hub: &RegistryHub) -> Result<ResolvedConfig>`: 변수 보간 이후 중첩 섹션과 인라인 JSON 객체 내부의 `@` 참조를 모두 말단부터 상향식으로 해석해 `ResolvedNode`·`ResolvedSection`·`ResolvedConfig` 트리를 구성한다.

---

## 4. 전역 아키텍처 불변식 및 설계 원칙

1. **Python spaCy 동등 경험 (`F-1`)**: 공개 타입명, 메서드 관례, 해시 비트 결과, 직렬화 포맷, 그리고 `.cfg` 설정 문법에서 Python spaCy 사용자가 최소한의 학습 비용으로 동일한 결과를 얻도록 설계한다.
2. **시점 중립성 및 외부 의존성 통제 (`F-2`, `DQ-3`)**: 워크스페이스 전역에서 `edition = "2024"`와 안정 도구 체인을 유지하며, nightly 기능과 실험적 피처를 금지한다. 모든 외부 의존성은 루트 `[workspace.dependencies]` 한 곳에서만 선언하고, 외부 크레이트의 타입과 에러는 내부 래퍼와 `SpacyError` 뒤로 격리한다.
3. **표준 소유권과 안전성 규율 (`DQ-9`)**: 모든 크레이트 루트에 `#![deny(unsafe_code)]`를 선언하며, 별도의 메모리 풀 대신 Rust 표준 소유권과 대여 규칙을 사용한다. 프로덕션 코드에서는 `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, `unimplemented!()`, 에러를 삼키는 `let _ = ...`, 미지 값을 기본값으로 덮는 `.unwrap_or_default()`를 금지하고 모든 실패를 `Result<T, SpacyError>`로 전파한다.
4. **외부 가변성, 동시성 경계, 및 결정론 (`DQ-14`, `DQ-23`)**: `infra` 계층의 자료구조와 레지스트리는 내부 락을 강제하지 않고 `&mut self` 외부 가변성과 `Send + Sync` 경계를 유지한다. 비결정적 `RandomState` 순회에 의존하지 않고 `BTreeMap` 및 고정 시드 패스스루 해셔를 사용해 동일 입력에 대해 항상 동일한 출력을 보장한다.
5. **공개 리포지토리 추적 경계 및 검증 자동화 (`DQ-5`, `DQ-6`, `DQ-18`)**: `docs/decisions/`와 `docs/architecture.md`는 Git 추적 대상에 포함해 누구나 `cargo xtask ci` 5단계(`fmt`, `clippy`, `test`, `doc`, `check-ledger`)를 동일하게 재현할 수 있도록 보장한다. 반면 개인 에이전트 설정과 비추적 작업 산출물(`/.agents`, `GEMINI.md`, `docs/build_reports/`, `ENTRY_CARD_*.json`, `IMPLEMENTATION_PLAN_*.md`, `target/`, `.env`)은 `.gitignore`로 분리한다.

---

## 5. 후속 `core` 아크 진입 경계 및 이연 현황

`infra` 아크가 구축한 6개 기반 모듈은 후속 `core` 아크의 직접적인 토대가 된다.

### `core` 아크의 출발점

- **`StringStore` 및 `Vocab`**: `spacy_infra::hash::hash_string`과 `spacy_infra::map::PreshMap`을 조합하여 문자열과 64비트 해시 ID 간의 양방향 매핑을 구축하고, `spacy_infra::serde`로 어휘 사전을 직렬화한다.
- **`Lexeme`, `Doc`, `Token`, `Span` 경량 View 패턴**: 순환 참조를 피하기 위해 `Doc`이 토큰 저장소와 `Arc<Vocab>`을 소유하고, `Token<'a>` 및 `Span<'a>`은 참조와 인덱스만 보관하는 Rust 관용 소유권 구조를 채택한다.
- **공유 자원의 동시성 전략**: `infra` 계층이 외부 가변성(`&mut self`)과 `Send + Sync` 경계만 제공하므로, 병렬 파이프라인 실행 시 공유 `StringStore`나 `Vocab`에 필요한 내부 가변성(`RwLock` 등)과 읽기·쓰기 경합 제어는 `core` 아크의 소비 계층에서 명시적으로 설계한다.
- **파이프라인 및 컴포넌트 조립**: `core` 아크의 컴포넌트 팩토리와 파이프라인 설정은 `spacy_infra::registry::RegistryHub` 및 `spacy_infra::config::Config`를 통해 선언적으로 조립한다.

### 현재 살아 있는 이연 항목 (`docs/decisions/deferred.json`)

| ID | 제목 | 현재 상태 | 재개 조건 (`reopen_trigger`) |
|---|---|---|---|
| `O-1` | Python spaCy 에러 코드 체계 매핑 도입 | 살아 있음 | `core` 아크에서 `Vocab`, `Doc`, `Tokenizer` 등 도메인 에러가 처음 정의되어 spaCy 에러 코드(`E001` 등) 대조가 필요해질 때 재개한다. |
| `O-2` | `tracing` 기반 구조화 로깅 도입 | 살아 있음 | `infra-2`의 설정·레지스트리 계층이나 `core` 아크의 파이프라인 실행 경로에서 구조화 진단 이벤트 발행이 필요해질 때 재개한다. |
| `O-3` | 외부 아레나 할당기(`bumpalo` 등) 도입 여부 재검토 | 살아 있음 | `core` 아크 또는 파서 구현 단계에서 `Doc` 생성이나 상태 전이 처리의 힙 할당 병목이 벤치마크로 실측될 때 재개한다. |
| `O-4` | `srsly` `msgpack_numpy` 바이너리 확장 타입 지원 | 살아 있음 | 후속 ML·텐서 아크에서 텐서 데이터 구조가 확정되고 기존 spaCy 모델 가중치나 단어 벡터의 MessagePack 적재를 구현할 때 재개한다. |
