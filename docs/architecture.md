# spaCy Rust 포팅 아키텍처 (`docs/architecture.md`)

이 문서는 Rust 기반 spaCy 포팅 프로젝트의 워크스페이스 구조, 7개 라이브러리 크레이트와 1개 검증 도구 크레이트의 단방향 계층 경계, `spacy-infra` 기반 계층, `spacy-tensor` 텐서·직렬화·연산·선택적 하드웨어 가속 백엔드 계층, `spacy-core` 1~3계층, `spacy-language` 4계층, `spacy-rules` 5~6계층, 그리고 `spacy-ml` 경량 `thinc` 코어·신경망 아키텍처·상태 전이 엔진·21종 내장 파이프라인·`spacy::load`의 공개 계약을 기술합니다. 아울러 전역 설계 불변식, 이연 항목 4종 전량 종결 현황, 커뮤니티 실기 가속 검증 절차, 그리고 후속 `training`·`spacy-transformers` 아크로 이어지는 진입 경계를 함께 정리합니다. 본 문서의 모든 설계 근거는 `docs/decisions/` 아래 결정 원장의 확정 항목(`DQ-1`~`DQ-173`, `F-1`~`F-2`, `O-1`~`O-4`, 기각 3종)과 일치합니다.

---

## 1. 워크스페이스 및 7개 크레이트 단방향 계층 구조 (`DQ-1`, `DQ-4`, `DQ-28`, `DQ-58`, `DQ-85`, `DQ-112`, `DQ-125`, `DQ-160`)

프로젝트는 멀티 크레이트 Cargo Workspace 구조를 채택하며(`DQ-1`), 루트 `Cargo.toml`의 `members = [".", "crates/spacy-infra", "crates/spacy-tensor", "crates/spacy-core", "crates/spacy-language", "crates/spacy-rules", "crates/spacy-ml", "crates/xtask"]`로 총 8개 크레이트(라이브러리 7개, 개발·검증 도구 1개)를 관리합니다. 리포지토리 루트 패키지는 워크스페이스 루트이자 최상위 파사드 크레이트 `spacy`(`src/lib.rs`)를 겸합니다(`DQ-4`).

- `crates/spacy-infra`: 에러, MurmurHash, `PreshMap`/`BloomFilter`, 직렬화, 레지스트리, `.cfg` 설정 해석기 (`infra` 아크)
- `crates/spacy-tensor`: 고정 랭크 텐서·`NdArray`·`Ragged`·`Padded`, `msgpack_numpy` 및 순수 Rust `.npy` 코덱, `Ops: Send + Sync`, `faer` 내부 격리 `CpuOps`, 수치 패리티 하네스, 및 선택적 CUDA·Apple Accelerate 가속 백엔드 (`ml-1`~`ml-4`)
- `crates/spacy-core`: 1~3계층 도메인 상수, `StringStore`, `Lexeme`, `Morphology`, `Lookups`, `Vectors` 실구현, `Vocab`, `Doc`·`Token`·`Span`·`Retokenizer`·`Underscore`·`DocBin` (`core` 아크 + `ml-1` 벡터·텐서 실구현)
- `crates/spacy-language`: 4계층 진단 파사드, 언어 기본값, `Tokenizer`, `pipe_analysis`, `Pipe`/`FactoryRegistry`, `Language` 오케스트레이터, `[nlp.vectors]` 조립, `from_config`·`exclude` 직렬화 (`language` 아크 + `ml-1`·`ml-2` 확장)
- `crates/spacy-rules`: 5계층 규칙 매처·`InMemoryLookupKB`(엔티티 벡터 실구현), 6계층 비신경망 규칙 파이프 7종, 외부 `lookups` 적재, `LANG_ALIASES` 및 영어 언어 모듈 `en` (`rules` 아크 + `ml-1` KB 벡터 실구현)
- `crates/spacy-ml`: 자체 경량 `thinc` 코어, `spacy.ml` 아키텍처, `parser_internals` 상태 전이 엔진, `TrainablePipe`·`Tok2Vec`+`Listener`·신경망 파이프 10종(총 21종 내장 팩토리), `set_pipeline_ops`, 및 최상위 `spacy::load` (`ml-2`~`ml-4`)
- `crates/xtask`: 저장소 결정 원장(`docs/decisions/`)·`DD:` 표지 검증과 통합 5단계 품질 게이트(`cargo xtask ci`) 전담 순수 Rust 도구 (`DQ-6`)

### 단방향 계층 의존성 다이어그램

```mermaid
flowchart TD
    spacy["spacy (최상위 파사드 크레이트 · src/lib.rs)"]
    ml["crates/spacy-ml (thinc 코어 · 신경망 모델 · 상태 전이 · 21종 팩토리 · spacy::load)"]
    rules["crates/spacy-rules (5계층 매처·KB 및 6계층 비신경망 규칙 파이프 · en)"]
    language["crates/spacy-language (4계층 언어 기본값 · Tokenizer · Language 오케스트레이터)"]
    core["crates/spacy-core (1~3계층 도메인 · Vocab · Vectors · Doc · DocBin)"]
    tensor["crates/spacy-tensor (텐서 · O-4 msgpack_numpy/.npy · Ops/CpuOps · 선택적 CUDA/Apple)"]
    infra["crates/spacy-infra (기반 6개 모듈: error · hash · map · serde · registry · config)"]
    training["7계층 학습 · 평가 · 시각화 · CLI (후속 training 아크)"]
    trf["위성 spacy-transformers · en_core_web_trf (후속 위성 아크)"]
    xtask["crates/xtask (원장 검증 및 통합 CI 실행기)"]

    spacy --> ml
    spacy --> rules
    spacy --> language
    spacy --> core
    spacy --> tensor
    spacy --> infra
    ml --> rules
    ml --> language
    ml --> core
    ml --> tensor
    ml --> infra
    rules --> language
    rules --> core
    rules --> tensor
    rules --> infra
    language --> core
    language --> tensor
    language --> infra
    core --> tensor
    core --> infra
    tensor --> infra
    training -. "후속 단방향 소비" .-> ml
    trf -. "후속 단방향 소비" .-> ml
    xtask -. "저장소 메타 · 원장 · DD: 표지 검증" .-> spacy
```

### 계층 경계, 안전성 규율, 및 승인 외부 의존성 통제 (`DQ-3`, `DQ-58`, `DQ-112`, `DQ-160`, `DQ-161`, `DQ-163`)

1. **단방향 의존성 유지**: 7개 라이브러리 크레이트는 `spacy -> spacy-ml -> spacy-rules -> spacy-language -> spacy-core -> spacy-tensor -> spacy-infra` 순서의 엄격한 단방향 의존성만 허용합니다. 하위 크레이트는 어떠한 상위 크레이트에도 의존하지 않으며, 선택적 가속 피처(`cuda`, `apple-accelerate`) 역시 `spacy -> spacy-ml -> spacy-tensor` 방향으로만 단방향 전달됩니다(`DQ-160`).
2. **안전성 및 국소 FFI 격리 경계 (`DQ-161`)**: 워크스페이스 모든 라이브러리 크레이트 루트(`src/lib.rs`)는 `#![deny(unsafe_code)]`를 유지합니다. 기본 빌드(`default = []`)는 전 크레이트에서 `unsafe` 코드 0건의 순수 안전 Rust로 컴파일·실행됩니다. 선택적 하드웨어 가속 피처(`cuda` 또는 `apple-accelerate`)를 명시적으로 활성화한 경우에만 `crates/spacy-tensor/src/cuda.rs`와 `crates/spacy-tensor/src/apple.rs` 내부의 최소 FFI 호출 함수에 한해 국소 `#[allow(unsafe_code)]`와 사전 안전 가드 및 `// SAFETY:` 주석을 허용합니다.
3. **승인 외부 의존성 통제 및 백엔드 격리 (`DQ-3`, `DQ-117`, `DQ-163`)**: 모든 외부 크레이트는 워크스페이스 루트 `[workspace.dependencies]` 한 곳에서만 선언하며, 외부 크레이트의 타입과 에러는 공개 API 시그니처 밖으로 노출하지 않고 내부 래퍼와 `SpacyError` 뒤로 완전히 격리합니다. `ml-2`와 `ml-3`에서는 신규 외부 크레이트를 0건으로 유지했고, `ml-1`의 `faer` 0.24와 `ml-4`의 선택적 `cudarc` 0.19(`default = []` 비포함)만 추가 승인하여 기본 빌드 9종, `cuda` 피처 활성 시 10종으로 통제합니다.

| 외부 크레이트 | 사용 크레이트 및 활성화 조건 | 용도 및 격리 경계 | 관련 원장 항목 |
|---|---|---|---|
| `thiserror` | `spacy-infra` (상시) | `SpacyError` 통합 에러 열거형의 `Display` 및 `Error` 구현 | `DQ-7`, `DQ-8` |
| `serde` | `spacy-infra`, `spacy-tensor`, `spacy-core`, `spacy-language`, `spacy-rules`, `spacy-ml` (상시) | 워크스페이스 전역 직렬화 트레이트(`Serialize`, `Deserialize`) | `DQ-15`, `DQ-25`, `DQ-85`, `DQ-112` |
| `serde_json` | `spacy-infra` (상시) | JSON·JSONL 직렬화 및 `.cfg` 리터럴 파싱(`SpacyError::Serialization`/`Config` 뒤로 격리) | `DQ-15`, `DQ-16`, `DQ-24` |
| `rmp-serde` | `spacy-infra`, `spacy-tensor` (상시) | MessagePack 직렬화 및 `msgpack_numpy` 바이너리 코덱(`SpacyError::Serialization` 뒤로 격리) | `DQ-15`, `DQ-16`, `DQ-115` |
| `serde-saphyr` | `spacy-infra` (상시) | YAML 직렬화(`SpacyError::Serialization` 뒤로 격리) | `DQ-15`, `DQ-16` |
| `flate2` | `spacy-infra` (상시) | `.gz` 투명 압축·해제 및 `DocBin`용 `zlib_compress`/`zlib_decompress`(`spacy-infra::serde` 내부 완전 격리) | `DQ-17`, `DQ-55` |
| `tracing` | `spacy-core`, `spacy-language`, `spacy-rules`, `spacy-ml` (상시) | 내부 구조화 진단 이벤트(`[W###]` 경고, debug/trace) 파사드 전용(구독자 크레이트 미포함, 공개 시그니처 노출 0건) | `DQ-59`, `DQ-85`, `DQ-121`, `O-2` |
| `fancy-regex` | `spacy-language`, `spacy-rules` (상시) | lookbehind 및 `\UXXXXXXXX` 이스케이프 호환 토크나이저·매처 정규식 엔진(불투명 래퍼 뒤로 격리) | `DQ-63`, `DQ-70`, `DQ-85`, `DQ-87` |
| `faer` | `spacy-tensor` (상시, 최소 피처 `default-features = false, features = ["std"]`) | 순수 Rust SIMD 고속 CPU `gemm` 엔진(`CpuOps` 내부 완전 격리, 공개 시그니처 노출 0건) | `DQ-117`, `DQ-118` |
| `cudarc` | `spacy-tensor` (**선택적 `cuda` 피처 전용**, `default-features = false`, `dynamic-loading` + `fallback-latest`) | NVIDIA CUDA Driver 및 cuBLAS 동적 로딩 가속(`crates/spacy-tensor/src/cuda.rs` 내부 완전 격리, `nvcc` 미설치 환경 컴파일 지원) | `DQ-160`, `DQ-163`, `DQ-164` |

4. **최상위 파사드 단일 진입점 (`DQ-4`, `DQ-124`, `DQ-140`, `DQ-157`, `DQ-172`)**: 외부 소비자는 루트 `spacy` 크레이트 하나만 의존하면 별도의 `prelude` 모듈 없이 전 계층 공개 API를 일관된 경로로 사용할 수 있습니다. `src/lib.rs`는 `spacy_infra`(6개 모듈), `spacy_tensor`(`spacy::tensor` 모듈 및 핵심 텐서·백엔드 타입), `spacy_core`(1~3계층 모듈), `spacy_language`(4계층 모듈), `spacy_rules`(`kb`, `lang`, `lookups`, `matcher`), 그리고 `spacy_ml`로 출처를 일원화한 `thinc`, `ml`, `pipeline`, `util` 모듈과 최상위 진입점(`blank`, `from_config`, `load_from_disk`, `load`, `load_with_options`, `LoadOptions`, `prefer_gpu`, `require_gpu`, `require_cpu`, `is_gpu_available`, `set_pipeline_ops`)을 재노출합니다.

---

## 2. Explosion 원본 생태계와 Rust 대체 매핑

아래 표는 `infra`, `core`, `language`, `rules`, `ml` 다섯 아크에서 구현을 완료한 Rust 대체 매핑, 의도적으로 기각한 항목 3종, 그리고 후속 `training`·`spacy-transformers` 아크로 분리한 영역을 정리합니다.

| 원본 생태계 대상 | 분류 | Rust 대체 거처 및 전략 | 관련 원장 항목 |
|---|---|---|---|
| `cymem` | `infra` 완료 (`O-3` 닫힘) | 별도 메모리 풀이나 외부 아레나 할당기를 두지 않고 `Vec`, `Box`, `Arc` 기반의 Rust 표준 소유권 모델을 사용합니다. `core-2` 및 `ml-3` 릴리스 벤치마크 실측으로 `O-3`을 공식 종결했습니다. | `DQ-9`, `DQ-56`, `DQ-145`, `O-3` |
| `murmurhash` | `infra` 완료 | `spacy_infra::hash`에 MurmurHash2 64A, MurmurHash3 32/128비트, `SPACY_STRING_HASH_SEED`를 순수 안전 Rust로 구현합니다. | `DQ-10`, `DQ-11` |
| `preshed` | `infra` 완료 | `spacy_infra::map`에 `PreshMap<V>`, `PreshCounter`, `BloomFilter`를 순수 안전 Rust로 구현합니다. | `DQ-12`, `DQ-13`, `DQ-14`, `DQ-19` |
| `srsly` + `msgpack_numpy` + `.npy` | `infra` · `core` · `ml-1` 완료 (`O-4` 닫힘) | `spacy_infra::serde`의 JSON·JSONL·MessagePack·YAML·`.gz`·`zlib`에 더해, `spacy_tensor::msgpack_numpy`와 순수 Rust `spacy_tensor::npy`로 `O-4`를 소비 종결했습니다. | `DQ-15`~`DQ-17`, `DQ-55`, `DQ-115`, `DQ-116`, `O-4` |
| `catalogue` | `infra` 완료 | `spacy_infra::registry`에 강타입 `Registry<T>`와 동적 팩토리 허브 `RegistryHub`를 표준 `BTreeMap` 기반으로 구현합니다. | `DQ-21`~`DQ-23` |
| `confection` | `infra` 완료 | `spacy_infra::config`에 순수 Rust `.cfg` 파서·직렬화기, 변수 보간, 재귀 병합, 오버라이드, 상향식 `@` 블록 해석을 구현합니다. | `DQ-24`~`DQ-27` |
| `blis` · `cupy` · `thinc-apple-ops` | `ml-1` · `ml-4` 완료 | `crates/spacy-tensor`의 객체 안전 `Ops: Send + Sync` 뒤로 순수 Rust `faer` 기반 `CpuOps`, 선택적 `cudarc`/cuBLAS 기반 `CudaOps`, 및 macOS `Accelerate.framework` 직접 CBLAS 링크 기반 `AppleOps`를 격리합니다. | `DQ-117`, `DQ-118`, `DQ-160`~`DQ-170` |
| `thinc` 코어 및 레이어·조합기 | `ml-2` · `ml-3` 완료 | `crates/spacy-ml/src/thinc/`에 `ThincValue`, `Model`, `LayerOp`, `Backprop`, 결정론적 `Rng`, 원본 4키 BFS MessagePack 직렬화, 중심 유한 차분 `gradcheck`, 핵심 레이어(`PrecomputableAffine` 포함), 및 조합기(`tuplify` 포함)를 순수 안전 Rust로 구현합니다. | `DQ-127`~`DQ-131`, `DQ-147` |
| `spacy` 1~3계층 (`Vocab`, `Vectors`, `Doc`, `DocBin`) | `core` · `ml-1` 완료 | `crates/spacy-core`에 원본 정수 ID·비트플래그 호환 도메인 타입, 락 분리 `StringStore`·`Morphology`·`Vocab`, `Vectors`(`Default`/`Floret`/`.npy`), `Doc`·`Token`·`Span` 텐서·벡터·유사도, `Retokenizer`, `Underscore`, 및 텐서 포함 `DocBin`을 구현합니다. | `DQ-28`~`DQ-56`, `DQ-120`, `DQ-121` |
| `spacy` 4계층 (`defaults`, `Tokenizer`, `pipe_analysis`, `Language`, `from_config`) | `language` · `ml-1` · `ml-2` 완료 | `crates/spacy-language`에 `tracing` 진단 파사드, `LanguageDefaults`·`xx`, `fancy-regex` 2단계 `Tokenizer`, 순수 `pipe_analysis`, `Pipe`·`FactoryRegistry`·`FactoryContext::registry_hub`, `[nlp.vectors]`, `std::thread::scope` 병렬 `Language`, 및 `exclude` 직렬화를 구현합니다. | `DQ-58`~`DQ-84`, `DQ-122`, `DQ-126`, `O-2` |
| `spacy` 5~6계층 규칙 (`Matcher`, `PhraseMatcher`, `DependencyMatcher`, `KnowledgeBase`, 규칙 파이프 7종, `en`) | `rules` · `ml-1` 완료 | `crates/spacy-rules`에 규칙 매처 3종, `Floats2d` 엔티티 벡터가 결합된 `InMemoryLookupKB`, 비신경망 규칙 파이프 7종, 외부 `lookups` 적재, `LANG_ALIASES`(73/94), 및 영어 언어 모듈 `en`을 구현합니다. | `DQ-85`~`DQ-110`, `DQ-123` |
| `spacy` 6계층 신경망(`spacy.ml`, 상태 전이 엔진, 신경망 파이프 10종, `spacy::load`, `prefer_gpu`~`set_pipeline_ops`) | `ml-2` · `ml-3` · `ml-4` 완료 | `crates/spacy-ml`에 `spacy.ml` 아키텍처, `parser_internals`(`StateClass`, `ArcEager`, `BiluoPushDown`, `BeamSearch`, `nonproj`), `TrainablePipe`·`Tok2Vec`+`Listener`, 신경망 파이프 10종(총 21종 내장 팩토리), 최상위 `spacy::load`, 및 `set_pipeline_ops`를 구현합니다. | `DQ-132`~`DQ-159`, `DQ-169`~`DQ-173` |
| Python `pickle` | 기각 | 임의 바이트코드 실행에 따른 보안 위험과 Rust 런타임 부적합성 때문에 지원을 기각합니다. | `rej:pickle-serialization` |
| `catalogue` `entry_points` | 기각 | 외부 패키지 런타임 자동 스캔은 정적 링크 중심의 Rust 크레이트 구조와 맞지 않으므로 기각합니다. | `rej:catalogue-entry-points` |
| 리플렉션 기반 `fill_config` | 기각 | Rust는 런타임 함수 시그니처 리플렉션을 지원하지 않으므로 `Default + Serialize` 구조체, `LanguageDefaults`, `FactoryMeta::default_config`, `Config::merge` 조합으로 대체합니다. | `rej:reflection-fill-config` |
| 7계층 학습·평가·시각화·CLI (`Example`, `Corpus`, `Scorer`, `displacy`, `cli`) | 후속 `training` 아크 | `Example`·`Corpus`·`Scorer`·옵티마이저·스케줄러 기반 학습·평가 루프(`initialize`, `update`, `evaluate`, `rehearse`, `resume_training`, 컴포넌트별 `score`), `displacy`, 및 `cli`를 분리 구축합니다. | `DQ-76`, `DQ-98`, `DQ-112` |
| 위성 패키지 `spacy-transformers` (`en_core_web_trf`) | 후속 위성 아크 | 트랜스포머 백본과 서브워드 정렬, `TransformerListener` 연동을 별도 위성 크레이트로 분리 구축합니다. | `DQ-112`, `DQ-135` |

---

## 3. `spacy-infra` 6개 모듈 경계와 공개 계약

`crates/spacy-infra`는 `#![deny(unsafe_code)]` 아래 다음 6개 공개 모듈로 구성되며, 외부 크레이트 타입과 에러를 공개 시그니처 밖으로 노출하지 않습니다(`DQ-3`, `DQ-7`).

### 3-1. `spacy_infra::error` (`DQ-7`, `DQ-8`, `DQ-20`, `DQ-29`, `DQ-113`, `O-1`)

- **책임**: 워크스페이스 전역에서 공유하는 통합 에러 열거형 `SpacyError`와 결과 별칭 `pub type Result<T> = std::result::Result<T, SpacyError>`를 제공합니다.
- **공개 계약**: `#[non_exhaustive]` 열거형으로서 `Io(std::io::Error)`, `Serialization { format, message }`, `InvalidInput(String)`, `UnknownVocabulary { vocabulary, value }`, `Unimplemented { deferred_id }`, `Internal(String)`, `Registry(String)`, `Config(String)`, `Domain { code: &'static str, message: String }`, 그리고 `ml-1`에서 추가한 `Tensor(String)`(`DQ-113`)의 10개 변형을 정의합니다. `SpacyError::domain(code, message)`와 `SpacyError::code(&self) -> Option<&'static str>`로 Python spaCy 도메인 에러 코드(`E001`~`E1044`)를 `[<code>] <message>` 형식으로 보고합니다(`O-1` 소비 종료).
- **격리 및 출력 규약**: 표준 라이브러리의 `std::io::Error`를 제외한 모든 외부 크레이트 에러는 내부에서 문자열 메시지로 변환해 격리하며, `Display` 출력에는 내부 원장 표지(`DD:`)를 포함하지 않습니다.

### 3-2. `spacy_infra::hash` (`DQ-10`, `DQ-11`)

- **책임**: 외부 C++ 빌드나 `unsafe` 코드 없이 리틀 엔디언 바이트 디코딩으로 `hash32`, `hash64`, `hash128`, `hash_string`, `SPACY_STRING_HASH_SEED`를 제공합니다.
- **호환성 기준**: Explosion 원본 `murmurhash` 구현 및 `spacy/strings.pyx`의 시드(`1`)와 대조한 골든 테스트 벡터로 비트 단위 완전 일치를 검증합니다.

### 3-3. `spacy_infra::map` (`DQ-12`, `DQ-13`, `DQ-14`, `DQ-19`)

- **책임**: 사전 해싱된 `u64` 키를 재해싱 없이 결정론적으로 조회하는 `PreshMap<V>`(자체 `IdentityHasher` 및 `BuildIdentityHasher` 결합), 빈도 누적용 `PreshCounter`, 그리고 근사 집합 검사용 `BloomFilter`를 제공합니다.
- **설계 세칙**: 세 구조체 모두 내부 락 없이 `&mut self` 외부 가변성과 자동 `Send + Sync` 경계를 유지합니다(`DQ-14`). `BloomFilter`는 `Vec<u64>` 전체 64비트와 생성 시드 기반의 Kirsch-Mitzenmacher 이중 해싱을 사용합니다(`DQ-19`).

### 3-4. `spacy_infra::serde` (`DQ-15`, `DQ-16`, `DQ-17`, `DQ-55`)

- **책임**: JSON, JSONL, MessagePack, YAML의 메모리 직렬화·역직렬화(`*_dumps`, `*_loads`), 파일 입출력(`read_*`, `write_*`), 그리고 원시 바이트열용 `zlib_compress`와 `zlib_decompress` 보조 함수를 제공합니다.
- **스트리밍 및 압축 계약**: `read_jsonl`은 `BufReader` 기반의 지연 스트리밍 `Iterator<Item = Result<T>>`를 반환합니다. JSON, JSONL, MessagePack 파일 입출력은 `.gz` 확장자에 대해 `flate2`로 투명하게 압축·해제합니다(`DQ-17`). `zlib_compress`와 `zlib_decompress`는 `flate2::Compression::default()`(레벨 6)를 사용해 `DocBin`에 zlib 스트림을 제공하며, `flate2` 의존성을 `spacy-infra` 내부로 완전히 격리합니다(`DQ-55`).

### 3-5. `spacy_infra::registry` (`DQ-21`, `DQ-22`, `DQ-23`, `rej:catalogue-entry-points`)

- **책임**: 링커 섹션 크레이트나 `unsafe` 코드 없이 표준 `BTreeMap` 기반의 명시적 레지스트리 이중 층위(`Registry<T>`, `RegistryHub`)를 제공합니다.
- **공개 계약**: `Registry<T>`는 계층적 네임스페이스 아래 단일 타입 항목을 결정론적으로 관리하며 중복 등록을 `SpacyError::Registry`로 거부합니다(`register_or_replace`로 명시적 교체 구분). `RegistryHub`는 설정 파일의 `@` 블록을 인스턴스화하는 동적 팩토리 허브로서 `resolve`와 타입 안전 다운캐스트 `resolve_as<T>`를 제공합니다.

### 3-6. `spacy_infra::config` (`DQ-24`, `DQ-25`, `DQ-26`, `DQ-27`, `rej:reflection-fill-config`)

- **책임**: 새로운 외부 설정 크레이트를 추가하지 않고 spaCy v3 `.cfg` 파일과 호환되는 파서, 직렬화기, 중립 설정 모델(`Config`, `ConfigSection`, `ConfigValue`), 변수 보간, 재귀 병합, 오버라이드, 및 상향식 `@` 블록 해석(`ResolvedConfig`)을 제공합니다.
- **호환 계약**: 대문자 Python 리터럴(`True`, `False`, `None`), 따옴표 없는 일반 베어 문자열, `${section:key}`·`${key}`·`${section}`·`$$` 이스케이프, 부모 섹션 필수 선언(`*` 세그먼트 예외), `Config::merge(&self, updates: &Config)`의 `updates` 우선 적용 및 상이한 `@` 블록 통째 교체, 인라인 JSON `@` 객체의 상향식 해석, 그리고 `apply_overrides`의 미존재 섹션 오류 거부를 보장합니다(`DQ-27`).

---

## 4. `spacy-tensor` 텐서·직렬화·연산·선택적 가속 백엔드 계층 (`DQ-112`~`DQ-119`, `DQ-126`, `DQ-142`, `DQ-160`~`DQ-170`, `O-4`)

`crates/spacy-tensor`는 `spacy-infra`에만 의존하는 2단 기반 크레이트로서, 워크스페이스 전역에서 공유하는 다차원 텐서 컨테이너, NumPy/MessagePack 바이너리 코덱, 객체 안전 연산 백엔드 트레이트, 수치 정합성 검증 하네스, 그리고 선택적 하드웨어 가속 백엔드를 호스팅합니다(`DQ-112`). 루트에는 `#![deny(unsafe_code)]`가 선언되어 있으며 기본 빌드에서는 `unsafe` 코드가 0건입니다.

### 4-1. 텐서 프리미티브, 불투명 `TensorStorage<T>`, 및 `DeviceId` (`DQ-114`, `DQ-162`)

- **고정 랭크 및 동적 텐서**: `Array1d<T>`, `Array2d<T>`, `Array3d<T>`, `Array4d<T>`(타입 별칭 `Floats1d`~`Floats4d`, `Ints1d`~`Ints2d`, `Uints2d`, `Uints32_2d`), 다형 래퍼 `NdArray`(`F32`, `F64`, `I32`, `I64`, `U32`, `U64`, `U8`), 가변 길이 시퀀스 `Ragged<T>`, 그리고 패딩 시퀀스 `Padded<T>`를 제공합니다.
- **불투명 저장소와 디바이스 상주 모델**: `DeviceId`는 `Cpu`와 `Cuda(usize)`를 표현합니다. 비공개 `TensorStorage<T>`는 `Host(Vec<T>)`와 `#[cfg(feature = "cuda")]` 게이트 아래 불투명 `CudaBuffer<T>`(`Arc<CudaSlice<u8>>`, 장치 포인터, 요소 수, 장치 번호) 변형을 보유합니다. 이 구조로 제네릭 `T`에 CUDA 전용 제약을 추가하지 않고도 모든 텐서의 `Send + Sync`와 무패닉 `O(1)` `Clone`을 유지하며, 가변 디바이스 연산에서는 고유 소유 확인이나 새 버퍼 할당으로 쓰기 격리를 보장합니다.
- **제로카피 호스트 접근과 숨은 복사 금지**: `Array1d`~`Array4d`는 `device(&self) -> DeviceId`와 `is_host(&self) -> bool` 조회를 제공합니다. `as_slice(&self) -> Result<&[T]>`, `as_mut_slice(&mut self) -> Result<&mut [T]>`, `into_vec(self) -> Result<Vec<T>>`는 호스트 상주 텐서에서 제로카피 슬라이스·벡터를 반환하고, CUDA 디바이스 상주 텐서에서는 숨은 Device-to-Host 복사나 패닉 없이 즉시 `SpacyError::Tensor`를 반환합니다(`Array2d::row`/`row_mut`/`rows_slice`는 호스트 외 구간에서 `None` 반환). `PartialEq`는 호스트끼리 값 비교, CUDA끼리 숨은 복사 없이 `(device_id, device_ptr, len)` 동일성 비교, 이종 간 `false`로 동작합니다.

### 4-2. `O-4` 소비 종료: `msgpack_numpy` 및 순수 안전 Rust `.npy` 코덱 (`DQ-115`, `DQ-116`, `O-4`)

- **`msgpack_numpy` (`DQ-115`)**: Python `srsly`/`msgpack_numpy`가 사용하는 바이너리 키 맵(`b"nd"`, `b"type"`, `b"kind"`, `b"shape"`, `b"data"`)을 그대로 인코딩·디코딩하여 원본 spaCy 모델 가중치, `Vectors`, `InMemoryLookupKB`, `Doc::tensor`, `DocBin` 텐서를 바이트 단위로 호환 적재합니다. 빅엔디언 정규화, 빈 배열, 0D 스칼라, 레거시 `kind` 누락 포맷을 수용하며, 구조화(structured) 배열과 손상 페이로드는 `SpacyError::Serialization`으로 거부합니다. 또한 `serde` 기반 컨테이너와 결합하는 `MsgpackNdArray` 직렬화 래퍼를 제공합니다(`DQ-126`).
- **순수 Rust `.npy` 코덱 (`DQ-116`)**: 외부 NumPy 크레이트 없이 `.npy` v1.0/v2.0 포맷을 순수 안전 Rust로 읽고 쓰며, `numpy.save` 출력과 바이트 단위로 일치합니다. `spacy-core::vectors`의 디스크 벡터 행렬(`vectors`) 입출력에 직접 사용합니다.

### 4-3. `Ops: Send + Sync`, `CpuOps`, 및 `parity` 검증 하네스 (`DQ-117`~`DQ-119`, `DQ-126`, `DQ-142`, `DQ-162`, `DQ-169`)

- **객체 안전 `Ops: Send + Sync` 트레이트**:
  - **메타 및 전송**: `backend_kind() -> BackendKind`(`Cpu`, `Cuda`, `AppleAccelerate`), `device() -> DeviceId`, `is_accelerated() -> bool`, `to_device_f32`/`to_host_f32`/`to_device_f32_1d`/`to_host_f32_1d`.
  - **행렬·벡터 BLAS 및 유사도**: `gemm`, `gemm_into`, `axpy`, `scal`, `dot`, `add_f32`, `scale_f32`, `row_norms_l2`, `normalize_rows_l2`, `cosine_similarity`(0-노름 시 `NaN` 대신 `0.0`), `argmax_rows`, `topk_rows`.
  - **신경망 커널 (`DQ-126`)**: `relu`, `backprop_relu`, `mish`, `backprop_mish`, `sigmoid`, `backprop_sigmoid`, `softmax`, `backprop_softmax`, `softmax_sequences`, `backprop_softmax_sequences`, `maxout`, `backprop_maxout`, `layernorm`, `backprop_layernorm`, `add_bias_rows`, `sum_rows`, `apply_dropout`, `hash_ids`, `ngrams`, `gather_add`, `scatter_add`, `seq2col`, `backprop_seq2col`, `reduce_sum`/`mean`/`max`/`first`/`last` 및 각 역전파, `pad`/`unpad`, `list2padded`/`padded2list`.
  - **상태 전이 스텝 커널 (`DQ-142`)**: `sum_state_features`, `backprop_sum_state_features`, `arg_max_if_true`.
  - **Residency-Preserving 규약 (`DQ-162`)**: 모든 텐서 연산은 입력 텐서의 상주 위치(`Cpu` 또는 `Cuda(device_id)`)를 보존하며, `CpuOps`는 `DeviceId::Cuda(_)` 입력을, 모든 백엔드는 이종 디바이스 혼합 입력을 즉시 `SpacyError::Tensor`로 거부합니다.
- **`CpuOps` 이중 모드 (`DQ-118`)**: `CpuOps::new()`는 `faer` 0.24(최소 `std` 피처, `Par::Seq`)로 SIMD 고속 `gemm`을 수행하고, `CpuOps::deterministic()`은 순수 스칼라 `f64` 누적 기준 구현으로 크로스 플랫폼 결정론적 검증 기준선을 제공합니다.
- **2층 수치 정합성 하네스 (`spacy_tensor::parity`, `DQ-119`)**: `FloatTolerance`(기본 `atol = 1e-4`, `rtol = 1e-3`)로 최대 절대·상대 오차를 산출하며 `NaN`과 `Inf` 입력을 즉시 실패로 차단합니다.

### 4-4. 선택적 하드웨어 가속 백엔드 (`ml-4`: `DQ-160`~`DQ-170`)

기본 빌드(`default = []`)는 순수 안전 Rust와 `CpuOps`만으로 동작하며, 선택적 Cargo 피처 2종을 통해 하드웨어 가속을 독립적으로 또는 함께 활성화할 수 있습니다.

- **NVIDIA CUDA 백엔드 (`--features cuda`, `crates/spacy-tensor/src/cuda.rs`, `DQ-163`~`DQ-165`)**:
  - `cudarc` 0.19(`std`, `driver`, `cublas`, `dynamic-loading`, `cuda-version-from-build-system`, `fallback-latest`)를 `spacy-tensor` 내부에만 선택 의존성으로 연결하여 `nvcc`가 설치되지 않은 CPU 환경에서도 정상 컴파일됩니다.
  - 모든 탐지·초기화 진입점에서 `cudarc::driver::sys::is_culib_present() && cudarc::cublas::sys::is_culib_present()`를 국소 `#[allow(unsafe_code)]`와 `// SAFETY:` 주석으로 선행 검증해 `libcuda.so`/`libcublas.so` 부재 시 발생하는 `cudarc` 내부 패닉을 원천 차단합니다.
  - `CudaOps`는 `device_id`, CUDA 컨텍스트·스트림, `std::sync::Mutex<CudaBlas>`(락 포이즈닝 시 `SpacyError::Internal`), 그리고 위임용 `CpuOps`를 소유하며 `Send + Sync`를 만족합니다.
  - cuBLAS 네이티브 가속: `gemm`/`gemm_into`는 행 우선 행렬 곱을 열 우선 전치 항등식 $C^T = \operatorname{op}(B)^T \operatorname{op}(A)^T$로 변환해 추가 전치 복사 없이 cuBLAS `sgemm`으로 실행하며, `axpy`, `scal`, `dot`, `row_norms_l2`, `cosine_similarity`는 `cublasSaxpy_v2`, `cublasSscal_v2`, `cublasSdot_v2`, `cublasSnrm2_v2`를 안전 가드(`i32::try_from`, 바이트 길이·정렬 검증, 영길이 빠른 경로, 스트림 동기화, 0-노름 `0.0` 방어)와 함께 호출합니다. 나머지 신경망·상태 전이 커널은 수작업 NVRTC CUDA C 커널을 작성하지 않고 `CpuOps`에 위임하되 Residency-Preserving 규약을 엄격히 유지합니다.
- **Apple Silicon Accelerate 백엔드 (`--features apple-accelerate`, `crates/spacy-tensor/src/apple.rs`, `DQ-166`~`DQ-168`)**:
  - 신규 외부 크레이트 없이 `#[cfg(all(feature = "apple-accelerate", target_os = "macos"))]` 내부에서 `#[link(name = "Accelerate", kind = "framework")]`과 `core::ffi::c_int` 기반 CBLAS 5종(`cblas_sgemm`, `cblas_saxpy`, `cblas_sscal`, `cblas_sdot`, `cblas_snrm2`)을 직접 선언합니다.
  - 모든 국소 `#[allow(unsafe_code)]` FFI 호출 직전에 4단계 안전 가드(`DeviceId::Cpu` 검증, 형상·스트라이드·길이 검증, `i32::try_from` 오버플로 거부, 영길이 안전 Rust 빠른 경로 우회)와 `// SAFETY:` 주석을 배치합니다.
  - `AppleOps`는 내부 락 없는 경량 불변 `Send + Sync` 구조체(`BackendKind::AppleAccelerate`, `DeviceId::Cpu`)로서, 통합 메모리 위에서 BLAS 5종을 CBLAS로 가속하고 나머지 커널을 `CpuOps`에 제로카피 위임합니다. 비-macOS 타깃에서는 프레임워크 링크를 제외하고 `AppleOps::new()`가 플랫폼 미지원 `SpacyError::Tensor`를 반환합니다.
- **전역 가변 상태 없는 통합 선택 API (`DQ-169`, `DQ-170`)**:
  - 피처 독립적 탐지·생성 함수: `is_cuda_available()`, `cuda_device_count()`, `create_cuda_ops(device_id)`, `is_apple_accelerate_available()`, `create_apple_ops()`, `is_gpu_available()`.
  - 통합 선택 함수: `prefer_gpu(gpu_id) -> Arc<dyn Ops>`(우선순위: CUDA -> Apple Accelerate `gpu_id == 0` -> `default_cpu_ops()` 무패닉 폴백), `require_gpu(gpu_id) -> Result<Arc<dyn Ops>>`(동일 우선순위, 무음 폴백 금지, 피처 미활성화·드라이버/장치 부재·플랫폼 미지원·잘못된 `gpu_id`를 구분한 `SpacyError::Tensor` 반환), `require_cpu() -> Arc<dyn Ops>`.

---

## 5. `spacy-core` 1~3계층 아키텍처와 벡터·텐서 실구현 (`DQ-28`~`DQ-56`, `DQ-120`, `DQ-121`)

`crates/spacy-core`는 `#![deny(unsafe_code)]` 아래 `spacy-tensor`와 `spacy-infra`에만 의존하며 1계층 기반 도메인, 2계층 문자열·어휘·단어 벡터, 그리고 3계층 문서·토큰 컨테이너 및 직렬화의 3단 계층을 단방향으로 구성합니다.

### 5-1. 1계층 — 기반 도메인 상수, 평면 레코드, 및 저수준 직렬화 보조

- **`typedefs` (`DQ-30`)**: `HashId = u64`, `AttrT = u64`, `FlagsT = u64`, `SymbolId = u64` 타입 별칭을 정의합니다.
- **`parts_of_speech` (`DQ-30`, `DQ-31`)**: Universal Dependencies 품사 21종을 `#[repr(u64)]` 닫힌 열거형 `Pos`(`NoTag = 0`, `Adj = 84` .. `Space = 103`)로 정의하며 명시적 `from_u64`/`from_name` 변환을 제공합니다.
- **`symbols` (`DQ-31`)**: 원본 `spacy/symbols.pxd`의 예약 심볼 457종(`0..457`, `IDS` 테이블 포함)과 양방향 조회 함수를 정적 테이블로 제공합니다.
- **`attrs` (`DQ-30`, `DQ-31`, `DQ-42`)**: 원본 `spacy/attrs.pxd`의 전체 89종(`NullAttr = 0`, 불리언 플래그 `1..=63`, `Cluster = 72`, `Prob = 82`, `SentEnd = 456`, `"IS_OOV"` 별칭 포함)을 `#[repr(u64)]` 열거형 `AttrId`와 대소문자 비구분 조회(`from_name`, `intify_attr`)로 제공합니다.
- **`structs` (`DQ-31`, `DQ-42`, `DQ-43`, `DQ-44`, `DQ-46`)**: `LexemeData`(64비트 플래그, `OOV_RANK = u64::MAX`, 7종 해시, 스칼라)와 `TokenData`(`lex: LexemeData` 스냅샷 직접 내장, 문자·바이트 오프셋, 구문 트리 캐시, 상대 `head: i32`, 3상태 `sent_start: i8`, `pos: Pos`, `ent_iob: u8`, 어노테이션 해시)를 정의합니다.
- **`util` (`DQ-41`, `DQ-81`)**: `exclude` 필터링 기반 MessagePack 번들(`to_bytes_map`, `from_bytes_map`) 및 디렉터리 입출력(`to_disk_dir`, `from_disk_dir`, `ensure_path`)을 제공합니다.
- **`diag` (`DQ-121`)**: 코어 계층에서 `[W007]`(빈 벡터 유사도), `[W008]`(영벡터 유사도) 경고를 `tracing` 파사드로 발행하는 내부 진단 헬퍼를 제공합니다.

### 5-2. 2계층 — 문자열 인터닝, 어휘 속성, 형태소, 룩업, `Vectors` 실구현, 및 공유 `Vocab`

- **`strings::StringStore` (`DQ-32`~`DQ-34`, `DQ-42`)**: `RwLock` + `PreshMap<Arc<str>>` + 삽입 순서 `Vec<HashId>` 기반의 스레드 안전 양방향 문자열 저장소입니다(`0..457` 예약 심볼 LUT 내장, 해시 충돌 `SpacyError::Internal`, 미등록 ID `E018`).
- **`lex_attrs` (`DQ-36`, `DQ-42`)**: Unicode 15.1.0 정적 범위 테이블 이진 탐색과 순수 Rust `like_email`·`like_url` 스캐너로 언어 중립 어휘 속성 20종과 주입 가능한 `LexAttrGetters`를 제공합니다.
- **`lexeme::Lexeme` (`DQ-35`, `DQ-42`, `DQ-121`)**: `LexemeData` 스냅샷과 `Arc<StringStore>`를 보유하며, `Vocab`의 실제 `Vectors`와 연동한 `has_vector`, `vector`, `vector_norm`, `similarity` 조회를 제공합니다.
- **`morphology::Morphology` (`DQ-37`, `DQ-42`)**: 공유 `Arc<StringStore>`와 독립 `RwLock` 위에서 UD FEATS 문자열을 결정론적으로 정규화·인터닝합니다.
- **`lookups` (`DQ-38`, `DQ-42`)**: 중립 `LookupValue`, `LookupKey`, `BTreeMap<HashId, LookupValue>` + `BloomFilter` 기반 `Table`, 그리고 `Lookups`(`E158`/`E159`)를 제공합니다.
- **`vectors::Vectors` 실구현 (`DQ-40`, `DQ-120`, `O-4` 닫힘)**: `VectorsMode::{Default, Floret}` 이중 모드, `Floats2d` 데이터 행렬과 `BTreeMap<HashId, usize>` 키-행 매핑(`E060` 용량 초과 거부), Floret 서브워드 MurmurHash 해싱, `Ops` 기반 `most_similar`(L2 정규화 및 코사인 Top-K), `msgpack_numpy` 기반 `to_bytes`/`from_bytes`, 그리고 원본 `.npy` + `key2row` 디스크 레이아웃 `to_disk`/`from_disk`를 실구현합니다.
- **`vocab::Vocab` (`DQ-35`, `DQ-39`, `DQ-51`, `DQ-120`)**: `strings`, `lexemes`, `morphology`, `lookups`, `lex_attr_getters`, `stop_words`, `extensions`, 그리고 `ml-1`에서 독립 락으로 승격한 `vectors(RwLock<Vectors>)`의 락 경계를 분리하여 교착 상태를 구조적으로 차단합니다(`with_vectors`, `with_vectors_mut`, `vectors_length`, `set_vector`, `get_vector` 제공).

### 5-3. 3계층 — `spacy_core::tokens` 8개 하위 모듈과 문서 텐서·직렬화 계약

- **`doc::Doc` (`DQ-43`~`DQ-48`, `DQ-50`, `DQ-54`, `DQ-121`)**: `&mut self` 외부 가변성과 `Send + Sync`를 만족하는 단일 소유 문서 컨테이너입니다. 원문 무손실 캐시, `cats`, `spans`, `user_data`, 그리고 `ml-1`에서 실구현한 `tensor: Floats2d`(`tensor()`, `set_tensor()`)를 소유합니다. `has_vector`, `vector`(정적 벡터 평균 또는 `doc.tensor` 폴백), `vector_norm`, `similarity`(`Ops` 기반 코사인, `[W007]`/`[W008]` 진단 발행)를 지원합니다.
- **`token::{Token<'a>, TokenMut<'a>}` 및 `span::Span<'a>` (`DQ-45`, `DQ-46`, `DQ-121`)**: 경량 `Copy` 읽기 뷰와 단일 토큰 가변 뷰를 제공합니다. `Token`과 `Span` 모두 정적 단어 벡터와 `Doc::tensor` 행 폴백을 통한 `has_vector`, `vector`, `vector_norm`, `similarity`를 실구현합니다.
- **`morphanalysis::MorphAnalysis` (`DQ-46`)**: `Vocab::morphology`와 연동한 형태소 파싱·조회·표시를 제공합니다.
- **`span_group::{SpanRecord, SpanGroup}` (`DQ-47`, `DQ-50`)**: 역참조 없는 `SpanRecord` 배열과 결정론적 MessagePack 직렬화를 제공합니다.
- **`retokenize::Retokenizer` (`DQ-48`, `DQ-49`, `DQ-121`)**: 클로저 트랜잭션 `doc.retokenize(|rt| ...)`과 독립 빌더를 제공하며, 병합·분할 시 `Doc::tensor` 행 차원 정합성 유지와 병합 토큰 벡터 평균화를 함께 수행합니다.
- **`underscore` (`DQ-50`~`DQ-53`)**: 중립 `ExtValue`, 문자 오프셋 `UserDataKey`, `Vocab` 내장 `ExtensionRegistry`, 3분류 `ExtensionSpec`, 및 `Underscore`/`UnderscoreMut`를 제공합니다.
- **`serialize::{AttrArray, DocBin}` (`DQ-54`, `DQ-55`, `DQ-121`)**: `Doc::to_bytes`/`from_bytes`와 `.spacy` 컨테이너 `DocBin`은 이제 `spacy_tensor::msgpack_numpy`를 통해 비어 있지 않은 `Doc::tensor`를 무손실로 왕복 직렬화합니다.

---

## 6. `spacy-language` 4계층 아키텍처와 공개 계약 (`DQ-58`~`DQ-84`, `DQ-122`, `DQ-126`, `O-2`)

`crates/spacy-language`는 `#![deny(unsafe_code)]` 아래 8개 영역(`diag`, `defaults`, `lang`, `tokenizer`, `pipe_analysis`, `pipeline`, `language`, `util`)과 크레이트 루트 `blank` 진입점으로 구성됩니다.

- **`diag` (`DQ-59`, `O-2` 닫힘)**: `tracing` 파사드 기반 내부 진단 헬퍼(`emit_warning`, `emit_warning_event`, `emit_debug`, `emit_trace`)를 제공하며 구독자 크레이트를 추가하지 않습니다.
- **`defaults` 및 `lang` (`DQ-60`~`DQ-62`, `DQ-70`)**: `LanguageDefaults`, `LanguageSpec`, `char_classes`, `punctuation`, `base_exceptions`(176건), `BASE_NORMS`(45종), `default_config`, `XxLanguage`, 및 전역 싱글턴 없는 `LanguageRegistry`(`E048`)를 제공합니다.
- **`tokenizer` (`DQ-63`~`DQ-70`)**: `fancy-regex`를 불투명 래퍼 뒤로 격리한 비파괴적 2단계 `Tokenizer`, `RwLock<PreshMap<CachedTokens>>` 청크 캐시, `explain()` 7종 라벨, 및 spaCy 8종 키 직렬화를 제공합니다.
- **`pipe_analysis` (`DQ-71`)**: `DOC_ATTRS`(52종)·`TOKEN_ATTRS`(78종) 정적 검증(`E180`~`E185`)과 선행 컴포넌트 `assigns` 기반 요구 속성 추적을 순수 함수로 제공합니다.
- **`pipeline` (`DQ-72`, `DQ-73`, `DQ-126`)**: 객체 안전 `Pipe: Send + Sync`(`call`, `pipe_batch`, `as_any`, `as_any_mut`, `exclude` 직렬화), `FactoryMeta`, `FactoryContext<'a>`(하위 호환 최소 확장 `registry_hub: Option<&'a RegistryHub>` 포함, `DQ-126`), `FunctionPipe`, 및 `FactoryRegistry`를 제공합니다.
- **`language` (`DQ-74`~`DQ-80`, `DQ-122`)**: 최상위 락 없는 `&self` 병렬 `pipe`/`pipe_tuples`(`std::thread::scope`)와 `&mut self` 동적 파이프라인 제어(`add_pipe`, `disable_pipes`, `with_select_pipes` 등), `config`/`meta` 자동 동기화, `[nlp.vectors]` 실구현(`"spacy.Vectors.v1"` 및 `VectorsFactory`, `VectorsMetaInfo` 자동 교정, `DQ-122`), 그리고 명시적 순서(`config.cfg` -> `meta.json` -> `vocab` -> `tokenizer` -> `components`)의 `exclude` 직렬화 및 `load_from_disk`를 제공합니다.
- **`util` 및 `blank` (`DQ-81`~`DQ-83`)**: `spacy_core::util` 재노출과 `get_lang_class`, `load_config`, `load_model_from_config`, `load_model_from_path`, `blank`를 제공합니다.

---

## 7. `spacy-rules` 5~6계층 아키텍처와 KB 벡터 실구현 (`DQ-85`~`DQ-110`, `DQ-123`)

`crates/spacy-rules`는 `#![deny(unsafe_code)]` 아래 5계층 규칙 매칭·지식 베이스(`matcher`, `kb`), 6계층 비신경망 규칙 파이프 7종(`pipeline`), 외부 사전 적재(`lookups`), 언어 별칭 및 영어 언어 모듈(`lang`), 내부 진단(`diag`), 그리고 통합 조립 진입점(`util`)을 제공합니다.

- **5계층 규칙 매칭 (`matcher`, `DQ-86`~`DQ-91`, `DQ-97`)**: 순수 안전 Rust `levenshtein`, `TokenPattern`·`CompiledRegex`, 결정론적 NFA `Matcher`, `BTreeMap` 트라이 `PhraseMatcher`, 20종 Semgrex `DependencyMatcher`, 및 `filter_spans`/`filter_match_spans`를 제공합니다.
- **5계층 지식 베이스 (`kb`, `DQ-92`~`DQ-95`, `DQ-123`)**: 객체 안전 `KnowledgeBase: Send + Sync`, `Candidate`(엔티티 벡터 `with_vector`/`entity_vector` 실구현), 그리고 `InMemoryLookupKB`를 제공합니다. `ml-1`에서 `InMemoryLookupKB`에 `Floats2d` 기반 엔티티 벡터 저장소(`E141` 차원 불일치 검증, `remove_entity` 결정론적 행 압축, `msgpack_numpy` 바이너리 직렬화, `to_disk`/`from_disk`)를 실구현하여 `O-4` 제약을 완전히 해소했습니다(`DQ-123`).
- **6계층 비신경망 규칙 파이프 7종 (`pipeline`, `DQ-98`~`DQ-105`)**: `Sentencizer`, `MergeEntities`/`merge_entities`, `MergeSubtokens`/`merge_subtokens`, `EntityRuler`, `AttributeRuler`, `SpanRuler`, `Lemmatizer`(`Lookup`/`Rule` 모드)를 제공합니다.
- **외부 사전 적재·언어 별칭·영어 모듈 (`lookups`, `lang`, `DQ-106`~`DQ-109`)**: 대용량 사전 비내장 원칙에 따른 `.json`/`.msgpack`/`.gz`/`lookups.bin` 적재기, `LANG_ALIASES`(73개 정규 코드, 94개 별칭), 영어 `EnLanguage`(326 불용어, 988 토크나이저 예외, `like_num`, 순수 `syntax_iterators::noun_chunks`), 및 전역 싱글턴 배제 통합 조립 함수를 제공합니다.

---

## 8. `spacy-ml` 경량 `thinc` 코어, 신경망 아키텍처, 상태 전이 엔진, 및 `spacy::load` (`DQ-125`~`DQ-159`, `DQ-171`)

`crates/spacy-ml`는 `#![deny(unsafe_code)]`와 단방향 의존성(`spacy-ml -> spacy-rules -> spacy-language -> spacy-core -> spacy-tensor -> spacy-infra`) 아래 신규 외부 크레이트 0건으로 6계층 신경망 추론·역전파 기반과 최상위 모델 로더를 구현합니다(`DQ-125`).

### 8-1. 자체 경량 `thinc` 코어 (`spacy_ml::thinc`, `DQ-127`~`DQ-131`, `DQ-147`)

- **실행·소유 모델 (`model`, `random`, `DQ-127`, `DQ-128`)**:
  - `ThincValue` 열거형(`Floats1d`~`Floats3d`, `Ints1d`/`Ints2d`, `Uints2d`, `RaggedF32`/`RaggedU64`, `PaddedF32`, `Floats2dList`/`Uints2dList`, `DocsInput`, `SparseFeatures`, `Pair`), 읽기 전용 `ModelContext<'a>`(`ops: &'a dyn Ops`, `docs: &'a [Doc]`, `is_train: bool`, 결정론적 시드), 그리고 고정 시드 PRNG `Rng` 및 가중치 초기화기(`GlorotUniform`, `Zero`, `Ones`, `Uniform`)를 제공합니다.
  - `Model`은 `name`, `dims`, `params`, `grads`, `attrs`, `layers`, `refs`, `Arc<dyn LayerOp>`로 구성된 `Send + Sync` 트리입니다. 추론 `predict(&self, ...)`는 내부 락 없이 멀티스레드 동시 실행을 보장하며, 학습·검증용 `begin_update(&self, ...)`는 역전파 클로저 `Backprop`를 반환해 `Backprop::apply(..., &mut Model, &dyn Ops)`로 가변 그래디언트 누적을 분리합니다.
- **원본 Thinc MessagePack 직렬화 (`serialize`, `DQ-131`)**: 원본 Thinc의 4키 BFS MessagePack 와이어 포맷(`nodes`, `params`, `dims`, `attrs`)과 `msgpack_numpy` 파라미터 직렬화를 구현하여 Python `thinc`에서 저장한 모델 가중치를 직접 로드하고 왕복 직렬화할 수 있습니다.
- **핵심 레이어·조합기·수치 검증 (`layers`, `combinators`, `gradcheck`, `DQ-129`, `DQ-130`, `DQ-147`)**:
  - 레이어: `linear`, `maxout`, `mish`, `relu`, `softmax`/`softmax_v2`/`softmax_activation`, `logistic`/`sigmoid_activation`, `layernorm`, `dropout`, `expand_window`, `embed`, `hash_embed`, `sparse_linear`/`sparse_linear_v2`, `static_vectors`, `parametric_attention`/`parametric_attention_v2`, `reduce_sum`/`mean`/`max`/`first`/`last`, 컨테이너 변환(`list2array`, `array2list`, `list2ragged`, `ragged2list`, `list2padded`, `padded2list`), `ints_getitem`, `noop`, `resizable`, 및 상태 전이용 `precomputable_affine`(`W[nF, nO, nP, nI]`, `b[nO, nP]`, `pad[1, nF, nO, nP]`).
  - 조합기: `chain`, `concatenate`, `residual`, `add`, `clone_layer`, `with_array`, `with_list`, `with_ragged`, `with_padded`, `with_flatten`, `with_getitem`, `map_list`, `tuplify`.
  - 중심 유한 차분 `gradcheck`: 전 레이어·조합기·아키텍처의 입력 및 파라미터 역전파 정확성을 수치 미분으로 검증합니다.

### 8-2. `spacy.ml` 아키텍처 및 `RegistryHub` 확장 (`spacy_ml::models`, `DQ-132`, `DQ-133`, `DQ-147`~`DQ-151`)

- **임베딩·인코더·공유 리스너**: `FeatureExtractor`, `CharEmbed`/`CharacterEmbed`, `MultiHashEmbed`, `MaxoutWindowEncoder`/`MishWindowEncoder`, `HashEmbedCNN`, `Tok2Vec`, `Tok2VecListener`를 원본 `Model` 트리·`refs` 구조와 호환되게 구현합니다.
- **분류·스팬·표제어 아키텍처**: `Tagger`, `TextCatBOW`/`TextCatReduce`/`TextCatCNN`/`TextCatEnsemble`, `SpanCategorizer`, `MeanMaxReducer`, `SpanSuggester`(n-gram·청크 후보 생성), `span_maker`, 및 `EditTrees`·`EditTreeLemmatizer`를 구현합니다.
- **상태 전이·엔티티 링킹 아키텍처 (`DQ-147`~`DQ-151`)**:
  - `spacy.TransitionBasedParser.v1/.v2`(`spacy-legacy.TransitionBasedParser.v1` 포함)와 2단계 실행기 `ParserStepModel`(배치당 1회 `tok2vec` + `PrecomputableAffine` 사전 계산 후 무락 반복 스텝 스코어링) 및 역전파용 `ParserStepTrainer`를 제공합니다. `nP >= 2`는 Maxout, `nP == 1`에서는 `use_upper == true`일 때 ReLU·`use_upper == false`일 때 항등으로 탐욕·빔·`begin_update` 3경로를 통일합니다(`DQ-159`).
  - `spacy.EntityLinker.v1/.v2`(`spacy-legacy.EntityLinker.v1` 포함)를 원본 `Model` 트리·`refs`와 호환되게 구현합니다.
- **`RegistryHub` 일괄 등록**: `register_builtin_ml_registries(&mut RegistryHub)`는 `@architectures`, `@layers`, `@misc`(`spacy.CandidateGenerator.v1`, `spacy.CandidateBatchGenerator.v1`, `spacy.EmptyKB.v1/.v2`, `spacy.KBFromFile.v1` 등)를 표준 `RegistryHub`에 일괄 등록합니다.

### 8-3. 상태 전이 엔진 및 `O-3` 공식 종결 (`spacy_ml::parser_internals`, `DQ-143`~`DQ-146`, `DQ-159`, `O-3`)

- **`StateClass` (`stateclass.rs`, `DQ-143`, `DQ-159`)**: 스택·버퍼·의존 아크·개체 경계·3값 `sent_start`(`1`/`-1`/`0`)·사전 `ents`·금지 스팬(`incorrect_spans_key`)을 보유하며, 원본 `_state.pxd`와 일치하는 6종 컨텍스트 특징 슬롯(`n = 1, 2, 3, 6, 8, 13`)을 추출합니다.
- **`TransitionSystem`, `ArcEager`, `BiluoPushDown`, `nonproj` (`DQ-144`, `DQ-159`)**: 의존 구문 분석용 `ArcEager`(의사 비투영 `DELIMITER = "||"` 및 `nonproj::deprojectivize` 복원 포함)와 개체명 인식용 `BiluoPushDown`(내부 `"U-"` 차단 액션 지원 및 `move_names()` 숨김 포함)을 원본 액션 ID·유효 조건·`moves` 와이어 포맷(MessagePack + JSON `labels_by_action`, 구모델 `"cfg"` 누락 수용)과 1:1 호환되게 구현합니다.
- **탐욕 디코딩과 결정론적 `BeamSearch` (`beam.rs`, `DQ-146`)**: `beam_width == 1`은 제자리 탐욕 전이로 실행하고, `beam_width > 1`은 `min_density` 소프트맥스 컷오프·완료 상태 경로 보정·결정론적 타이브레이크·교착 안전 탈출을 수행합니다.
- **`O-3` 릴리스 벤치마크 실측 종결 (`tests/bench_o3_parser.rs`, `DQ-145`, `O-3` 닫힘)**: `ml-3`에서 무의존성 릴리스 벤치마크 3종을 실측한 결과, 시나리오 1(탐욕 20토큰×10,000문서)에서 `ArcEager` **5.98M tok/s**·`BiluoPushDown` **5.88M tok/s**, 시나리오 2(10,000토큰 장문)에서 `ArcEager` **6.36M tok/s**, 시나리오 3(탐욕 `w=1` 할당 비중 **0.73%**, 비가지치기 빔 `w=4` **8.15%**·`w=16` **19.79%**)을 기록해 기본 탐욕 기준치(`>= 1.00M tok/s` 및 `< 5%`)를 크게 상회했습니다. 이에 따라 외부 아레나 할당기(`bumpalo` 등)를 도입하지 않고 `O-3`을 공식 `"닫힘"`으로 종결했습니다.

### 8-4. 신경망 파이프라인 10종, `set_pipeline_ops`, 및 최상위 `spacy::load` (`DQ-134`~`DQ-141`, `DQ-152`~`DQ-159`, `DQ-171`, `DQ-172`)

- **`TrainablePipe` 및 `Tok2Vec`+`Listener` (`DQ-134`, `DQ-135`)**: 공통 핵심 `TrainablePipeCore`(모델, `Arc<dyn Ops>`, `cfg`, 직렬화)와 `TrainablePipe: Pipe` 트레이트를 정의합니다. `Tok2Vec`은 `ListenerChannel`로 공유 토큰 텐서를 방송하고, 하류 컴포넌트는 `connect_tok2vec_listeners(&mut Language)`로 무락 `Tok2VecListener` 배선을 완료합니다.
- **내장 신경망 파이프 10종 (총 21종 내장 팩토리)**:
  - 비상태전이 7종: `Tok2Vec`, `Tagger`, `Morphologizer`, `Senter`, `TextCategorizer`(`textcat`, `textcat_multilabel`), `SpanCategorizer`(`spancat`, `spancat_singlelabel`), `EditTreeLemmatizer`(`trainable_lemmatizer`).
  - 상태 전이 및 링킹 3종: `TransitionParserCore<T>` 기반 `DependencyParser`(`parser`, `beam_parser`), `EntityRecognizer`(`ner`, `beam_ner`), 및 `KnowledgeBase` 4종 `exclude` 직렬화와 결정론적 스코어링(`score = prior + sim - (prior * sim)`, `E030`/`E139`/`E148`/`E1018`/`E1043`/`E1044`)을 구현한 `EntityLinker`(`entity_linker`).
  - 규칙 파이프 7종(`spacy-rules`)과 신경망 팩토리 14종(별칭·빔 변형 포함)을 통합해 총 **21종 내장 팩토리**를 제공합니다.
- **파이프라인 백엔드 일괄 전환 (`set_pipeline_ops`, `DQ-171`)**: `set_pipeline_ops(nlp: &mut Language, ops: Arc<dyn Ops>) -> usize`는 비활성 컴포넌트를 포함한 파이프라인 전체(`nlp.component_names()`)를 순회하며 내장 `TrainablePipe` 10종의 연산 백엔드를 일괄 교체하고 갱신된 컴포넌트 수를 반환합니다. `load_with_options`의 `LoadOptions::ops` 주입 경로 역시 `set_pipeline_ops` 단일 함수로 통일했습니다.
- **최상위 `spacy::load` 결정론적 경로 탐색 계약 (`DQ-156`, `DQ-157`, `DQ-159`)**:
  1. `"blank:<lang>"` 접두사 처리 (`blank_with_options` + `LoadOptions::ops` 주입 + `connect_tok2vec_listeners`).
  2. 직접 경로 해석: `config.cfg` 직접 포함 -> `meta.json`의 `{lang}_{name}-{version}` 중첩 디렉터리 -> 1단계 하위 `<pkg>-<ver>/config.cfg` 결정론적 탐색(디렉터리 존재 + `config.cfg` 부재 시 `E053`).
  3. `LoadOptions::search_paths` 순차 탐색.
  4. 환경변수 `SPACY_MODEL_PATH`(`std::env::split_paths`) 및 `SPACY_MODEL_DIR` 탐색. 모두 실패 시 `E050` 반환.

---

## 9. 전역 아키텍처 불변식 및 3층 품질·가속 검증 체계 (`DQ-173`)

### 전역 불변식

1. **Python spaCy 동등 경험 (`F-1`)**: 공개 타입명, `_` 접미사 조회 관례, 비트 호환 해시, `.cfg` 문법, `[E###]`·`[W###]` 진단 코드, `.spacy`·Thinc·`msgpack_numpy`·`.npy` 와이어 포맷, 21종 내장 팩토리, `spacy::load`, 그리고 `spacy::prefer_gpu`·`require_gpu`·`require_cpu` 흐름에서 Python spaCy 사용자가 동일한 결과를 얻도록 설계합니다.
2. **시점 중립성 및 외부 의존성 통제 (`F-2`, `DQ-3`)**: 워크스페이스 전역에서 `edition = "2024"`와 안정 도구 체인을 유지하며 nightly 기능과 실험적 피처를 금지합니다. 모든 외부 의존성은 루트 `[workspace.dependencies]` 한 곳에서만 선언하고 내부 래퍼와 `SpacyError` 뒤로 격리합니다.
3. **무패닉 안전성 및 국소 FFI 격리 (`DQ-9`, `DQ-161`)**: 프로덕션 코드에서 `.unwrap()`, `// INVARIANT:` 없는 `.expect()`, `.unwrap_or_default()`, `panic!()`, `todo!()`, `unimplemented!()`, 에러를 삼키는 `let _ = ...`를 금지하며, `unsafe`는 기본 빌드 0건 및 가속 피처 내부 최소 FFI 함수(`// SAFETY:` 필수)에만 국한합니다.
4. **전역 가변 상태 배제, 락 분리, 및 결정론 (`DQ-14`, `DQ-39`, `DQ-74`, `DQ-128`, `DQ-169`)**: 프로세스 전역 가변 싱글턴과 암묵적 전역 GPU 디바이스 상태를 전면 배제합니다. 추론 경로는 `&self`와 `Send + Sync`로 멀티스레드 동시 실행을 지원하고, 설정·가중치 변경은 `&mut self`로 분리하며, 직렬화·순회·타이브레이크는 `BTreeMap`/`BTreeSet`/고정 시드 해셔로 결정론을 보장합니다.

### 3층 검증 및 커뮤니티 실기 하드웨어 테스트 실행 안내 (`DQ-173`)

프로젝트는 CPU 전용 CI 환경과 실제 가속기 보유 커뮤니티 환경을 모두 포괄하는 3층 검증 체계를 유지합니다.

1. **1층 — 기본 순수 Rust CI (`default = []`)**:
   ```bash
   cargo xtask ci
   ```
   `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo xtask check-ledger` 5단계를 경고·오류 0건으로 검증합니다.
2. **2층 — CPU 전용 환경 가속 피처 3종 컴파일·린트·오류·폴백 검증**:
   ```bash
   for f in "cuda" "apple-accelerate" "cuda,apple-accelerate"; do
     cargo clippy --workspace --all-targets --features "$f" -- -D warnings
     cargo test --workspace --features "$f"
     RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --features "$f"
   done
   ```
   `nvcc`와 macOS 프레임워크가 없는 환경에서도 3종 피처 조합의 경고 0건 빌드, `Send + Sync` 컴파일 타임 단언, 및 드라이버/플랫폼 부재 시 무패닉 `SpacyError::Tensor`·CPU 폴백을 상시 검증합니다.
3. **3층 — 커뮤니티 실기 하드웨어 교차 검증 (`#[ignore]`, 피처 빌드 상시 컴파일 보장)**:
   - **NVIDIA CUDA GPU 실기 커널 패리티 (`crates/spacy-tensor/tests/parity_cuda.rs`)**:
     ```bash
     cargo test --release -p spacy-tensor --features cuda --test parity_cuda -- --ignored --nocapture
     ```
   - **Apple Silicon macOS Accelerate 실기 커널 패리티 (`crates/spacy-tensor/tests/parity_apple.rs`)**:
     ```bash
     cargo test --release -p spacy-tensor --features apple-accelerate --test parity_apple -- --ignored --nocapture
     ```
   - **신경망 파이프라인 E2E 가속 패리티 (`crates/spacy-ml/tests/parity_accel_pipeline.rs`)**:
     ```bash
     # NVIDIA CUDA 환경
     cargo test --release -p spacy-ml --features cuda --test parity_accel_pipeline -- --ignored --nocapture

     # Apple Silicon macOS 환경
     cargo test --release -p spacy-ml --features apple-accelerate --test parity_accel_pipeline -- --ignored --nocapture

     # 실모델(en_core_web_sm) 교차 검증 포함 시
     SPACY_MODEL_DIR=/path/to/en_core_web_sm cargo test --release -p spacy-ml --features cuda --test parity_accel_pipeline -- --ignored --nocapture
     ```
   각 실기 테스트는 `CpuOps::deterministic()` 기준선 대비 최대 절대·상대 오차와 소요 시간을 출력하며 `spacy_tensor::parity` 허용 오차와 어노테이션 완전 일치를 검증합니다.

---

## 10. 이연 항목 전량 종결 현황 및 후속 아크 진입 경계

### 이연 항목 현황 (`docs/decisions/deferred.json`)

초기 `infra-1`에서 등재한 4건의 이연 항목(`O-1`~`O-4`)은 모두 각 해당 아크에서 실구현 또는 실측 근거를 확보하여 공식 종결했습니다(살아 있는 이연 항목 0건).

| ID | 제목 | 최종 상태 | 종결 아크 및 근거 요약 |
|---|---|---|---|
| `O-1` | Python spaCy 에러 코드 체계 매핑 도입 | **닫힘 (소비)** | `core-1`에서 `DQ-29`(`SpacyError::Domain`, `code()`)로 소비하여 공식 종료했습니다. |
| `O-2` | `tracing` 기반 구조화 로깅 도입 | **닫힘 (소비)** | `language-1`에서 `DQ-59`(`tracing` 파사드 및 `[W###]` 구조화 진단 헬퍼, 구독자 미포함)로 소비해 `spacy-core`·`spacy-language`·`spacy-rules`·`spacy-ml` 전역에서 실사용합니다. |
| `O-3` | 외부 아레나 할당기(`bumpalo` 등) 도입 여부 재검토 | **닫힘** | `core-2`(`4.21M tok/s`, `DQ-56`)와 `ml-3` 상태 전이 릴리스 벤치마크(`ArcEager` `5.98M tok/s`·`BiluoPushDown` `5.88M tok/s`, 탐욕 `w=1` 할당 비중 `0.73%`, `DQ-145`) 실측이 기준치를 크게 상회함에 따라 외부 아레나 할당기 미도입으로 공식 종결했습니다. |
| `O-4` | `srsly` `msgpack_numpy` 바이너리 확장 타입 지원 | **닫힘 (소비)** | `ml-1`에서 `spacy_tensor::msgpack_numpy`와 순수 Rust `.npy` 코덱(`DQ-115`, `DQ-116`)으로 소비하여 `Vectors`, `Doc`/`DocBin` 텐서, `InMemoryLookupKB` 엔티티 벡터, 및 Thinc 모델 가중치 직렬화를 완결했습니다. |

### 후속 아크 진입 경계

1. **후속 `training` 아크 (7계층 학습 · 평가 · 시각화 · CLI)**:
   - 대상 범위: `Example`, `Corpus`, `Scorer`, 옵티마이저(`Adam`, `SGD`)·학습률 스케줄러, `Language` 학습·평가 루프(`initialize`, `update`, `evaluate`, `rehearse`, `resume_training`), 컴포넌트별 `score` 평가 메서드(`DQ-76`, `DQ-98`), `Tokenizer::score`, `displacy`, 및 `cli` 도구를 `spacy-ml` 위에 단방향으로 구축합니다.
   - 기확보 확장 경계: `spacy_ml::thinc::Model::begin_update`와 `Backprop::apply`, `ParserStepTrainer`의 다단계 역전파, `TrainablePipe::model_mut` 및 `set_ops`, 그리고 `TransitionSystem`의 추론·오라클 분리 구조를 그대로 소비해 기존 1~6계층 공개 API를 깨지 않고 학습 루프를 얹을 수 있습니다.
2. **후속 위성 `spacy-transformers` 아크 (`en_core_web_trf`)**:
   - 대상 범위: 트랜스포머 백본 인코더, 서브워드-토큰 정렬(`Alignment`), 문서별 `TransformerData` 확장 저장, 및 `TransformerListener`를 별도 위성 크레이트로 분리 구축합니다.
   - 기확보 확장 경계: `spacy_ml::pipeline::tok2vec::ListenerChannel` 공유 방송 채널, `TrainablePipe`·`RegistryHub`의 `@architectures`/`@layers` 동적 해석 경로, `spacy::load_with_options`(`LoadOptions::ops` 및 `registry_hub` 주입), 그리고 `spacy::prefer_gpu`/`require_gpu`/`set_pipeline_ops`의 가속기 전환 계약을 그대로 재사용합니다.
