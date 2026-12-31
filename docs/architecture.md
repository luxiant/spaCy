# spaCy Rust 포팅 아키텍처 (`docs/architecture.md`)

이 문서는 Rust 기반 spaCy 포팅 프로젝트의 19개 멤버 워크스페이스 구조(루트 `spacy-resf` 파사드[`[lib] name = "spacy"`]와 내부 본체 라이브러리 9종, CLI 바이너리 1종[`spacy-resf-cli` / `spacy-resf`], 비배포 검증 도구 `xtask` 1종, 그리고 독립 배포 MIT 위성 크레이트 7종)와 단방향 계층·격리·패키징·문서 경계를 기술합니다. 본체 6개 아크(`infra`, `core`, `language`, `rules`, `ml`, `training`), 위성 확장 5개 아크(`sat-bridge`, `sat-layout`, `sat-experimental`, `sat-transformers`, `sat-llm`), 출고 전 감사 아크 `audit-cleanup`(`audit-cleanup-1`, `audit-cleanup-2`), v1.0.0 패키징·`docs.rs`·공개 문서 아크 `pkg-docs`(`pkg-docs-1`, `pkg-docs-2`), v1.0.0 최종 릴리스 아크 `release`(`release-1`: 독립 배포 위성 MIT `LICENSE` 동봉 및 형제 선례 정렬, 17개 `.crate` 아카이브·`publish --dry-run`·배포 전/후 클린 소비자 스모크·`cargo install spacy-resf-cli --version 1.0.0 --locked`, 9단계 단방향 DAG 순차 `crates.io` `1.0.0` 배포, `docs.rs` 17/17 첫 빌드 성공, 및 `v1.0.0` 주석 태그 확정), 커뮤니티 다국어 파이프라인 인프라·아카이브 아크 `lang-archive`(`lang-archive-1`, `lang-archive-2`: 19번째 독립 배포 MIT 위성 `crates/spacy-community-pipeline` 편입, 루트 `[patch.crates-io]` 본체 4종 단일화, 정본 `community-models/registry.json`·내장 `src/bundled_registry.json` 바이트 1:1 동기화, `community-models/recipes/` 8개 언어 경량 클린룸 레시피, `spacy-resf download --community` 탐색·필터링·스트리밍 FIPS 180-4 SHA-256 사전 검증·`community-segmenters` 피처, 및 `community-models-v1` 13개 언어 14종 하이브리드 CPU 아카이브 호스팅·2층 검증), 그리고 커뮤니티 위성 신규 등록 및 CLI 소수 버전 승격 배포 아크 `community-release`(`community-release-1`: `spacy-resf-community-pipeline` `1.0.0` `crates.io` 최초 등록 및 `spacy-resf-cli` `1.1.0` 독립 소수 버전 승격 배포, 배포 전/후 실인덱스 클린 소비자 스모크·`cargo install spacy-resf-cli --version 1.1.0 --locked` 2구성 실설치 검증, `docs.rs` 2/2 첫 빌드 성공 [`6311827`, `6311832`], 및 크레이트별 주석 태그 2종 [`spacy-resf-community-pipeline-v1.0.0`, `spacy-resf-cli-v1.1.0`] 확정)의 최종 결과를 통합 반영합니다. 본 문서의 모든 설계 근거는 `docs/decisions/` 아래 결정 원장의 확정 항목 총 399건(`F-1`~`F-2`, `DQ-1`~`DQ-388`, `O-1`~`O-6` [닫힘 4건 `O-1`~`O-4`, 살아 있음 2건 `O-5`~`O-6`], 기각 3종)과 일치합니다.

---

## 1. 워크스페이스 및 19개 크레이트 단방향 계층·격리·패키징 구조 (`DQ-1`, `DQ-4`, `DQ-28`, `DQ-58`, `DQ-85`, `DQ-112`, `DQ-125`, `DQ-160`, `DQ-175`, `DQ-216`, `DQ-219`, `DQ-227`, `DQ-234`, `DQ-236`, `DQ-240`, `DQ-244`, `DQ-250`, `DQ-261`, `DQ-281`, `DQ-283`, `DQ-286`, `DQ-314`, `DQ-315`, `DQ-317`, `DQ-319`, `DQ-342`, `DQ-343`, `DQ-345`, `DQ-346`, `DQ-354`, `DQ-356`~`DQ-374`, `DQ-378`, `DQ-383`~`DQ-388`)

프로젝트는 멀티 크레이트 Cargo Workspace 구조를 채택하며(`DQ-1`), 루트 `Cargo.toml`의 `members = [".", "crates/spacy-infra", "crates/spacy-tensor", "crates/spacy-alignments", "crates/spacy-core", "crates/spacy-language", "crates/spacy-rules", "crates/spacy-ml", "crates/spacy-training", "crates/spacy-displacy", "crates/spacy-cli", "crates/spacy-udpipe", "crates/spacy-stanza", "crates/spacy-layout", "crates/spacy-experimental", "crates/spacy-transformers", "crates/spacy-llm", "crates/spacy-community-pipeline", "crates/xtask"]`로 총 19개 크레이트(배포 대상 18종: 본체 라이브러리 10종 + CLI 바이너리 1종 + 독립 배포 위성 크레이트 7종, 비배포 개발·검증 도구 `xtask` 1종)를 관리합니다. `pkg-docs-1`(`DQ-356`, `DQ-357`)에서 배포 크레이트의 패키지명을 `spacy-resf` / `spacy-resf-*`(`v1.0.0`, `rust-version = "1.95"`, `edition = "2024"`, `license = "MIT"`, `repository`/`homepage = "https://github.com/luxiant/spacy"`)로 통일하되 `[lib] name` 18종(`spacy`, `spacy_*`)과 디렉터리 경로(`crates/spacy-*`)는 그대로 보존했습니다. 또한 `lang-archive-1`(`DQ-371`, `DQ-383`)에서 `crates.io`의 `morpheme_segmentation v1.1.0`이 직접 의존하는 본체 4종(`spacy-resf-infra`, `spacy-resf-core`, `spacy-resf-language`, `spacy-resf-rules`)만 루트 `Cargo.toml`의 `[patch.crates-io]`에 로컬 `path`로 최소 단일화하여 이중 출처 타입 불일치와 `Cargo.lock` 중복 엔트리를 제거하고 `Cargo.lock` 고유 외부 크레이트를 `486`종(`morpheme_segmentation v1.1.0` 단독 `+1`종)으로 유지했으며, `community-release-1`(`DQ-388`)에서 무변경 기존 16개 크레이트(본체 10종·기존 위성 6종)의 `1.0.0`을 그대로 보존한 채 `spacy-resf-community-pipeline` `1.0.0` 최초 등록과 `spacy-resf-cli` `1.1.0` 독립 소수 버전 승격 배포(`Cargo.lock` yanked `serde` 3종 `1.0.230` 표적 패치 포함, 고유 외부 `486`종 불변)를 완결하여 배포 대상 18종 전량을 `crates.io`에 정식 등재했습니다. 리포지토리 루트 패키지 `spacy-resf`는 워크스페이스 루트이자 최상위 파사드 라이브러리 `spacy`(`src/lib.rs`)를 겸합니다(`DQ-4`).

- `crates/spacy-infra`: 에러, MurmurHash, `PreshMap`/`BloomFilter`, 직렬화, 레지스트리, `.cfg` 설정 해석기 (`infra` 아크)
- `crates/spacy-tensor`: 고정 랭크 텐서·`NdArray`·`Ragged`·`Padded`, `msgpack_numpy` 및 순수 Rust `.npy` 코덱, `Ops: Send + Sync`, `faer` 내부 격리 `CpuOps`, 수치 패리티 하네스, 및 선택적 CUDA·Apple Accelerate 가속 백엔드 (`ml-1`~`ml-4`)
- `crates/spacy-alignments`: `spacy-tensor`와 `spacy-infra`에만 단방향 의존하는 독립 경량 공용 양방향 토큰 정렬 크레이트(`get_alignments`, `get_alignments_strict`, `Alignment`, `E949`, `sat-bridge-1`)
- `crates/spacy-core`: 1~3계층 도메인 상수, `StringStore`, `Lexeme`, `Morphology`, `Lookups`, `Vectors` 실구현, `Vocab`, `Doc`·`Token`·`Span`·`Retokenizer`·`Underscore`·`DocBin` (`core` 아크 + `ml-1` 벡터·텐서 실구현)
- `crates/spacy-language`: 4계층 진단 파사드, 언어 기본값, 객체 안전 `DocTokenizer: Send + Sync` 교체 경계 및 내장 `Tokenizer`, `DocTokenizerFactory`, `pipe_analysis`, `Pipe`/`FactoryRegistry`, 단일 다형 토크나이저 슬롯 기반 `Language` 오케스트레이터, `[nlp.vectors]` 조립, `from_config`·`is_serializable()` 분기 `exclude` 직렬화 (`language` 아크 + `ml-1`·`ml-2`·`sat-bridge-1` 확장)
- `crates/spacy-rules`: 5계층 규칙 매처·`InMemoryLookupKB`(엔티티 벡터 실구현), 6계층 비신경망 규칙 파이프 7종, 외부 `lookups` 적재, `LANG_ALIASES` 및 영어 언어 모듈 `en` (`rules` 아크 + `ml-1` KB 벡터 실구현)
- `crates/spacy-ml`: 자체 경량 `thinc` 코어, `spacy.ml` 아키텍처, `parser_internals` 상태 전이 엔진, `TrainablePipe`·`Tok2Vec`+`Listener`·신경망 파이프 10종(총 21종 내장 팩토리), `set_pipeline_ops`/`set_pipeline_ops_with`·`connect_tok2vec_listeners_with`·`SpanSuggester::Registered`, 5단계 `default_models_dir()` 연동 `spacy::load`, 및 7계층 학습·임계치·위성 호환 최소 헬퍼 (`ml-2`~`ml-4`, `training-2`, `training-4`, `sat-experimental-1`)
- `crates/spacy-training`: 7계층 확장 트레이트 5종(`TokenizerScoringExt` `DocTokenizer + ?Sized` 일반화 포함) 및 `TrainingDispatchRegistry`(`register_trainable_pipe`·`with_pipeline_averages_with_dispatch` 포함), `spacy-alignments` 하위 호환 재노출·`Example`·`iob_utils`·`Corpus`/`Augmenter`/배처, `Scorer`, `Schedule` 8종·`Optimizer` 3종(EMA), 8개 7계층 레지스트리 네임스페이스, 21종 전 파이프라인·`Tokenizer` 학습·평가 및 동적 오라클, `init_nlp`·`train`·`ConsoleLogger`·`pretrain` (`training-1`~`training-3`, `sat-bridge-1`, `sat-experimental-1`)
- `crates/spacy-displacy`: `spacy-core`와 `spacy-infra`에만 의존하는 경량 `wasm32` 친화적 시각화 렌더링 코어(`DepRenderer`, `EntRenderer`, `SpanRenderer`)와 `#[cfg(not(target_arch = "wasm32"))]` `std::net::TcpListener` 로컬 미리보기 서버 (`training-4`)
- `crates/spacy-cli` (`spacy-resf-cli` `v1.1.0`): `[[bin]] name = "spacy-resf"` 바이너리 및 테스트 가능한 `spacy_cli` (`run_cli_from_args`/`CliIo`) 엔진, 16종 CLI 서브커맨드(`init`, `convert`, `debug`, `find-threshold`, `info`, `train`, `pretrain`, `evaluate`, `assemble`, `apply`, `benchmark`, `package`, `download`), `download --community` 탐색·필터링·스트리밍 SHA-256 사전 검증·선택적 `community-segmenters` 피처, 및 외부 CLI·HTTP·아카이브 의존성 단독 격리 계층 (`training-4`, `pkg-docs-1`, `lang-archive-1`, `community-release-1`)
- `crates/spacy-udpipe`: `udpipe-resf = "1.0"`(`default-features = false`, MPL-2.0) 추론 엔진을 `UDPipeTokenizer`(`DocTokenizer`) 뒤로 격리하는 독립 배포 MIT 위성 어댑터 크레이트 (`sat-bridge-2`)
- `crates/spacy-stanza`: `stanza-resf = "1.0"`(`default-features = false`, Apache-2.0) CPU 추론 파이프라인을 `StanzaTokenizer`(`DocTokenizer`) 뒤로 격리하는 독립 배포 MIT 위성 어댑터 크레이트 (`sat-bridge-2`)
- `crates/spacy-layout`: `docling = "2.100"`(`default-features = false`, MIT; 선택적 `pdf = ["docling/pdf"]`) 문서 변환기를 비공개 불투명 `DoclingAdapter` 뒤로 격리하고 순수 Rust 레이아웃·표 데이터 모델과 `Vocab` `ExtensionRegistry` 확장·`SpacyLayout` 전처리기를 제공하는 독립 배포 MIT 위성 크레이트 (`sat-layout-1`)
- `crates/spacy-experimental`: 신규 외부 크레이트 0건과 `#![deny(unsafe_code)]` 아래 문자 토크나이저군 3종, `SpanFinder`, `@misc` 후보 스팬 생성기 7종, Biaffine 의존구문 파서(`ArcPredicter`·`ArcLabeler`·Chu-Liu-Edmonds MST), 상호참조 해결 2단 파이프라인(`CoreferenceResolver`·`SpanResolver`·`SpanCleaner`), `@scorers` 8종, 및 선택적 가속 피처(`cuda`, `apple-accelerate`) 전달을 제공하는 독립 배포 MIT 위성 크레이트 (`sat-experimental-1`, `sat-experimental-2`)
- `crates/spacy-transformers`: `candle-core`/`candle-nn 0.11`, `tokenizers 0.23` (`fancy-regex`), `safetensors 0.8` (`std`), 및 선택적 `hf-hub 0.4` (`ureq`)를 `#![deny(unsafe_code)]` 아래 내부 격리하여 5종 인코더 백본(`Bert`, `Roberta`, `Albert`, `XlmRoberta`, `Camembert`), 4종 서브워드 토크나이저·정렬·풀링·`Doc._.trf_data`, 상류 미세조정 컴포넌트(`Transformer`, `CuratedTransformer`)와 2단계 `TrfListenerChannel`, 양대 아키텍처군(`spacy-transformers`·`spacy-curated-transformers`), 및 추론 전용 경량 분류 파이프(`hf_text_pipe`, `hf_token_pipe`)를 제공하는 독립 배포 MIT 위성 크레이트 (`sat-transformers-1`, `sat-transformers-2`, `sat-transformers-3`)
- `crates/spacy-llm`: `minijinja 3.1` (`builtins`, `std_collections`, 전이 외부 의존성 0건)과 선택적 `rest` (`ureq`)·`hf` (`tokenizers`, `safetensors`) 피처를 `#![deny(unsafe_code)]` 아래 불투명 격리하여 16종 내장 `.jinja` 프롬프트 템플릿, `FileReader.v1`·`FewShotReader.v1`·정규화기, `BuiltinTaskCore`·`LabelledTaskCore`·`SpanTaskCore`·샤딩 엔진, 결정론적 `DocBin` 기반 `LlmCache`, 4모듈 `LlmBackend`(`mock`, `rest` 46종, `hf` 6종, `external`), `LLMWrapper`(`"llm"`), 전체 11종 표준 태스크군(`"llm_tasks"` 18종), 6종 명시적 `Vocab` 확장 및 `LlmDocExt`, `KnowledgeBase`·`ScorablePipe` 평가 연동, 및 원본 5종 네임스페이스 전수 레지스트리를 제공하는 독립 배포 MIT 위성 크레이트 (`sat-llm-1`, `sat-llm-2`)
- `crates/spacy-community-pipeline` (`spacy-resf-community-pipeline` `v1.0.0`): `default = []` 순수 MIT 기본 빌드 아래 13개 언어 14종 하이브리드 커뮤니티 파이프라인 메타데이터 레지스트리(`CommunityRegistry`, `RegistryFilter`, 내장 `bundled_registry.json`), 순수 안전 Rust FIPS 180-4 스트리밍 해셔(`Sha256Hasher`), 5단계 탐색 위임 커뮤니티 로더(`blank_community`, `load_community_model`, `load_community_model_with_options`), 및 선택적 `morpheme_segmentation v1.1.0` 규칙팩·분절기 브리지(`segmenter`, `bundled-dicts`, `lang-*`, `community-mirrored`, `community-cleanroom`, `all-community-languages`, `all-segmenter-languages`)를 `#![deny(unsafe_code)]`와 `SpacyError` 뒤로 격리 제공하는 독립 배포 MIT 위성 크레이트 (`lang-archive-1`, `lang-archive-2`, `community-release-1`)
- `crates/xtask`: 저장소 결정 원장(`docs/decisions/`)·`DD:` 표지 검증, 루트 `spacy-resf` 본체 의존성 트리 격리 검사(`check-isolation`, `spacy-resf*` 본체 10종 화이트리스트 및 외부 17종 블랙리스트), 및 통합 6단계 품질 게이트(`cargo xtask ci`) 전담 비배포 순수 Rust 도구 (`DQ-6`, `DQ-237`, `DQ-239`, `DQ-286`, `DQ-319`, `DQ-358`, `DQ-374`)

### 19개 멤버 패키지명 · `[lib] name` · `[workspace.lints]` · `docs.rs` 이식 피처 매핑 (`DQ-356`~`DQ-360`, `DQ-364`, `DQ-366`, `DQ-367`, `DQ-370`, `DQ-371`, `DQ-383`, `DQ-384`, `DQ-388`)

루트 `Cargo.toml`은 `[workspace.lints.rust]`(`unsafe_code = "deny"`, `missing_docs = "deny"`, `deprecated = "deny"`, `future_incompatible = { level = "deny", priority = -1 }`, `unused_must_use = "deny"`), `[workspace.lints.clippy]`(`all = { level = "warn", priority = -1 }`), `[workspace.lints.rustdoc]`(`broken_intra_doc_links = "deny"`)를 단일 선언하여 18개 배포 크레이트(`[lints] workspace = true`)에 일괄 상속합니다(`crates/xtask` 비배포 제외). 모든 배포 크레이트는 `readme = "README.md"`와 명시적 `include` 화이트리스트를 선언하며, 루트 `spacy-resf`와 독립 배포 위성 7종은 루트 MIT `LICENSE` 전문을 아카이브에 동봉(`"/LICENSE"`)하고 본체 하위 9종과 `crates/spacy-cli`는 형제 저장소(`../udpipe`, `../stanza`) 선례에 맞추어 `license.workspace = true` SPDX 선언을 유지합니다(`DQ-370`, `DQ-371`).

| 디렉터리 경로 | `[package] name` (`crates.io` 버전) | `[lib] name` / `[[bin]]` | `[package.metadata.docs.rs]` `features` | `include` 화이트리스트 |
|---|---|---|---|---|
| `.` | `spacy-resf` (`1.0.0`) | `spacy` | `[]` | `["/Cargo.toml", "/LICENSE", "/README.md", "/examples/**", "/src/**"]` |
| `crates/spacy-infra` | `spacy-resf-infra` (`1.0.0`) | `spacy_infra` | 생략 (피처 없음) | `["/Cargo.toml", "/README.md", "/src/**"]` |
| `crates/spacy-tensor` | `spacy-resf-tensor` (`1.0.0`) | `spacy_tensor` | `[]` | `["/Cargo.toml", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-alignments` | `spacy-resf-alignments` (`1.0.0`) | `spacy_alignments` | 생략 (피처 없음) | `["/Cargo.toml", "/README.md", "/src/**"]` |
| `crates/spacy-core` | `spacy-resf-core` (`1.0.0`) | `spacy_core` | 생략 (피처 없음) | `["/Cargo.toml", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-language` | `spacy-resf-language` (`1.0.0`) | `spacy_language` | 생략 (피처 없음) | `["/Cargo.toml", "/README.md", "/src/**"]` |
| `crates/spacy-rules` | `spacy-resf-rules` (`1.0.0`) | `spacy_rules` | 생략 (피처 없음) | `["/Cargo.toml", "/README.md", "/src/**"]` |
| `crates/spacy-ml` | `spacy-resf-ml` (`1.0.0`) | `spacy_ml` | `[]` | `["/Cargo.toml", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-training` | `spacy-resf-training` (`1.0.0`) | `spacy_training` | `[]` | `["/Cargo.toml", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-displacy` | `spacy-resf-displacy` (`1.0.0`) | `spacy_displacy` | 생략 (피처 없음) | `["/Cargo.toml", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-cli` | `spacy-resf-cli` (`1.1.0`) | `spacy_cli` / bin `spacy-resf` | `[]` | `["/Cargo.toml", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-udpipe` | `spacy-resf-udpipe` (`1.0.0`) | `spacy_udpipe` | 생략 (피처 없음) | `["/Cargo.toml", "/LICENSE", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-stanza` | `spacy-resf-stanza` (`1.0.0`) | `spacy_stanza` | 생략 (피처 없음) | `["/Cargo.toml", "/LICENSE", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-layout` | `spacy-resf-layout` (`1.0.0`) | `spacy_layout` | `[]` (`pdf` 비이식 제외) | `["/Cargo.toml", "/LICENSE", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-experimental` | `spacy-resf-experimental` (`1.0.0`) | `spacy_experimental` | `[]` | `["/Cargo.toml", "/LICENSE", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-transformers` | `spacy-resf-transformers` (`1.0.0`) | `spacy_transformers` | `["hub"]` | `["/Cargo.toml", "/LICENSE", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-llm` | `spacy-resf-llm` (`1.0.0`) | `spacy_llm` | `["rest", "hf"]` | `["/Cargo.toml", "/LICENSE", "/README.md", "/src/**", "/tests/**"]` |
| `crates/spacy-community-pipeline` | `spacy-resf-community-pipeline` (`1.0.0`) | `spacy_community_pipeline` | `[]` (`default = []` 순수 MIT) | `["/Cargo.toml", "/LICENSE", "/README.md", "/src/**", "/tests/**"]` (`community-models/recipes/` 제외) |
| `crates/xtask` | `xtask` (`publish = false`) | 바이너리 전용 | 해당 없음 | 비배포 (`README.md` 미생성) |

### 단방향 계층 및 위성 격리 의존성 다이어그램

```mermaid
flowchart TD
    cli["crates/spacy-cli (spacy-resf-cli · bin spacy-resf 16종 · clap/ureq/tar/zip 단독 격리 · 선택적 community-segmenters)"]
    spacy["spacy-resf (lib spacy 최상위 파사드 · 순수 MIT 본체 10종 격리)"]
    training["crates/spacy-training (7계층 학습 · 평가 · 동적 오라클 · init_nlp · train · pretrain)"]
    displacy["crates/spacy-displacy (경량 displaCy SVG/HTML 렌더러 · 선택적 로컬 serve)"]
    ml["crates/spacy-ml (thinc 코어 · 신경망 모델 · 상태 전이 · 21종 팩토리 · 5단계 spacy::load)"]
    rules["crates/spacy-rules (5계층 매처·KB 및 6계층 비신경망 규칙 파이프 · en)"]
    language["crates/spacy-language (4계층 언어 기본값 · DocTokenizer · Language 오케스트레이터)"]
    core["crates/spacy-core (1~3계층 도메인 · Vocab · Vectors · Doc · DocBin)"]
    alignments["crates/spacy-alignments (독립 경량 공용 양방향 토큰 정렬)"]
    tensor["crates/spacy-tensor (텐서 · O-4 msgpack_numpy/.npy · Ops/CpuOps · 선택적 CUDA/Apple)"]
    infra["crates/spacy-infra (기반 6개 모듈: error · hash · map · serde · registry · config)"]
    udpipe["crates/spacy-udpipe (독립 MIT 위성 · udpipe-resf 1.0 추론 피처 격리)"]
    stanza["crates/spacy-stanza (독립 MIT 위성 · stanza-resf 1.0 CPU 피처 격리)"]
    layout["crates/spacy-layout (독립 MIT 위성 · docling 2.100 선언적 기본 + 선택적 pdf 피처 격리)"]
    experimental["crates/spacy-experimental (독립 MIT 위성 · 실험 파이프 8종 · 신규 외부 크레이트 0건 · cuda/apple-accelerate 전달)"]
    transformers["crates/spacy-transformers (독립 MIT 위성 · candle 0.11/tokenizers/safetensors 격리 · 5종 인코더 · 4종 팩토리 · 비상충 피처)"]
    llm["crates/spacy-llm (독립 MIT 위성 · minijinja 3.1 + 선택적 rest/hf 격리 · LLMWrapper · 11종 태스크군 · 16종 .jinja · 5종 네임스페이스)"]
    community["crates/spacy-community-pipeline (독립 MIT 위성 · default=[] 순수 MIT · 선택적 morpheme_segmentation 1.1 격리 · registry/SHA-256/loader)"]
    xtask["crates/xtask (원장 검증 · check-isolation 17종 차단 · 6단계 CI 실행기)"]
    future["후속 확장 경계: 2차 트랜스포머 커뮤니티 모델(O-5) · 제외 언어군(O-6)"]

    cli --> spacy
    cli --> displacy
    cli --> community
    spacy --> training
    spacy --> displacy
    spacy --> ml
    spacy --> rules
    spacy --> language
    spacy --> core
    spacy --> alignments
    spacy --> tensor
    spacy --> infra
    training --> ml
    training --> rules
    training --> language
    training --> core
    training --> alignments
    training --> tensor
    training --> infra
    displacy --> core
    displacy --> infra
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
    alignments --> tensor
    alignments --> infra
    tensor --> infra
    udpipe --> rules
    udpipe --> language
    udpipe --> core
    udpipe --> infra
    stanza --> rules
    stanza --> language
    stanza --> core
    stanza --> infra
    layout --> language
    layout --> core
    layout --> infra
    experimental --> training
    experimental --> ml
    experimental --> rules
    experimental --> language
    experimental --> core
    experimental --> tensor
    experimental --> infra
    transformers --> training
    transformers --> ml
    transformers --> language
    transformers --> core
    transformers --> alignments
    transformers --> tensor
    transformers --> infra
    llm --> training
    llm --> ml
    llm --> rules
    llm --> language
    llm --> core
    llm --> infra
    community --> ml
    community --> rules
    community --> language
    community --> infra
    future -. "단방향 위성 확장" .-> transformers
    xtask -. "원장 · DD: 표지 · check-isolation 검증" .-> spacy
```

### 계층 경계, 안전성 규율, 및 승인 외부 의존성 통제 (`DQ-3`, `DQ-58`, `DQ-112`, `DQ-160`, `DQ-161`, `DQ-163`, `DQ-216`, `DQ-219`, `DQ-225`, `DQ-234`, `DQ-236`, `DQ-237`, `DQ-240`, `DQ-244`, `DQ-250`, `DQ-261`, `DQ-280`, `DQ-283`, `DQ-286`, `DQ-314`, `DQ-317`, `DQ-318`, `DQ-319`, `DQ-342`, `DQ-345`, `DQ-347`, `DQ-351`, `DQ-371`~`DQ-374`, `DQ-378`)

1. **단방향 본체 계층 및 `위성 -> 본체` 단방향 격리**: 본체 라이브러리 10종은 `spacy -> (spacy-training, spacy-displacy) -> spacy-ml -> spacy-rules -> spacy-language -> spacy-core -> spacy-tensor -> spacy-infra`와 독립 경량 공용 경로 `spacy-alignments -> spacy-tensor -> spacy-infra`의 단방향 의존성만 허용하며, `spacy-cli`는 `(spacy, spacy-displacy, spacy-community-pipeline[default = [] 순수 MIT; 선택적 community-segmenters])`만 단방향으로 소비합니다. 독립 배포 위성 크레이트 7종(`crates/spacy-udpipe`, `crates/spacy-stanza`, `crates/spacy-layout`, `crates/spacy-experimental`, `crates/spacy-transformers`, `crates/spacy-llm`, `crates/spacy-community-pipeline`)은 오직 본체 라이브러리(`spacy-udpipe`/`spacy-stanza`는 `spacy-rules`·`spacy-language`·`spacy-core`·`spacy-infra` 4종, `spacy-layout`은 `spacy-language`·`spacy-core`·`spacy-infra` 3종, `spacy-experimental`은 `spacy-training`·`spacy-ml`·`spacy-rules`·`spacy-language`·`spacy-core`·`spacy-tensor`·`spacy-infra` 7종 및 `[dev-dependencies]` `spacy-displacy`, `spacy-transformers`는 `spacy-training`·`spacy-ml`·`spacy-language`·`spacy-core`·`spacy-alignments`·`spacy-tensor`·`spacy-infra` 7종 및 `[dev-dependencies]` `spacy-displacy`, `spacy-llm`은 `spacy-training`·`spacy-ml`·`spacy-rules`·`spacy-language`·`spacy-core`·`spacy-infra` 6종 및 `[dev-dependencies]` `spacy-displacy`, `spacy-community-pipeline`은 `spacy-ml`·`spacy-rules`·`spacy-language`·`spacy-infra` 4종 및 `[dev-dependencies]` `spacy-core`·`flate2`·`tar`·`ureq`)를 단방향으로만 소비하며, 루트 `spacy`와 본체 10종은 어떤 위성 크레이트에도 의존하지 않습니다(`DQ-236`, `DQ-240`, `DQ-244`, `DQ-250`, `DQ-261`, `DQ-283`, `DQ-317`, `DQ-342`, `DQ-371`). 이 경계는 `cargo xtask check-isolation`이 `cargo tree -p spacy-resf --prefix none --edges normal` 출력에서 본체 10종 화이트리스트(`spacy-resf`, `spacy-resf-{infra,tensor,alignments,core,language,rules,ml,training,displacy}`)와 외부 17종 블랙리스트(`udpipe-resf`, `stanza-resf`, `docling`, `candle-core`, `candle-nn`, `candle-transformers`, `tokenizers`, `safetensors`, `hf-hub`, `burn`, `ort`, `clap`, `ureq`, `tar`, `zip`, `minijinja`, `morpheme_segmentation`)를 매 CI 실행마다 기계적으로 증명합니다(`DQ-237`, `DQ-259`, `DQ-280`, `DQ-286`, `DQ-314`, `DQ-319`, `DQ-342`, `DQ-358`, `DQ-374`). 선택적 가속 피처(`cuda`, `apple-accelerate`) 역시 `spacy-cli -> spacy -> spacy-training -> spacy-ml -> spacy-tensor` 및 `spacy-experimental -> spacy-training -> spacy-ml -> spacy-tensor` 방향으로만 단방향 전달되며, `crates/spacy-alignments`, `crates/spacy-stanza`, `crates/spacy-layout`, `crates/spacy-llm`, `crates/spacy-community-pipeline`은 동명 가속 피처를 선언하지 않고 `crates/spacy-transformers`는 비상충 전용 피처명(`candle-cuda`, `candle-metal`, `candle-accelerate`)과 선택적 `hub`만 선언해 워크스페이스 공용 가속 체크(`--features cuda`, `--features apple-accelerate`)와 충돌하지 않습니다(`DQ-283`, `DQ-317`, `DQ-372`).
2. **안전성 및 국소 FFI 격리 경계 (`DQ-161`, `DQ-236`, `DQ-250`, `DQ-261`, `DQ-283`, `DQ-317`, `DQ-371`)**: 워크스페이스 19개 멤버의 모든 크레이트 루트(총 20개 루트 파일)는 `#![deny(unsafe_code)]`를 유지합니다. 기본 빌드(`default = []`)는 독립 위성 7종을 포함한 전 크레이트에서 프로덕션 `unsafe` 코드 0건의 순수 안전 Rust로 컴파일되고 실행됩니다. 선택적 하드웨어 가속 피처(`cuda` 또는 `apple-accelerate`)를 명시적으로 활성화한 경우에만 `crates/spacy-tensor/src/cuda.rs`와 `crates/spacy-tensor/src/apple.rs` 내부의 최소 FFI 호출 함수에 한해 국소 `#[allow(unsafe_code)]`와 사전 안전 가드 및 `// SAFETY:` 주석을 허용합니다.
3. **승인 외부 의존성 통제 및 백엔드·CLI·위성 격리 (`DQ-3`, `DQ-117`, `DQ-163`, `DQ-219`, `DQ-225`, `DQ-240`, `DQ-244`, `DQ-250`, `DQ-261`, `DQ-283`, `DQ-286`, `DQ-318`, `DQ-319`, `DQ-345`, `DQ-351`, `DQ-371`~`DQ-373`, `DQ-383`)**: 모든 외부 크레이트는 워크스페이스 루트 `[workspace.dependencies]` 한 곳에서만 `crates.io` 배포 버전으로 선언하며(로컬 상대 경로 의존 금지; `morpheme_segmentation v1.1.0`이 직접 참조하는 본체 4종만 루트 `[patch.crates-io]`로 단일화), 외부 크레이트의 타입과 에러는 공개 API 시그니처 밖으로 노출하지 않고 내부 래퍼와 `SpacyError` 뒤로 완전히 격리합니다. `Cargo.lock` 전체의 고유 외부 크레이트는 총 `486`종(`v1.0.0` 기준선 `485`종 + `morpheme_segmentation v1.1.0` 단독 `+1`종)이며, 루트 `spacy-resf` 본체 라이브러리는 기본 빌드에서 직접 외부 크레이트 9종·전이적 일반 외부 크레이트 81종(`cuda` 피처 활성 시 선택적 `cudarc` 포함)의 순수 MIT 호환 의존성 트리를 변함없이 유지합니다. `crates/spacy-experimental`은 신규 외부 크레이트를 단 1건도 추가하지 않고 `audit-cleanup-1`에서 미사용 프로덕션 `serde`를 제거한 뒤 기존 승인 `tracing`만 단독 재사용합니다(`DQ-345`, `DQ-351`). 프로덕션 의존성 기준으로 `clap`·`tar`·`zip`은 `crates/spacy-cli` 내부로만, `ureq`는 `crates/spacy-cli` 및 `crates/spacy-llm`(`rest` 피처) 내부로만(`flate2`·`tar`·`ureq`는 `crates/spacy-community-pipeline`의 `[dev-dependencies]` 스모크 검증에서도 재사용), `udpipe-resf`는 `crates/spacy-udpipe` 내부로만, `stanza-resf`는 `crates/spacy-stanza` 내부로만, `docling`은 `crates/spacy-layout` 내부로만, `candle-core`·`candle-nn`·`hf-hub`는 `crates/spacy-transformers` 내부로만, `tokenizers`·`safetensors`는 `crates/spacy-transformers` 및 `crates/spacy-llm`(`hf` 피처) 내부로만, `minijinja`는 `crates/spacy-llm` 내부로만, 그리고 `morpheme_segmentation`은 `crates/spacy-community-pipeline`의 선택 피처(`segmenter`, `lang-*`) 내부로만 격리 소비합니다.

| 외부 크레이트 | 사용 크레이트 및 활성화 조건 | 용도 및 격리 경계 | 관련 원장 항목 |
|---|---|---|---|
| `thiserror` | `spacy-infra` (상시) | `SpacyError` 통합 에러 열거형의 `Display` 및 `Error` 구현 | `DQ-7`, `DQ-8` |
| `serde` | `spacy-infra`, `spacy-tensor`, `spacy-core`, `spacy-language`, `spacy-rules`, `spacy-ml`, `spacy-training`, `spacy-displacy`, `spacy-cli`, `spacy-udpipe`, `spacy-stanza`, `spacy-layout`, `spacy-transformers`, `spacy-llm`, `spacy-community-pipeline` (상시; `spacy-experimental` 미사용 프로덕션 `serde` 제거) | 워크스페이스 전역 직렬화 트레이트(`Serialize`, `Deserialize`) | `DQ-15`, `DQ-25`, `DQ-85`, `DQ-112`, `DQ-216`, `DQ-240`, `DQ-244`, `DQ-250`, `DQ-283`, `DQ-317`, `DQ-345`, `DQ-351`, `DQ-375` |
| `serde_json` | `spacy-infra` (상시) | JSON·JSONL 직렬화 및 `.cfg` 리터럴 파싱(`SpacyError::Serialization`/`Config` 뒤로 격리) | `DQ-15`, `DQ-16`, `DQ-24` |
| `rmp-serde` | `spacy-infra`, `spacy-tensor` (상시) | MessagePack 직렬화 및 `msgpack_numpy` 바이너리 코덱(`SpacyError::Serialization` 뒤로 격리) | `DQ-15`, `DQ-16`, `DQ-115` |
| `serde-saphyr` | `spacy-infra` (상시) | YAML 직렬화(`SpacyError::Serialization` 뒤로 격리) | `DQ-15`, `DQ-16` |
| `flate2` | `spacy-infra`, `spacy-cli` (상시; `spacy-community-pipeline` `[dev-dependencies]`) | `.gz` 투명 압축·해제, `DocBin`용 `zlib`, 및 `spacy-cli` 결정론적 `.tar.gz` 압축·해제(내부 완전 격리) | `DQ-17`, `DQ-55`, `DQ-224`, `DQ-385` |
| `tracing` | `spacy-core`, `spacy-language`, `spacy-rules`, `spacy-ml`, `spacy-training`, `spacy-displacy`, `spacy-experimental`, `spacy-transformers`, `spacy-llm` (상시) | 내부 구조화 진단 이벤트(`[W###]` 경고, debug/trace) 파사드 전용(구독자 크레이트 미포함, 공개 시그니처 노출 0건) | `DQ-59`, `DQ-85`, `DQ-121`, `DQ-216`, `DQ-261`, `DQ-283`, `DQ-317`, `O-2` |
| `fancy-regex` | `spacy-language`, `spacy-rules` (상시) | lookbehind 및 `\UXXXXXXXX` 이스케이프 호환 토크나이저·매처 정규식 엔진(불투명 래퍼 뒤로 격리) | `DQ-63`, `DQ-70`, `DQ-85`, `DQ-87` |
| `faer` | `spacy-tensor` (상시, 최소 피처 `default-features = false, features = ["std"]`) | 순수 Rust SIMD 고속 CPU `gemm` 엔진(`CpuOps` 내부 완전 격리, 공개 시그니처 노출 0건) | `DQ-117`, `DQ-118` |
| `cudarc` | `spacy-tensor` (**선택적 `cuda` 피처 전용**, `default-features = false`, `dynamic-loading` + `fallback-latest`) | NVIDIA CUDA Driver 및 cuBLAS 동적 로딩 가속(`crates/spacy-tensor/src/cuda.rs` 내부 완전 격리, `nvcc` 미설치 환경 컴파일 지원) | `DQ-160`, `DQ-163`, `DQ-164` |
| `clap` | `spacy-cli` (**CLI 전용**, `4.6`, `features = ["derive"]`) | `spacy` CLI 16종 서브커맨드 인자 파싱 및 도움말 생성(`crates/spacy-cli` 내부 격리, 라이브러리 미포함) | `DQ-219`, `DQ-220` |
| `ureq` | `spacy-cli` (상시), `spacy-llm` (**선택적 `rest` 피처 전용**, `3.6`, `default-features = false, features = ["rustls", "gzip"]`; `spacy-community-pipeline` `[dev-dependencies]`) | `download` 및 LLM REST 백엔드용 순수 Rust TLS(`rustls`) 동기 HTTPS 클라이언트(비공개/불투명 `HttpTransport` 뒤로 격리, OpenSSL 0건) | `DQ-225`, `DQ-318`, `DQ-325`, `DQ-385` |
| `tar` | `spacy-cli` (**CLI 전용**, `0.4`, `default-features = false`; `spacy-community-pipeline` `[dev-dependencies]`) | `package` 결정론적 `.tar.gz` 생성 및 `download` `.tar.gz` Zip Slip 차단 해제(`archive.rs` 내부 격리) | `DQ-224`, `DQ-225`, `DQ-385` |
| `zip` | `spacy-cli` (**CLI 전용**, `2.6`, `default-features = false, features = ["deflate-flate2", "flate2"]`) | `download` `.whl` Zip 아카이브 보안 해제(`archive.rs` 내부 격리, 기존 `flate2` 재사용) | `DQ-225` |
| `udpipe-resf` | `spacy-udpipe` (**위성 전용**, `1.0`, `default-features = false`, MPL-2.0) | 순수 안전 Rust UDPipe 1/2 추론 엔진(`UDPipeTokenizer` 및 `SpacyError` 뒤로 완전 격리, `train`·`candle-core` 비활성화) | `DQ-240`, `DQ-241` |
| `stanza-resf` | `spacy-stanza` (**위성 전용**, `1.0`, `default-features = false`, Apache-2.0) | 순수 안전 Rust Stanza CPU 추론·리소스 엔진(`StanzaTokenizer` 및 `SpacyError` 뒤로 완전 격리, `cli`·`cuda`·`metal` 비활성화) | `DQ-244`, `DQ-245` |
| `docling` | `spacy-layout` (**위성 전용**, `2.100`, `default-features = false`, MIT; 선택적 `pdf` 피처 시 `docling-pdf` `MIT AND BSD-3-Clause`·`docling-onnx` MIT·`ort` 포함) | 문서 레이아웃·표 파싱 엔진(`DoclingAdapter` 및 `SpacyError` 뒤로 완전 격리, 기본 빌드 `ort`·`tokio` 유입 0건) | `DQ-250`, `DQ-251` |
| `candle-core` | `spacy-transformers` (**위성 전용**, `0.11`, `default-features = false`, `MIT OR Apache-2.0`) | 단일 트랜스포머 텐서·자동미분 백엔드(`TrfDevice`·`TrfTensor`·`TrfEvalParams`·`SpacyError` 뒤로 완전 격리, 공개 시그니처 노출 0건) | `DQ-283`, `DQ-284`, `DQ-286` |
| `candle-nn` | `spacy-transformers` (**위성 전용**, `0.11`, `default-features = false`, `MIT OR Apache-2.0`) | 학습용 `VarMap` 저장소 및 신경망 연산(`TrfVarStore` 및 인코더 내부 완전 격리) | `DQ-283`, `DQ-284`, `DQ-286` |
| `tokenizers` | `spacy-transformers` (상시), `spacy-llm` (**선택적 `hf` 피처 전용**, `0.23`, `default-features = false, features = ["fancy-regex"]`, `Apache-2.0`) | 서브워드 토크나이저 엔진(`SubwordTokenizer` 및 `HfTokenizerAdapter` 불투명 래퍼 뒤로 완전 격리, C/C++·Onig 비의존) | `DQ-283`, `DQ-287`, `DQ-286`, `DQ-330` |
| `safetensors` | `spacy-transformers` (상시), `spacy-llm` (**선택적 `hf` 피처 전용**, `0.8`, `default-features = false, features = ["std"]`, `Apache-2.0`) | 결정론적 안전한 체크포인트 직렬화·역직렬화 및 로컬 HF 디렉터리 검증(`rej:pickle-serialization` 준수, `.bin` pickle 차단) | `DQ-283`, `DQ-285`, `DQ-297`, `DQ-330` |
| `hf-hub` | `spacy-transformers` (**위성 선택적 `hub` 피처 전용**, `0.4`, `default-features = false, features = ["ureq"]`, `Apache-2.0`) | 선택적 Hugging Face Hub 동기 다운로드(`HfHubClient` 뒤로 완전 격리, OpenSSL 0건, 기본 빌드 미포함) | `DQ-283`, `DQ-285`, `DQ-286` |
| `minijinja` | `spacy-llm` (**위성 전용**, `3.1`, `default-features = false, features = ["builtins", "std_collections"]`, `Apache-2.0`) | 순수 안전 Rust Jinja2 프롬프트 템플릿 엔진(`PromptTemplate`·`TemplateEngine`·`SpacyError` 뒤로 완전 격리, 전이 외부 의존성 0건) | `DQ-318`, `DQ-319`, `DQ-321`, `DQ-330` |
| `morpheme_segmentation` | `spacy-community-pipeline` (**위성 선택적 `segmenter` / `lang-*` 피처 전용**, `1.1`, `default-features = false`, 코드 `Apache-2.0`; 선택적 `bundled-dicts` 활성 시 다중 오픈 데이터 라이선스 사전 내장) | 다국어 규칙팩(`RulePackLanguageSpec`) 및 형태소·접어·사전 그래프 분절기(`SegmenterTokenizer.v1`) 브리지(`LanguageRegistry`·`RegistryHub`·`SpacyError` 뒤로 완전 격리, `default = []` 기본 빌드 미포함) | `DQ-371`~`DQ-374`, `DQ-376`, `DQ-383` |

4. **최상위 파사드 최종 표면 (`DQ-4`, `DQ-124`, `DQ-140`, `DQ-157`, `DQ-172`, `DQ-186`, `DQ-200`, `DQ-214`, `DQ-227`, `DQ-238`)**: 외부 라이브러리 소비자는 루트 `spacy` 크레이트 하나만 의존하면 별도의 `spacy::prelude` 모듈 없이 본체 전 계층 공개 API를 일관된 경로로 사용할 수 있습니다. `src/lib.rs`는 `spacy_infra`(6개 모듈), `spacy_tensor`(`spacy::tensor` 및 핵심 텐서·가속 선택 함수), `spacy_alignments`(`pub mod alignments`), `spacy_core`(1~3계층 모듈), `spacy_language`(4계층 모듈과 `DocTokenizer`, `DocTokenizerFactory`), `spacy_rules`(`kb`, `lang`, `lookups`, `matcher`), `spacy_ml`(`thinc`, `ml`, `parser_internals`, `pipeline`, `util`[5단계 `default_models_dir()` 포함], `blank`, `from_config`, `load_from_disk`, `load`, `load_with_options`, `set_pipeline_ops`), `spacy_training`(`training`, `scorer`, `Alignment`·`Example`·`Corpus`·`Scorer`·`Schedule`·`Optimizer`·`GoldState`·`TrainingDispatchRegistry`·`LanguageTrainingExt`·자유 함수 6종·`init_nlp`·`train`·`pretrain`·`TrainingLogger`·`ConsoleLogger`), 그리고 `spacy_displacy`(`displacy` 모듈과 `DisplacyStyle`, `RenderOptions`, `ManualRenderData`, `DepRenderer`, `EntRenderer`, `SpanRenderer`, `render_doc`, `render_docs`, `render_span`, `render_manual`, `render_manual_json`, 및 `#[cfg(not(target_arch = "wasm32"))]` `ServeOptions`, `DisplacyServer`, `serve`, `serve_manual`)를 단일 표면으로 재노출합니다. 반면 독립 위성 크레이트 7종(`spacy-udpipe`, `spacy-stanza`, `spacy-layout`, `spacy-experimental`, `spacy-transformers`, `spacy-llm`, `spacy-community-pipeline`)은 순수 MIT 본체 의존성 트리 격리를 유지하기 위해 루트 `spacy`에 재노출하지 않고 독립 크레이트로 직접 소비합니다(`DQ-236`, `DQ-237`, `DQ-250`, `DQ-261`, `DQ-283`, `DQ-314`, `DQ-317`, `DQ-342`, `DQ-371`).

---

## 2. Explosion 원본 생태계와 Rust 대체 매핑

아래 표는 spaCy 본체 6개 아크(`infra`, `core`, `language`, `rules`, `ml`, `training`)에서 구현을 완료한 Rust 대체 매핑, 의도적으로 기각한 항목 3종, 그리고 향후 검토 가능한 위성 확장 영역을 정리합니다.

| 원본 생태계 대상 | 분류 | Rust 대체 거처 및 전략 | 관련 원장 항목 |
|---|---|---|---|
| `cymem` | `infra` 완료 (`O-3` 닫힘) | 별도 메모리 풀이나 외부 아레나 할당기를 두지 않고 `Vec`, `Box`, `Arc` 기반의 Rust 표준 소유권 모델을 사용합니다. `core-2`와 `ml-3` 릴리스 벤치마크 실측으로 `O-3`을 공식 종결했습니다. | `DQ-9`, `DQ-56`, `DQ-145`, `O-3` |
| `murmurhash` | `infra` 완료 | `spacy_infra::hash`에 MurmurHash2 64A, MurmurHash3 32/128비트, `SPACY_STRING_HASH_SEED`를 순수 안전 Rust로 구현합니다. | `DQ-10`, `DQ-11` |
| `preshed` | `infra` 완료 | `spacy_infra::map`에 `PreshMap<V>`, `PreshCounter`, `BloomFilter`를 순수 안전 Rust로 구현합니다. | `DQ-12`, `DQ-13`, `DQ-14`, `DQ-19` |
| `srsly` + `msgpack_numpy` + `.npy` | `infra` · `core` · `ml-1` 완료 (`O-4` 닫힘) | `spacy_infra::serde`의 JSON·JSONL·MessagePack·YAML·`.gz`·`zlib`에 더해, `spacy_tensor::msgpack_numpy`와 순수 Rust `spacy_tensor::npy`로 `O-4`를 소비 종결했습니다. | `DQ-15`~`DQ-17`, `DQ-55`, `DQ-115`, `DQ-116`, `O-4` |
| `catalogue` | `infra` 완료 | `spacy_infra::registry`에 강타입 `Registry<T>`와 동적 팩토리 허브 `RegistryHub`를 표준 `BTreeMap` 기반으로 구현합니다. | `DQ-21`~`DQ-23` |
| `confection` | `infra` 완료 | `spacy_infra::config`에 순수 Rust `.cfg` 파서·직렬화기, 변수 보간, 재귀 병합, 오버라이드, 상향식 `@` 블록 해석을 구현합니다. | `DQ-24`~`DQ-27` |
| `blis` · `cupy` · `thinc-apple-ops` | `ml-1` · `ml-4` 완료 | `crates/spacy-tensor`의 객체 안전 `Ops: Send + Sync` 뒤로 순수 Rust `faer` 기반 `CpuOps`, 선택적 `cudarc`/cuBLAS 기반 `CudaOps`, 및 macOS `Accelerate.framework` 직접 CBLAS 링크 기반 `AppleOps`를 격리합니다. | `DQ-117`, `DQ-118`, `DQ-160`~`DQ-170` |
| `thinc` 코어, 레이어·조합기, 손실, 옵티마이저·스케줄러 | `ml-2` · `ml-3` · `training-1` · `training-2` 완료 | `crates/spacy-ml/src/thinc/`에 `Model`·`LayerOp`·`Backprop`·원본 4키 BFS MessagePack·`gradcheck`·레이어·조합기를, `crates/spacy-training/src/`에 `Schedule` 8종, `Optimizer`(`Adam`/`SGD`/`RAdam`, EMA), 및 `thinc/loss.py` 손실·기울기 수식을 순수 안전 Rust로 구현합니다. | `DQ-127`~`DQ-131`, `DQ-147`, `DQ-184`, `DQ-185`, `DQ-192` |
| `spacy` 1~3계층 (`Vocab`, `Vectors`, `Doc`, `DocBin`) | `core` · `ml-1` 완료 | `crates/spacy-core`에 원본 정수 ID·비트플래그 호환 도메인 타입, 락 분리 `StringStore`·`Morphology`·`Vocab`, `Vectors`(`Default`/`Floret`/`.npy`), `Doc`·`Token`·`Span` 텐서·벡터·유사도, `Retokenizer`, `Underscore`, 및 텐서 포함 `DocBin`을 구현합니다. | `DQ-28`~`DQ-56`, `DQ-120`, `DQ-121` |
| `spacy` 4계층 (`defaults`, `Tokenizer`, `pipe_analysis`, `Language`, `from_config`) | `language` · `ml-1` · `ml-2` 완료 | `crates/spacy-language`에 `tracing` 진단 파사드, `LanguageDefaults`·`xx`, `fancy-regex` 2단계 `Tokenizer`, 순수 `pipe_analysis`, `Pipe`·`FactoryRegistry`·`FactoryContext::registry_hub`, `[nlp.vectors]`, `std::thread::scope` 병렬 `Language`, 및 `exclude` 직렬화를 구현합니다. | `DQ-58`~`DQ-84`, `DQ-122`, `DQ-126`, `O-2` |
| `spacy` 5~6계층 규칙 (`Matcher`, `PhraseMatcher`, `DependencyMatcher`, `KnowledgeBase`, 규칙 파이프 7종, `en`) | `rules` · `ml-1` 완료 | `crates/spacy-rules`에 규칙 매처 3종, `Floats2d` 엔티티 벡터가 결합된 `InMemoryLookupKB`, 비신경망 규칙 파이프 7종, 외부 `lookups` 적재, `LANG_ALIASES`(73/94), 및 영어 언어 모듈 `en`을 구현합니다. | `DQ-85`~`DQ-110`, `DQ-123` |
| `spacy` 6계층 신경망 (`spacy.ml`, 상태 전이 엔진, 신경망 파이프 10종, 5단계 `spacy::load`, `prefer_gpu`~`set_pipeline_ops`) | `ml-2` · `ml-3` · `ml-4` · `training-2` · `training-4` 완료 | `crates/spacy-ml`에 `spacy.ml` 아키텍처, `parser_internals`, `TrainablePipe`·`Tok2Vec`+`Listener`, 신경망 파이프 10종(총 21종 내장 팩토리), 5단계 `default_models_dir()` 연동 `spacy::load`, `set_pipeline_ops`, 및 학습·임계치 최소 헬퍼를 구현합니다. | `DQ-132`~`DQ-159`, `DQ-169`~`DQ-173`, `DQ-190`, `DQ-226` |
| `spacy` 7계층 학습·평가·루프·사전학습 (`Alignment`, `Example`, `Corpus`, `Scorer`, 전 컴포넌트 학습, `init_nlp`, `train`, `ConsoleLogger`, `pretrain`) | `training-1` · `training-2` · `training-3` 완료 | `crates/spacy-training`에 확장 트레이트 5종 및 `TrainingDispatchRegistry`, 데이터·정렬·코퍼스·배처·`Scorer`, 8개 레지스트리 네임스페이스, 21종 전 컴포넌트·`Tokenizer` 학습·평가 및 동적 오라클, `init_nlp`·`train`·`ConsoleLogger`·`pretrain`을 구현합니다. | `DQ-175`~`DQ-215` |
| `spacy.displacy` (`render`, `serve`) | `training-4` 완료 | `crates/spacy-displacy`에 `wasm32` 친화적 순수 렌더링 코어(`DepRenderer`, `EntRenderer`, `SpanRenderer`)와 `#[cfg(not(target_arch = "wasm32"))]` `std::net::TcpListener` 기반 `serve`/`DisplacyServer`를 구현합니다. | `DQ-216`~`DQ-218`, `DQ-227` |
| `spacy.cli` (`spacy` 16종 서브커맨드, `package`, `download`) | `training-4` · `pkg-docs-1` 완료 | `crates/spacy-cli`(`spacy-resf-cli`)에 `clap 4.6`, `ureq 3.6`, `tar 0.4`, `zip 2.6`을 단독 격리한 순수 Rust `spacy-resf` 바이너리와 16종 서브커맨드(`init`, `convert`, `debug`, `find-threshold`, `info`, `train`, `pretrain`, `evaluate`, `assemble`, `apply`, `benchmark`, `package`, `download`)를 구현합니다. | `DQ-219`~`DQ-228`, `DQ-357` |
| `spacy-alignments` | `sat-bridge-1` 완료 | `crates/spacy-alignments`로 순수 안전 Rust 양방향 토큰 정렬(`get_alignments`, `get_alignments_strict`, `Alignment`)을 독립 경량 크레이트로 분리하고 `spacy-training::alignment` 및 `spacy::alignments`로 재노출합니다. | `DQ-234`, `DQ-235`, `DQ-238` |
| `TakeLab/spacy-udpipe` | `sat-bridge-2` 완료 | `crates/spacy-udpipe`에 `udpipe-resf = "1.0"`(추론 전용 피처, MPL-2.0)을 `UDPipeTokenizer`(`DocTokenizer`) 뒤로 격리한 독립 MIT 위성 어댑터를 구현합니다. | `DQ-240`~`DQ-243`, `DQ-248` |
| `explosion/spacy-stanza` | `sat-bridge-2` 완료 | `crates/spacy-stanza`에 `stanza-resf = "1.0"`(CPU 전용 피처, Apache-2.0)을 `StanzaTokenizer`(`DocTokenizer`) 뒤로 격리한 독립 MIT 위성 어댑터를 구현합니다. | `DQ-244`~`DQ-248` |
| `explosion/spacy-layout` | `sat-layout-1` 완료 | `crates/spacy-layout`에 `docling = "2.100"`(`default-features = false`, 선택적 `pdf = ["docling/pdf"]`)을 불투명 `DoclingAdapter` 뒤로 격리하고 순수 Rust 레이아웃·표 데이터 모델 6종, `Vocab` `ExtensionRegistry` 확장(저장 4종·계산 3종), 강타입 트레이트 2종, 및 `SpacyLayout` 전처리기를 구현합니다. | `DQ-250`~`DQ-260` |
| `explosion/spacy-experimental` | `sat-experimental-1` · `sat-experimental-2` 완료 | `crates/spacy-experimental`에 신규 외부 크레이트 0건의 순수 안전 Rust로 8종 팩토리(문자 토크나이저군 3종, `SpanFinder`, Biaffine 파서 `ArcPredicter`·`ArcLabeler`·MST, 상호참조 2단 파이프라인 `CoreferenceResolver`·`SpanResolver`·`SpanCleaner`), 5종 아키텍처, 7종 `@layers`, 7종 `@misc` suggester, 및 8종 `@scorers`를 구현합니다. | `DQ-261`~`DQ-281` |
| `explosion/spacy-transformers` · `spacy-curated-transformers` · `curated-transformers` (인코더) · `curated-tokenizers` · `spacy-huggingface-pipelines` | `sat-transformers-1` ~ `sat-transformers-3` 완료 | `crates/spacy-transformers`에 `candle-core`/`candle-nn 0.11`, `tokenizers 0.23`, `safetensors 0.8`, 선택적 `hf-hub 0.4`를 내부 격리하여 5종 인코더 백본(`Bert`, `Roberta`, `Albert`, `XlmRoberta`, `Camembert`), 4종 서브워드 토크나이저(순수 Rust `.model` 판독기 포함), 5종 `SpanGetter`, `spacy-alignments` 정렬·`Doc._.trf_data`·풀링 4종/`ScalarWeight`, 상류 미세조정 컴포넌트(`Transformer`·`CuratedTransformer`·`TrfListenerChannel`), 양대 아키텍처군 및 보조 레지스트리, 추론 전용 `hf_text_pipe`·`hf_token_pipe`, 및 3종 명시적 등록을 구현합니다. | `DQ-283`~`DQ-315` |
| `explosion/spacy-llm` (v0.7.4, MIT) | `sat-llm-1` · `sat-llm-2` 완료 | `crates/spacy-llm`에 `minijinja 3.1`과 선택적 `ureq`(`rest`)·`tokenizers`/`safetensors`(`hf`)를 불투명 격리하여 핵심 프로토콜, 16종 내장 `.jinja` 템플릿, `FileReader.v1`·`FewShotReader.v1`·정규화기, `BuiltinTaskCore`·`LabelledTaskCore`·`SpanTaskCore`·샤딩, 결정론적 `LlmCache`, 4모듈 백엔드(`mock`, `rest` 46종, `hf` 6종, `external`), `LLMWrapper`(`"llm"`), 전체 11종 표준 태스크군(`"llm_tasks"` 18종), 6종 명시적 `Vocab` 확장 및 `LlmDocExt`, `KnowledgeBase`·`ScorablePipe` 평가 연동, 및 원본 5종 네임스페이스 전수 레지스트리를 구현합니다. | `DQ-317`~`DQ-344` |
| 커뮤니티 다국어 파이프라인 생태계(13개 언어 14종 CPU 아카이브) + `morpheme_segmentation 1.1` | `lang-archive-1` · `lang-archive-2` 완료 | `crates/spacy-community-pipeline`에 순수 MIT 메타데이터 인덱스(`community-models/registry.json`), 순수 안전 Rust FIPS 180-4 SHA-256 검증기, 5단계 탐색 위임 로더, 및 선택적 `morpheme_segmentation v1.1.0` 규칙팩·형태소/사전 분절기 브리지(`LanguageRegistry`·`RegistryHub` 명시적 주입)를 구현하고, `community-models/recipes/` 클린룸 재현 레시피와 `community-models-v1` 불변 Release 에셋 14종을 호스팅합니다. | `DQ-371`~`DQ-386` |
| Python `pickle` | 기각 | 임의 바이트코드 실행에 따른 보안 위험과 Rust 런타임 부적합성 때문에 지원을 기각합니다. | `rej:pickle-serialization` |
| `catalogue` `entry_points` | 기각 | 외부 패키지 런타임 자동 스캔은 정적 링크 중심의 Rust 크레이트 구조와 맞지 않으므로 기각합니다. | `rej:catalogue-entry-points` |
| 리플렉션 기반 `fill_config` | 기각 | Rust는 런타임 함수 시그니처 리플렉션을 지원하지 않으므로 `Default + Serialize` 구조체, `LanguageDefaults`, `FactoryMeta::default_config`, `Config::merge` 조합과 `init fill-config` 정적 병합으로 대체합니다. | `rej:reflection-fill-config`, `DQ-221` |
| `weasel`, `spacy-loggers`, `wasabi` | 본체 범위 밖 | 별도 워크플로·외부 로거 생태계·터미널 장식 패키지는 본체 범위에서 제외하고 표준 `ConsoleLogger` 및 `CliIo`로 대체합니다. | `DQ-208`, `DQ-219` |
| 나머지 다국어 규칙팩(`LANG_ALIASES`), 2차 트랜스포머 커뮤니티 모델(`he`, `_trf`), 및 제외 언어군(`lv`, `grc`, `bn`) | 향후 확장 경계 (`O-5` · `O-6` 살아 있음) | 본체 순수 MIT 격리를 유지한 채 2차 트랜스포머 커뮤니티 모델의 `safetensors` 무손실 변환·`spacy-resf-transformers` 패리티(`O-5`)와 `lv`·`grc`·`bn` 코퍼스/분절기 선결 조건 충족 시(`O-6`) 독립 위성 경로로 확장합니다. | `DQ-108`, `DQ-109`, `DQ-371`, `O-5`, `O-6` |

---

## 3. `spacy-infra` 6개 모듈 경계와 공개 계약

`crates/spacy-infra`는 `#![deny(unsafe_code)]` 아래 다음 6개 공개 모듈로 구성되며, 외부 크레이트 타입과 에러를 공개 시그니처 밖으로 노출하지 않습니다(`DQ-3`, `DQ-7`).

### 3-1. `spacy_infra::error` (`DQ-7`, `DQ-8`, `DQ-20`, `DQ-29`, `DQ-113`, `O-1`)

- **책임**: 워크스페이스 전역에서 공유하는 통합 에러 열거형 `SpacyError`와 결과 별칭 `pub type Result<T> = std::result::Result<T, SpacyError>`를 제공합니다.
- **공개 계약**: `#[non_exhaustive]` 열거형으로서 `Io(std::io::Error)`, `Serialization { format, message }`, `InvalidInput(String)`, `UnknownVocabulary { vocabulary, value }`, `Unimplemented { deferred_id }`, `Internal(String)`, `Registry(String)`, `Config(String)`, `Domain { code: &'static str, message: String }`, 그리고 `Tensor(String)`(`DQ-113`)의 10개 변형을 유지합니다. `SpacyError::domain(code, message)`와 `SpacyError::code(&self) -> Option<&'static str>`로 Python spaCy 도메인 에러 코드(`E001`~`E1050`)를 `[<code>] <message>` 형식으로 보고합니다(`O-1` 소비 종료).
- **격리 및 출력 규약**: 표준 라이브러리의 `std::io::Error`를 제외한 모든 외부 크레이트 에러는 내부에서 문자열 메시지로 변환해 격리하며, `Display` 출력과 CLI `stderr` 출력에는 내부 원장 표지(`DD:`)를 포함하지 않습니다.

### 3-2. `spacy_infra::hash` (`DQ-10`, `DQ-11`)

- **책임**: 외부 C++ 빌드나 `unsafe` 코드 없이 리틀 엔디언 바이트 디코딩으로 `hash32`, `hash64`, `hash128`, `hash_string`, `SPACY_STRING_HASH_SEED`를 제공합니다.
- **호환성 기준**: Explosion 원본 `murmurhash` 구현 및 `spacy/strings.pyx`의 시드(`1`)와 대조한 골든 테스트 벡터로 비트 단위 완전 일치를 검증합니다.

### 3-3. `spacy_infra::map` (`DQ-12`, `DQ-13`, `DQ-14`, `DQ-19`)

- **책임**: 사전 해싱된 `u64` 키를 재해싱 없이 결정론적으로 조회하는 `PreshMap<V>`(자체 `IdentityHasher` 및 `BuildIdentityHasher` 결합), 빈도 누적용 `PreshCounter`, 그리고 근사 집합 검사용 `BloomFilter`를 제공합니다.
- **설계 세칙**: 세 구조체 모두 내부 락 없이 `&mut self` 외부 가변성과 자동 `Send + Sync` 경계를 유지합니다(`DQ-14`). `BloomFilter`는 `Vec<u64>` 전체 64비트와 생성 시드 기반의 Kirsch-Mitzenmacher 이중 해싱을 사용합니다(`DQ-19`).

### 3-4. `spacy_infra::serde` (`DQ-15`, `DQ-16`, `DQ-17`, `DQ-55`, `DQ-350`, `DQ-351`)

- **책임**: JSON, JSONL, MessagePack, YAML의 메모리 직렬화·역직렬화(`*_dumps`, `*_loads`), 파일 입출력(`read_*`, `write_*`), 그리고 원시 바이트열용 `zlib_compress`, `zlib_decompress`, 및 출력 상한 지정 해제 함수 `zlib_decompress_with_limit(data: &[u8], max_bytes: usize) -> Result<Vec<u8>>` 보조 함수를 제공합니다.
- **스트리밍 및 압축 계약**: `read_jsonl`은 `BufReader` 기반의 지연 스트리밍 `Iterator<Item = Result<T>>`를 반환합니다. JSON, JSONL, MessagePack 파일 입출력은 `.gz` 확장자에 대해 `flate2`로 투명하게 압축·해제합니다(`DQ-17`). `zlib_compress`와 `zlib_decompress`는 `flate2::Compression::default()`(레벨 6)를 사용해 `DocBin`에 zlib 스트림을 제공하며(`DQ-55`), `zlib_decompress_with_limit`는 `Read::take((max_bytes as u64).saturating_add(1))` 스트리밍 상한 검사로 악성 압축 폭탄의 무제한 메모리 할당을 차단하고 상한 초과 시 `SpacyError::Serialization`을 반환합니다(`DQ-350`, `DQ-351`).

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
- **제로카피 호스트 접근과 숨은 복사 금지**: `Array1d`~`Array4d`는 `device(&self) -> DeviceId`와 `is_host(&self) -> bool` 조회를 제공합니다. `as_slice(&self) -> Result<&[T]>`, `as_mut_slice(&mut self) -> Result<&mut [T]>`, `into_vec(self) -> Result<Vec<T>>`는 호스트 상주 텐서에서 제로카피 슬라이스·벡터를 반환하고, CUDA 디바이스 상주 텐서에서는 숨은 Device-to-Host 복사나 패닉 없이 즉시 `SpacyError::Tensor`를 반환합니다.

### 4-2. `O-4` 소비 종료: `msgpack_numpy` 및 순수 안전 Rust `.npy` 코덱 (`DQ-115`, `DQ-116`, `O-4`)

- **`msgpack_numpy` (`DQ-115`)**: Python `srsly`/`msgpack_numpy`가 사용하는 바이너리 키 맵(`b"nd"`, `b"type"`, `b"kind"`, `b"shape"`, `b"data"`)을 그대로 인코딩·디코딩하여 원본 spaCy 모델 가중치, `Vectors`, `InMemoryLookupKB`, `Doc::tensor`, `DocBin` 텐서를 바이트 단위로 호환 적재합니다. `serde` 기반 컨테이너와 결합하는 `MsgpackNdArray` 직렬화 래퍼를 제공합니다(`DQ-126`).
- **순수 Rust `.npy` 코덱 (`DQ-116`)**: 외부 NumPy 크레이트 없이 `.npy` v1.0/v2.0 포맷을 순수 안전 Rust로 읽고 쓰며, `numpy.save` 출력과 바이트 단위로 일치합니다.

### 4-3. `Ops: Send + Sync`, `CpuOps`, 및 `parity` 검증 하네스 (`DQ-117`~`DQ-119`, `DQ-126`, `DQ-142`, `DQ-162`, `DQ-169`)

- **객체 안전 `Ops: Send + Sync` 트레이트**: 메타·전송(`backend_kind`, `device`, `is_accelerated`, `to_device_*`/`to_host_*`), 행렬·벡터 BLAS 및 유사도(`gemm`, `gemm_into`, `axpy`, `scal`, `dot`, `add_f32`, `scale_f32`, `row_norms_l2`, `normalize_rows_l2`, `cosine_similarity`, `argmax_rows`, `topk_rows`), 신경망 커널(`relu`, `mish`, `sigmoid`, `softmax`, `softmax_sequences`, `maxout`, `layernorm`, `add_bias_rows`, `sum_rows`, `apply_dropout`, `hash_ids`, `ngrams`, `gather_add`, `scatter_add`, `seq2col`, `reduce_*`, `pad`/`unpad`, `list2padded`/`padded2list` 및 각 역전파), 그리고 상태 전이 스텝 커널(`sum_state_features`, `backprop_sum_state_features`, `arg_max_if_true`)을 제공합니다. 모든 텐서 연산은 입력의 상주 위치를 보존하는 Residency-Preserving 규약을 강제합니다(`DQ-162`).
- **`CpuOps` 이중 모드 (`DQ-118`)**: `CpuOps::new()`는 `faer` 0.24(최소 `std` 피처, `Par::Seq`)로 SIMD 고속 `gemm`을 수행하고, `CpuOps::deterministic()`은 순수 스칼라 `f64` 누적 기준 구현으로 크로스 플랫폼 결정론적 검증 기준선을 제공합니다.
- **2층 수치 정합성 하네스 (`spacy_tensor::parity`, `DQ-119`)**: `FloatTolerance`(기본 `atol = 1e-4`, `rtol = 1e-3`)로 최대 절대·상대 오차를 산출하며 `NaN`과 `Inf` 입력을 즉시 실패로 차단합니다.

### 4-4. 선택적 하드웨어 가속 백엔드 (`DQ-160`~`DQ-170`)

기본 빌드(`default = []`)는 순수 안전 Rust와 `CpuOps`만으로 동작하며, 선택적 Cargo 피처 2종을 통해 하드웨어 가속을 독립적으로 또는 함께 활성화할 수 있습니다.

- **NVIDIA CUDA 백엔드 (`--features cuda`, `crates/spacy-tensor/src/cuda.rs`, `DQ-163`~`DQ-165`)**: `cudarc` 0.19 동적 로딩 피처로 `nvcc` 미설치 환경에서도 컴파일되며, 모든 탐지·초기화 진입점에서 `is_culib_present()` 사전 가드로 드라이버 부재 시 패닉을 차단합니다. `CudaOps`는 cuBLAS로 `gemm`/`gemm_into`/`axpy`/`scal`/`dot`/`row_norms_l2`/`cosine_similarity`를 네이티브 가속하고 나머지 커널은 Residency-Preserving 규약을 유지한 채 `CpuOps`에 위임합니다.
- **Apple Silicon Accelerate 백엔드 (`--features apple-accelerate`, `crates/spacy-tensor/src/apple.rs`, `DQ-166`~`DQ-168`)**: 신규 외부 크레이트 없이 macOS `Accelerate.framework` CBLAS 5종(`cblas_sgemm`, `cblas_saxpy`, `cblas_sscal`, `cblas_sdot`, `cblas_snrm2`)을 4단계 안전 가드와 함께 직접 링크하며, 무락 불변 `AppleOps`로 통합 메모리 위에서 가속합니다. 비-macOS 타깃에서는 프레임워크 링크를 제외하고 플랫폼 미지원 `SpacyError::Tensor`를 반환합니다.
- **전역 가변 상태 없는 통합 선택 API (`DQ-169`, `DQ-170`)**: `is_cuda_available()`, `cuda_device_count()`, `create_cuda_ops(device_id)`, `is_apple_accelerate_available()`, `create_apple_ops()`, `is_gpu_available()`, `prefer_gpu(gpu_id)`, `require_gpu(gpu_id)`, `require_cpu()`를 제공합니다.

---

## 5. `spacy-core` 1~3계층 아키텍처와 벡터·텐서 실구현 (`DQ-28`~`DQ-56`, `DQ-120`, `DQ-121`)

`crates/spacy-core`는 `#![deny(unsafe_code)]` 아래 `spacy-tensor`와 `spacy-infra`에만 의존하며 1계층 기반 도메인, 2계층 문자열·어휘·단어 벡터, 그리고 3계층 문서·토큰 컨테이너 및 직렬화의 3단 계층을 단방향으로 구성합니다.

### 5-1. 1계층 — 기반 도메인 상수, 평면 레코드, 및 저수준 직렬화 보조

- **`typedefs`, `parts_of_speech`, `symbols`, `attrs` (`DQ-30`, `DQ-31`, `DQ-42`)**: `HashId`/`AttrT`/`FlagsT`/`SymbolId`, UD 품사 21종 `Pos`, 예약 심볼 457종(`0..457`), 그리고 속성 89종 `AttrId`를 원본 정수 ID·비트플래그와 일치하게 정의합니다.
- **`structs`, `util`, `diag` (`DQ-41`~`DQ-46`, `DQ-81`, `DQ-121`)**: `LexemeData`와 `TokenData`(상대 `head: i32`, 3상태 `sent_start: i8`, `pos: Pos`, `ent_iob: u8`), `exclude` 필터링 기반 MessagePack·디렉터리 직렬화 헬퍼, 그리고 `[W007]`/`[W008]` 진단 헬퍼를 제공합니다.

### 5-2. 2계층 — 문자열 인터닝, 어휘 속성, 형태소, 룩업, `Vectors` 실구현, 및 공유 `Vocab`

- **`StringStore`, `lex_attrs`, `Lexeme`, `Morphology`, `Lookups` (`DQ-32`~`DQ-38`, `DQ-42`)**: 스레드 안전 양방향 문자열 저장소(`E018`), Unicode 15.1.0 기반 어휘 속성 20종, UD FEATS 정규화·인터닝, 및 `BloomFilter` 결합 룩업 테이블(`E158`/`E159`)을 제공합니다.
- **`Vectors` 실구현 및 `Vocab` (`DQ-39`, `DQ-40`, `DQ-120`, `O-4` 닫힘)**: `VectorsMode::{Default, Floret}` 이중 모드, `Floats2d` 행렬과 `key2row` 매핑(`E060`), `Ops` 기반 `most_similar`, `msgpack_numpy` 및 원본 `.npy` 디스크 레이아웃을 실구현합니다. `Vocab`은 `strings`, `lexemes`, `morphology`, `lookups`, `vectors(RwLock<Vectors>)`, `extensions`의 락 경계를 분리하여 교착 상태를 구조적으로 차단합니다.

### 5-3. 3계층 — `spacy_core::tokens` 8개 하위 모듈과 문서 텐서·직렬화 계약 (`DQ-43`~`DQ-55`, `DQ-121`, `DQ-350`, `DQ-351`)

- **`Doc`, `Token`/`TokenMut`, `Span`, `MorphAnalysis`, `SpanGroup`, `Retokenizer`, `Underscore`, `DocBin` (`DQ-43`~`DQ-55`, `DQ-121`, `DQ-350`, `DQ-351`)**: `&mut self` 외부 가변성과 `Send + Sync`를 만족하는 단일 소유 `Doc`(원문 무손실, `cats`, `spans`, `user_data`, `tensor: Floats2d`), 경량 `Copy` 뷰 `Token`/`Span`, 클로저 트랜잭션 `Retokenizer`(병합·분할 시 텐서 정합성 유지), 3분류 확장 `Underscore`, 그리고 `msgpack_numpy` 텐서 왕복을 지원하는 `.spacy` 컨테이너 `DocBin`을 제공합니다. `DocBin::from_bytes`와 `from_disk`는 기본 해제 상한 `MAX_DOCBIN_DECOMPRESSED_BYTES = 512 MiB` (`zlib_decompress_with_limit` 및 테스트·커스텀 상한용 `from_bytes_with_limit`), `total_tokens`·`total_tokens * attrs.len()`에 대한 `checked_add`/`checked_mul` 오버플로 차단, `cats`·`flags`·`span_groups` 길이 정합성(`len == 0 || len == lengths.len()`), 및 `user_data`가 `Some(list)`일 때 `list.len() == lengths.len()` 엄격 검증을 강제하며 위반 시 무패닉 `SpacyError::Serialization`으로 거부합니다(`DQ-350`, `DQ-351`).

---

## 6. `spacy-language` 4계층 아키텍처와 공개 계약 (`DQ-58`~`DQ-84`, `DQ-122`, `DQ-126`, `DQ-230`~`DQ-233`, `DQ-239`, `O-2`)

`crates/spacy-language`는 `#![deny(unsafe_code)]` 아래 8개 영역(`diag`, `defaults`, `lang`, `tokenizer`, `pipe_analysis`, `pipeline`, `language`, `util`)과 크레이트 루트 `blank` 진입점으로 구성됩니다.

- **`diag`, `defaults`, `lang` (`DQ-59`~`DQ-62`, `DQ-70`, `O-2` 닫힘)**: `tracing` 파사드 기반 진단 헬퍼, `LanguageDefaults`·`LanguageSpec`·구두점/문자 클래스/예외/`BASE_NORMS`/`default_config`, `XxLanguage`, 및 전역 싱글턴 없는 `LanguageRegistry`(`E048`)를 제공합니다.
- **`tokenizer`, `pipe_analysis`, `pipeline` (`DQ-63`~`DQ-73`, `DQ-126`, `DQ-230`)**: 객체 안전 트레이트 `DocTokenizer: Send + Sync`(`tokenize`, `tokenize_batch`, 기본 `SpacyError::InvalidInput` `explain()`, 기본 `false` `is_serializable()`, `to_bytes`/`from_bytes`/`to_disk`/`from_disk`, `as_any`/`as_any_mut`)와 `fancy-regex` 불투명 래퍼 기반 내장 `Tokenizer`(`is_serializable() == true`), `DOC_ATTRS`(52종)·`TOKEN_ATTRS`(78종) 순수 검증 `pipe_analysis`(`E180`~`E185`), 그리고 객체 안전 `Pipe: Send + Sync`·`FactoryMeta`·`FactoryContext::registry_hub`·`FactoryRegistry`를 제공합니다.
- **`language`, `util`, `blank` (`DQ-74`~`DQ-83`, `DQ-122`, `DQ-231`~`DQ-233`, `DQ-239`)**: 단일 다형 토크나이저 슬롯(`Box<dyn DocTokenizer>`)과 접근자·교체 메서드 8종(`tokenizer`, `tokenizer_mut`, `default_tokenizer`, `default_tokenizer_mut`, `tokenizer_as`, `tokenizer_mut_as`, `set_tokenizer`, `set_doc_tokenizer`), `DocTokenizerFactory` 우선·`TokenizerFactory` 후순위 `[nlp.tokenizer]` 일관 해석(`spacy.Tokenizer.v1` 허브 등록 포함), `is_serializable()` 기반 직렬화·역직렬화 분기(`config.cfg`와 `meta.json` 보존), 최상위 락 없는 `&self` 병렬 `pipe`/`pipe_tuples`(`std::thread::scope` 및 `E088` 순서 보존 `tokenize_batch` 연동), `&mut self` 동적 파이프라인 제어, `config`/`meta` 자동 동기화, 및 `[nlp.vectors]` 실구현(`"spacy.Vectors.v1"`)을 제공합니다.

---

## 7. `spacy-rules` 5~6계층 아키텍처와 KB 벡터 실구현 (`DQ-85`~`DQ-110`, `DQ-123`)

`crates/spacy-rules`는 `#![deny(unsafe_code)]` 아래 5계층 규칙 매칭·지식 베이스(`matcher`, `kb`), 6계층 비신경망 규칙 파이프 7종(`pipeline`), 외부 사전 적재(`lookups`), 언어 별칭 및 영어 언어 모듈(`lang`), 내부 진단(`diag`), 그리고 통합 조립 진입점(`util`)을 제공합니다.

- **5계층 규칙 매칭 및 지식 베이스 (`matcher`, `kb`, `DQ-86`~`DQ-97`, `DQ-123`)**: `levenshtein`, `TokenPattern`·`CompiledRegex`, 결정론적 NFA `Matcher`, `BTreeMap` 트라이 `PhraseMatcher`, 20종 Semgrex `DependencyMatcher`, `filter_spans`, 그리고 `Floats2d` 엔티티 벡터(`E141`, 결정론적 행 압축, `msgpack_numpy` 직렬화)를 실구현한 `KnowledgeBase`·`Candidate`·`InMemoryLookupKB`를 제공합니다.
- **6계층 비신경망 규칙 파이프 7종 및 영어 모듈 (`pipeline`, `lookups`, `lang`, `DQ-98`~`DQ-109`)**: `Sentencizer`, `MergeEntities`, `MergeSubtokens`, `EntityRuler`, `AttributeRuler`, `SpanRuler`, `Lemmatizer`(`Lookup`/`Rule` 모드), 외부 사전 적재기, `LANG_ALIASES`(73개 정규 코드, 94개 별칭), 및 영어 `EnLanguage`(326 불용어, 988 토크나이저 예외, `like_num`, 순수 `syntax_iterators::noun_chunks`)를 제공합니다.

---

## 8. `spacy-ml` 경량 `thinc` 코어, 신경망 아키텍처, 상태 전이 엔진, 및 5단계 `spacy::load` (`DQ-125`~`DQ-159`, `DQ-171`, `DQ-190`, `DQ-226`, `DQ-263`, `DQ-273`, `DQ-346`, `DQ-351`)

`crates/spacy-ml`은 `#![deny(unsafe_code)]`와 단방향 의존성(`spacy-ml -> spacy-rules -> spacy-language -> spacy-core -> spacy-tensor -> spacy-infra`) 아래 신규 외부 크레이트 0건으로 6계층 신경망 추론·역전파 기반과 최상위 모델 로더를 구현합니다(`DQ-125`).

### 8-1. 자체 경량 `thinc` 코어 및 `spacy.ml` 아키텍처 (`spacy_ml::thinc`, `spacy_ml::models`, `DQ-127`~`DQ-133`, `DQ-147`~`DQ-151`)

- **무락 추론과 분리형 역전파 (`DQ-127`~`DQ-131`)**: `ThincValue`, `ModelContext<'a>`, 고정 시드 PRNG `Rng`, `Send + Sync` `Model` 트리(`predict(&self)` 무락 병렬 실행과 `begin_update(&self)` -> `Backprop::apply(&mut Model)` 분리), 원본 Thinc 4키 BFS MessagePack 직렬화(`nodes`, `params`, `dims`, `attrs`), 중심 유한 차분 `gradcheck`, 핵심 레이어(`PrecomputableAffine` 포함), 및 조합기(`tuplify` 포함)를 제공합니다.
- **`spacy.ml` 아키텍처와 `RegistryHub`**: `FeatureExtractor`, `CharEmbed`/`CharacterEmbed`, `MultiHashEmbed`, `MaxoutWindowEncoder`/`MishWindowEncoder`, `HashEmbedCNN`, `Tok2Vec`, `Tok2VecListener`, `Tagger`, `TextCatBOW`/`Reduce`/`CNN`/`Ensemble`, `SpanCategorizer`, `MeanMaxReducer`, `SpanSuggester`, `span_maker`, `EditTrees`·`EditTreeLemmatizer`(불변 `EditTrees::lookup` 포함), `spacy.TransitionBasedParser.v1/.v2`(`ParserStepModel`, `ParserStepTrainer`), 및 `spacy.EntityLinker.v1/.v2`를 `RegistryHub`의 `@architectures`·`@layers`·`@misc`에 일괄 등록합니다.

### 8-2. 상태 전이 엔진 및 `O-3` 공식 종결 (`spacy_ml::parser_internals`, `DQ-143`~`DQ-146`, `DQ-159`, `O-3`)

- **`StateClass`, `ArcEager`, `BiluoPushDown`, `BeamSearch`, `nonproj`**: 스택·버퍼·의존 아크·개체 경계·3값 `sent_start`·금지 스팬(`incorrect_spans_key`)과 6종 컨텍스트 특징 슬롯, 의사 비투영 `DELIMITER = "||"` 및 `deprojectivize`, 탐욕 제자리 디코딩과 결정론적 `BeamSearch`를 원본 `moves` 와이어 포맷과 1:1 호환되게 구현합니다.
- **`O-3` 실측 종결 (`DQ-145`)**: `crates/spacy-ml/tests/bench_o3_parser.rs` 릴리스 벤치마크에서 탐욕 `ArcEager` 5.98M tok/s, `BiluoPushDown` 5.88M tok/s, 장문 6.36M tok/s, 탐욕 할당 비중 0.73%를 달성해 외부 아레나 할당기를 도입하지 않고 `O-3`을 공식 종결했습니다.

### 8-3. 신경망 파이프 10종, 7계층 최소 헬퍼, `set_pipeline_ops`, 및 5단계 `spacy::load` (`DQ-134`~`DQ-141`, `DQ-152`~`DQ-159`, `DQ-171`, `DQ-190`, `DQ-226`)

- **내장 신경망 파이프 10종 (총 21종 내장 팩토리)**: `Tok2Vec`(+ `ListenerChannel`·`connect_tok2vec_listeners`), `Tagger`, `Morphologizer`, `Senter`(고정 라벨 `["I", "S"]`), `TextCategorizer`(`textcat`, `textcat_multilabel`), `SpanCategorizer`(`spancat`, `spancat_singlelabel`), `EditTreeLemmatizer`(`trainable_lemmatizer`), `DependencyParser`(`parser`, `beam_parser`), `EntityRecognizer`(`ner`, `beam_ner`), `EntityLinker`(`entity_linker`)로 총 21종 내장 팩토리를 제공합니다.
- **7계층 학습·CLI용 최소 공개 헬퍼 (`DQ-190`, `training-4`)**: 하위 5개 크레이트와 직렬화 와이어 포맷을 변경하지 않고 `spacy-training`과 `spacy-cli`를 지원하기 위해 `TrainablePipeCore`의 비직렬화 `rehearsal_model: Option<Model>`, 샘플 기반 초기화·리사이즈·드롭아웃 헬퍼, `Tok2Vec` 2단계 게시·수거 및 동결 리스너 폴백, 불변 `EditTrees::lookup`, `ParserStepTrainer` 기울기 부착, 그리고 `TextCategorizer`/`SpanCategorizer`/`EntityLinker`의 `set_threshold(&mut self, f32) -> Result<()>`(유한 실수 검증 및 `cfg["threshold"]` 동기화)를 제공합니다.
- **파이프라인 백엔드 일괄 전환 (`set_pipeline_ops`, `DQ-171`) 및 위성 호환 가산 훅 5종 `v1.0.0` 동결 (`DQ-263`, `DQ-273`, `DQ-346`, `DQ-351`)**: 기존 공개 API와 직렬화 와이어 포맷의 100% 하위 호환을 보존하면서 외부 위성 신경망 컴포넌트를 1급으로 수용하는 `spacy-ml` 가산 훅 5종 — (1) `TrainablePipe::ops_arc`, (2) `connect_tok2vec_listeners_with`, (3) `set_pipeline_ops_with`(기존 `connect_tok2vec_listeners`·`set_pipeline_ops`는 시그니처 무변경 위임), (4) `SpanSuggester::Registered { config: ConfigSection, func: CustomSuggesterFn }`(기존 `SpanSuggester::Custom` 비직렬화 계약 무변경), 및 (5) `SpanCategorizer::sync_suggester_with_hub`(및 `sync_from_cfg` 왕복 보존) — 은 `audit-cleanup-1` 표면 감사에서 전량 실사용·중복 0건·루트 파사드 과다 노출 0건이 확인되어 `v1.0.0` 확장 계약으로 공식 동결했습니다.
- **5단계 결정론적 `spacy::load` 경로 탐색 계약 (`DQ-156`, `DQ-157`, `DQ-226`)**:
  1. `"blank:<lang>"` 접두사 처리 (`blank_with_options` + `LoadOptions::ops` 주입 + `connect_tok2vec_listeners`).
  2. 직접 경로 해석: `config.cfg` 직접 포함 -> `meta.json`의 `{lang}_{name}-{version}` 중첩 디렉터리 -> 1단계 하위 `<pkg>-<ver>/config.cfg` 결정론적 탐색(디렉터리 존재 + `config.cfg` 부재 시 `E053`).
  3. `LoadOptions::search_paths` 순차 탐색.
  4. 환경변수 `SPACY_MODEL_PATH`(`std::env::split_paths`) 및 `SPACY_MODEL_DIR` 탐색.
  5. 사용자 기본 모델 디렉터리 `spacy_ml::util::default_models_dir()` 탐색(`XDG_DATA_HOME/spacy/models` -> `HOME/.local/share/spacy/models` -> Windows `LOCALAPPDATA/spacy/models`, 무외부크레이트 `std::env` 기반). 이 단계는 `spacy download` 기본 설치 경로와 직결되어 별도 환경변수 없이 `spacy::load("en_core_web_sm")` 호출을 완성하며, 5단계 모두 실패 시 `E050`을 반환합니다.

---

## 9. `spacy-training` 7계층 학습·평가·선언적 루프·사전학습 아키텍처 (`DQ-175`~`DQ-215`, `DQ-263`, `DQ-273`, `DQ-304`, `DQ-307`, `DQ-346`, `DQ-351`)

`crates/spacy-training`은 `#![deny(unsafe_code)]`와 단방향 의존성(`spacy-training -> spacy-ml -> ... -> spacy-infra`) 아래 신규 외부 크레이트 0건으로 spaCy 7계층 학습 데이터, 평가, 옵티마이저·스케줄러, 전 컴포넌트 학습·오라클, 선언적 초기화·지도 학습 루프, 로거, 및 사전학습을 구현합니다(`DQ-175`).

### 9-1. 7계층 확장 트레이트 5종, 정렬·`Example`·코퍼스·배처, 및 `Scorer` (`DQ-175`~`DQ-183`, `DQ-187`, `DQ-304`, `DQ-307`, `DQ-346`, `DQ-351`)

- **고아 규칙 해소용 7계층 확장 트레이트 5종 및 명시적 디스패치 가산 훅 5종 `v1.0.0` 동결 (`traits.rs`, `dispatch.rs`, `DQ-176`, `DQ-263`, `DQ-273`, `DQ-304`, `DQ-307`, `DQ-346`, `DQ-351`)**: 하위 크레이트(`spacy-language`, `spacy-rules`, `spacy-ml`)의 기존 타입을 침범하지 않도록 `ScorablePipe`, `TrainableComponent`, `TransitionOracle`, `TokenizerScoringExt`, `LanguageTrainingExt` 5개 트레이트를 7계층에 정의합니다. 사용자 정의 및 위성 신경망 파이프라인 컴포넌트는 전역 싱글턴 없이 명시적 `TrainingDispatchRegistry`(`register_trainable_pipe::<T: TrainablePipe + TrainableComponent + 'static>`, `register_trainable`, `register_scorable`, `model_ref`, `model_and_ops_mut`, `set_pipe_ops`, `add_label_pipe`)에 등록하며, `with_pipeline_averages_with_dispatch`와 `init_nlp_with_options`·`train_with_options`·`initialize_with_options`·`resume_training_with_options` 연동을 통해 위성 신경망 컴포넌트의 리스너 바인딩·`Ops` 주입·EMA 평균화·`init_tok2vec`·`init_labels`를 1급으로 지원합니다. 아울러 `sat-transformers-2`에서는 `train_loop.rs` 본문과 기존 공개 API·직렬화·`check-isolation` 불변을 유지한 채 `TrainingDispatchRegistry`에 3종 최소 가산 훅(`register_upstream_batch<T>` [`begin_batch`, `finish_batch`, `clear_batch`, `is_initialized`], `register_listener_connector`, `register_component_init_section<T>`)을 추가하여 `language_ext.rs`와 `initialize.rs`에서 상류 위성 트랜스포머의 2단계 게시/수거, 자동 리스너 연결, 및 `[initialize.components.<name>]` 로더 설정을 1급으로 통합 지원합니다(`DQ-304`, `DQ-307`). 이들 `spacy-training` 위성 호환 가산 훅 5종(`register_trainable_pipe`, `with_pipeline_averages_with_dispatch`, `register_upstream_batch`, `register_listener_connector`, `register_component_init_section`) 역시 `spacy-ml` 5종과 함께 `audit-cleanup-1` 표면 감사에서 전량 실사용·중복 0건이 확인되어 `v1.0.0` 확장 계약(총 10종)으로 공식 동결했습니다(`DQ-346`, `DQ-351`). 내장 21종 팩토리는 자동 디스패치하고 미등록 학습 가능(`is_trainable() == true`) 파이프는 즉시 `E955`(`SpacyError::Domain`)로 거부합니다(`DQ-199`).
- **양방향 토큰 정렬과 `iob_utils` (`alignment.rs`, `iob_utils.rs`, `DQ-177`, `DQ-178`, `DQ-234`, `DQ-235`)**: 순수 안전 Rust 기반 양방향 토큰 정렬 구현(`get_alignments`, `get_alignments_strict` `E949`, `Alignment`, `from_indices`, `from_both_indices`)은 `sat-bridge-1`에서 독립 경량 크레이트 `crates/spacy-alignments`로 원형 이관되었으며, `crates/spacy-training/src/alignment.rs`는 `pub use spacy_alignments::*;`로 하위 호환 경로를 보존합니다. `iob_utils`는 `iob_to_biluo`, `biluo_to_iob`, `tags_to_entities`, `offsets_to_biluo_tags`, `biluo_tags_to_offsets`, `biluo_tags_to_spans`, `docs_to_json`과 원본 호환 별칭 및 `W030`/`E067`/`E068`/`E103`/`E177` 진단을 제공합니다.
- **비직렬화·다형 토크나이저 정합 (`traits.rs`, `callbacks.rs`, `DQ-231`, `DQ-233`, `DQ-239`)**: `TokenizerScoringExt`와 자유 함수 `score_tokenizer`를 `T: DocTokenizer + ?Sized`로 일반화하여 내장 `&Tokenizer`와 커스텀 `&dyn DocTokenizer`를 모두 평가할 수 있습니다. `spacy.copy_from_base_model.v1`은 `[nlp.tokenizer]` 설정 일치 검증(`E872`) 이후 양쪽 토크나이저의 `is_serializable()` 4분기를 검사하여 `(true, true)`에서 바이트 복사, `(false, false)`에서 상태 복사 생략, 불일치 시 명시적 `SpacyError::Serialization`을 반환합니다.
- **`Example` 및 `ExampleDict` (`example.rs`, `DQ-179`)**: `(predicted: Doc, reference: Doc)` 쌍과 지연·캐시 양방향 `Alignment`를 캡슐화하며, 평면·중첩 어노테이션 딕셔너리 `ExampleDict`, `from_dict`, `to_dict`, `projectivize_parse("||")`, `split_sents`, 그리고 `get_aligned_*` 메서드 계열을 제공합니다.
- **코퍼스, 데이터 증강, 및 3종 배처 (`corpus.rs`, `augment.rs`, `batchers.rs`, `DQ-180`, `DQ-181`)**: `.spacy` 디렉터리 BFS 순회(`walk_corpus`, `W090`)를 수행하는 `Corpus`, `JsonlCorpus`, `PlainTextCorpus`, 데이터 증강기 3종(`spacy.lower_casing_augmenter.v1`, `spacy.orth_variants_augmenter.v1`, `spacy.combined_augmenter.v1`), 그리고 배치 생성기 3종(`minibatch_by_words`, `minibatch_by_padded_size`, `minibatch_by_items` 및 `spacy.batch_by_words.v1`, `spacy.batch_by_padded.v1`, `spacy.batch_by_sequence.v1`)을 제공합니다.
- **평가 엔진 `Scorer` (`scorer.rs`, `DQ-182`, `DQ-183`)**: 중립 값 열거형 `ScoreValue`·`ScoreMap`, `PRFScore`, `ROCAUCScore`(`E165`), 9종 평가 함수(`score_tokenization`, `score_pos`, `score_tag`, `score_morph`, `score_lemma`, `score_sents`, `score_deps`, `score_spans`, `score_cats`, `score_links` 포함), 그리고 가중 종합 점수 유틸리티(`combine_score_weights`, `merge_score_weights`, `weighted_score_total` `E915`)를 제공합니다.

### 9-2. 스케줄러 8종, 옵티마이저 3종, 8개 레지스트리, 전 컴포넌트 21종 학습, 및 동적 오라클 (`DQ-184`~`DQ-201`)

- **스케줄러 8종 (`schedules.rs`, `DQ-184`)**: `constant`, `constant_then`, `decaying`, `slanted_triangular`, `warmup_linear`, `compounding`, `cyclic_triangular`, `plateau`(`plateau.v1`) 8종을 상태 보유 결정론적 반복자·트레이트로 구현합니다.
- **옵티마이저 3종과 오류 안전 EMA (`optimizer.rs`, `DQ-185`, `DQ-187`)**: `Adam`(`Adam.v1`), `SGD`(`SGD.v1`), `RAdam`(`RAdam.v1`)을 구현하며, 모델 내 파라미터 상태 키는 `(namespace, bfs_path)`의 `hash64`로 결정론적으로 매핑합니다. 모든 갱신 연산은 `DQ-162` 상주 위치를 보존하며, `with_averages`는 지수 이동 평균(EMA) 가중치를 스코프 동안 적용한 뒤 정상 종료와 오류 반환 경로 모두에서 학습 가중치를 안전하게 원복합니다.
- **8개 7계층 레지스트리 네임스페이스 (`registry.rs`, `DQ-186`, `DQ-204`, `DQ-209`, `DQ-211`)**: `register_builtin_training_registries`와 `builtin_training_registry_hub`는 `"corpora"`, `"augmenters"`, `"batchers"`, `"scorers"`, `"schedules"`, `"optimizers"`, `"callbacks"`, `"loggers"` 8개 네임스페이스(및 `"architectures"` 사전학습 목적 함수 2종)를 표준 `RegistryHub`에 통합합니다.
- **규칙 7종·`Tokenizer` 평가 및 신경망 10종(총 21종) 학습 (`components/`, `DQ-188`~`DQ-194`, `DQ-197`, `DQ-201`)**:
  - `Tokenizer`와 비신경망 규칙 파이프 7종(`Sentencizer`, `EntityRuler`, `AttributeRuler`, `SpanRuler`, `Lemmatizer`, `MergeEntities`, `MergeSubtokens`)에 `ScorablePipe` 평가(`SpanRuler` `spans_key`/`annotate_ents` 병합, `AttributeRuler` 6종 지표)와 경량 초기화 경계를 제공합니다.
  - `thinc/loss.py` 손실·기울기(`CategoricalCrossentropy`·`to_categorical` `label_smoothing`·`SequenceCategoricalCrossentropy`·`L2Distance`·`CosineDistance`·`cpu_log_loss`)와 공통 `TrainableComponent` 검증(`drop` `[0.0, 1.0)`, 빈 배치, 미초기화 차단, 비유한 손실 거부, `rehearse` 튜터 스냅샷 회귀 분기)을 제공합니다.
  - `Tok2Vec` 2단계 게시·수거 프로토콜(리스너 `d_tokvec` 합산 및 `losses["tok2vec"]` 계산), `Tagger`, `Morphologizer`, `Senter`(`["I", "S"]`), `TextCategorizer`(단일·다중, `exclusive` 빈 `cats` 행 마스킹), `SpanCategorizer`(다중·단일), `EditTreeLemmatizer`(불변 `lookup` 및 미등록 트리 0-마스킹), `DependencyParser`·`EntityRecognizer`(탐욕 `cpu_log_loss` 및 빔 `beam_update_prob` `MaxViolation` CRF), 그리고 `EntityLinker`(거리 손실, `incl_context == false` 안전 반환, `rehearse`, `score`) 전량 학습·평가를 구현합니다.
- **소유형 `GoldState` 및 동적 오라클 (`oracle/`, `DQ-195`, `DQ-196`, `DQ-201`)**: `Send + Sync` 소유형 `GoldState` 위에서 `ArcEager`(`projectivize_parse("||")`, 결측 0-비용)와 `BiluoPushDown`(`incorrect_spans_key` 금지 스팬, 결측 비용 마스킹) 동적 오라클을 구현합니다.
- **`LanguageTrainingExt` 오케스트레이션 (`language_ext.rs`, `DQ-198`~`DQ-201`)**: `create_optimizer`, `initialize`, `resume_training`, `update`, `rehearse`, `evaluate`, `evaluate_per_component`와 `*_with_options` 변형 및 자유 함수 6종을 제공합니다. `initialize` 시 상류 `Tok2Vec` 초기화 후 `connect_tok2vec_listeners`와 샘플 텐서 채움을 조율하며, `update`/`rehearse`에서는 `Tok2Vec` 2단계 조율, `annotating_components`, 미니배치당 정확히 1회 `step_schedules()`를 보장합니다.

### 9-3. 선언적 `init_nlp`, 지도 학습 루프 `train`, `ConsoleLogger`, 및 `pretrain` (`DQ-202`~`DQ-215`)

- **`@callbacks` 및 `init_nlp` (`callbacks.rs`, `initialize.rs`, `DQ-203`, `DQ-204`, `DQ-215`)**: `LanguageCallback` 재사용과 전용 `BeforeUpdateCallback` 분리를 갖추고 `"callbacks"`에 `spacy.copy_from_base_model.v1`(`E872`/`E050`/`E053`)을 등록합니다. `init_nlp`·`init_nlp_with_options`는 `config_overrides` 적용 -> `Config::interpolate()` -> 시드 전달 -> `source` 컴포넌트 식별 -> `from_config_with_options` 조립 -> `set_pipeline_ops` 주입 후 `[initialize]` 6단계(`before_init` -> `init_vocab`[로컬 모델·벡터 `W112`/`W113` 및 `vocab_data` JSONL/.gz] -> `lookups`/`tokenizer` -> 컴포넌트별 `init_labels`/`lookups`/`kb` -> 활성 `initialize` 및 `source` `resume_training` -> 루트·컴포넌트 양쪽 `init_tok2vec` `Model::from_bytes` 적재 -> `connect_tok2vec_listeners` 및 `W086`/`W087` -> `after_init`)를 수행합니다.
- **종단간 지도 학습 루프 `train` (`train_loop.rs`, `DQ-205`~`DQ-207`, `DQ-215`)**: `train`, `train_with_options`, `train_from_config`, 및 다중 컴포넌트 EMA `with_pipeline_averages`를 제공합니다. `[training]` 설정 검증(`max_epochs == 0 && max_steps == 0 && patience == 0` 거부, `E915`, `E986`, `E901`, `gpu_allocator` 경고 무시), `step == 0` 초기 평가·저장, `subdivide_batch` 무스케일링 그래디언트 누적 후 컴포넌트별 `finish_update`와 1회 `step_schedules()`, `before_update`/`before_to_disk`, `patience` 조기 종료, `model-best`/`model-last` 저장(`output_path: None` 무디스크 지원), 그리고 오류 경로를 포함한 `nlp.disabled()` 및 학습 가중치 원복을 보장합니다.
- **구조화 로거 계층 (`loggers.rs`, `DQ-208`~`DQ-210`, `DQ-215`)**: 객체 안전 `TrainingLogger: Send + Sync`, `TrainingStepInfo`, `NoopLogger`, `LoggerFactory`, 및 `std::io::Write` 기반 `ConsoleLogger`를 구현하고 `"loggers"`에 `spacy.ConsoleLogger.v1`, `.v2`, `.v3`(`E1048`)을 등록합니다. 원본 표 포맷(결측 `"-"`/`null`, 기존 `output_file` 존재 시 경고 후 파일 기록 비활성화, 부모 디렉터리 자동 생성)과 `spacy_training::diag` 디버그 이벤트를 지원합니다.
- **`Tok2Vec` 사전학습 `pretrain` (`pretrain_objectives.rs`, `pretrain.rs`, `DQ-211`~`DQ-213`, `DQ-215`)**: 순수 안전 Rust `MultiSoftmaxOp` 기반 `spacy.PretrainCharacters.v1`과 `spacy.PretrainVectors.v1`(`E875`/`E906`/`E850`)을 원본 설정 호환을 위해 `"architectures"` 네임스페이스에 등록합니다. `pretrain`·`pretrain_with_options`는 결정론적 BERT-style MLM 마스킹(기본 `mask_prob = 0.15`), 분리형 2단 순전파·역전파 루프, 체크포인트(`model{epoch}.temp.bin`, `model{epoch}.bin`, `model-last.bin`, `log.jsonl`, 저장 시 `use_averages` 적용 후 원복), `resume_path`(`E1020`), 그리고 `get_tok2vec_ref` 업스트림 추적(`E874`)을 구현합니다.

---

## 10. `spacy-displacy` 순수 시각화 엔진 및 선택적 로컬 서버 (`DQ-216`~`DQ-218`, `DQ-348`)

`crates/spacy-displacy`는 `#![deny(unsafe_code)]` 아래 `spacy-core`, `spacy-infra`, `serde`, `tracing`에만 단방향 의존하는 독립 경량 시각화 크레이트입니다(`DQ-216`).

- **`wasm32` 친화적 순수 렌더링 코어 (`render.rs`, `dep.rs`, `ent.rs`, `span.rs`, `escape.rs`, `templates.rs`, `DQ-216`, `DQ-217`)**:
  - 순수 렌더링 코어 모듈 전체가 OS, 파일 시스템, 네트워크, 스레드, 환경변수에 의존하지 않아 `wasm32` 환경에서도 동일하게 동작하는 경계를 유지합니다.
  - 공개 API로 `DisplacyStyle::{Dep, Ent, Span}`(`FromStr`, 미지원 스타일 `E087`), 결정론적 `BTreeMap` 색상표 기반 `RenderOptions`, `ManualRenderData::{Dep, Ent, Span}`, `render_doc`, `render_docs`, `render_span`, `render_manual`, `render_manual_json`, 그리고 `&self`·`Send + Sync` 3종 렌더러(`DepRenderer`, `EntRenderer`, `SpanRenderer`)를 제공합니다.
  - **`DepRenderer`**: 원본 기본 치수(`distance = 175`, `offset_x = 50`, `arrow_stroke = 2`, `arrow_width = 8`, `arrow_spacing = 12`, `word_spacing = 45`), Cubic Bézier 및 `compact` 2차 곡선 아크 수식, `collapse_punct`, 그리고 `spacy_core` 타입만으로 독립 구현한 `collapse_phrases` 명사구 축약을 지원합니다.
  - **`EntRenderer`**: 원본 `DEFAULT_LABEL_COLORS` 18종 색상표와 `DEFAULT_ENTITY_COLOR = "#ddd"`, `kb_url_template`의 `{}` 치환, 개행(`\n` -> `<br>`) 변환, 및 `W006` 경고를 지원합니다.
  - **`SpanRenderer`**: 기본 `spans_key = "sc"`, `top_offset = 40`, `span_label_offset = 20`, `top_offset_step = 17`, 겹치는 스팬의 층위 슬롯 배치, 및 `W117` 경고를 지원합니다.
  - **XSS 및 위험 스킴 차단 (`escape.rs`, `DQ-217`)**: 모든 텍스트·토큰·태그·표제어·라벨·제목·속성값·KB URL에 5종 HTML/SVG 문자(`&`, `<`, `>`, `"`, `'`) 이스케이핑을 강제하며, `kb_url_template` 출력 시 대소문자 및 선행 공백을 포함한 `javascript:`, `data:`, `vbscript:` 스킴 URL을 원천 차단합니다. 또한 `E087`, `E096`, `E157`, `E1049`, `E1050`, `W005`, `W006`, `W117`, `W124` 원본 에러·경고 코드를 정확히 매핑합니다.
- **선택적 로컬 미리보기 서버 (`serve.rs`, `#[cfg(not(target_arch = "wasm32"))]`, `DQ-218`, `DQ-348`)**:
  - 외부 HTTP 서버 크레이트 없이 표준 `std::net::TcpListener`로 구현하여 `wasm32` 타깃에서 컴파일 제외됩니다.
  - `ServeOptions`(기본 `host = "127.0.0.1"`, `port = 5000`, `auto_select_port = false`; 호출자의 `"0.0.0.0"` 명시 지정 허용), 블로킹 `serve`/`serve_manual`, 그리고 제어 핸들 `DisplacyServer::start`(`local_addr`, `url`, `shutdown`, `Drop` 정리)를 제공합니다. 항상 `page = true`로 렌더링하며 `GET /`·`GET /index.html` 200 OK, 404, 405, 포트 충돌 `E1050`/`E1049`/`W124`를 처리합니다.
  - **로컬 HTTP 안전성 상한 (`DQ-348`)**: 요청 헤더 상한 `MAX_REQUEST_HEADER_BYTES = 16 KiB` 초과 시 `431 Request Header Fields Too Large` 반환 후 즉시 연결을 종료하고, 소켓 타임아웃 `SOCKET_READ_TIMEOUT = 5초`·`SOCKET_WRITE_TIMEOUT = 5초`를 각각 적용합니다. 동시 연결 상한 `MAX_CONCURRENT_CONNECTIONS = 16`은 `Arc<AtomicUsize>` CAS와 RAII 슬롯 해제 가드(`ConnectionSlotGuard`)로 강제하여 상한 초과 시 `503 Service Unavailable`을 반환하며, 각 연결 처리 경로를 `std::panic::catch_unwind`로 격리해 예기치 않은 패닉에서도 슬롯 회수와 accept 루프 지속을 보장합니다.

---

## 11. `spacy-resf-cli` (`crates/spacy-cli`) 순수 Rust `spacy-resf` CLI 16종, 패키징, 및 공식·커뮤니티 모델 설치 (`DQ-219`~`DQ-228`, `DQ-349`~`DQ-351`, `DQ-357`, `DQ-378`~`DQ-381`, `DQ-383`, `DQ-388`)

`crates/spacy-cli`(패키지명 `spacy-resf-cli`, 독립 배포 버전 `1.1.0` [`crates.io` 정식 게시 · `docs.rs` 첫 빌드 성공 `6311832`], 라이브러리명 `spacy_cli`)는 `#![deny(unsafe_code)]` 아래 최상위 `spacy-resf` 파사드(`1.0.0`), `spacy-resf-displacy`(`1.0.0`), 및 `spacy-resf-community-pipeline`(`1.0.0`, `default-features = false` 순수 MIT 기본 의존; 비기본 선택 피처 `community-segmenters = ["spacy-resf-community-pipeline/all-community-languages", "spacy-resf-community-pipeline/bundled-dicts"]`)만 단방향으로 소비하며, 4종의 CLI·HTTP·아카이브 크레이트(`clap 4.6`, `ureq 3.6`, `tar 0.4`, `zip 2.6`)를 격리 호스팅하는 `[[bin]] name = "spacy-resf"` 크레이트입니다(`DQ-219`, `DQ-357`, `DQ-378`, `DQ-388`).

### 11-1. 공통 CLI 엔진, 오버라이드, 가속 선택, 선택적 `community-segmenters` 주입, 및 종료 코드 규약 (`lib.rs`, `common.rs`, `cli_io.rs`, `DQ-220`, `DQ-378`, `DQ-383`)

- **인프로세스 테스트 가능한 실행 엔진**: `main.rs`는 `run_cli_from_args(std::env::args_os(), &CliIo::stdio())`를 호출해 종료 코드(`0` 성공, `1` 런타임·검증 오류, `2` CLI 인자 파싱 오류)만 반환합니다. `CliIo::captured()`로 표준 입력·출력·오류를 메모리 버퍼에 캡처해 모든 서브커맨드를 프로세스 기동 없이 단위·통합 검증할 수 있습니다.
- **공통 파싱 및 경계 검증**: `--<section>.<key> <val>` / `=<val>` 설정 오버라이드 파서(`parse_config_overrides`), `-g`/`--gpu-id` 기반 `resolve_ops_from_gpu_id`(`-1` -> `require_cpu()`, `>= 0` -> `require_gpu(id)?`, `<-1` 거부), 그리고 Python 동적 코드 실행 플래그 `--code`/`-c`에 대한 명시적 `SpacyError::InvalidInput` 거부를 공통 모듈로 제공합니다.
- **선택적 `community-segmenters` 전역 레지스트리 주입 (`common.rs`, `DQ-378`, `DQ-383`)**: 기본 빌드에서는 순수 MIT 본체 레지스트리만으로 동작하며, `--features community-segmenters` 활성 시에는 `common.rs`의 공용 헬퍼(`cli_language_registry`, `cli_registry_hub`, `cli_training_registry_hub`, `load_cli_model_with_ops`)가 전 모델 로드·변환·추론·평가·패키징 서브커맨드에 `community_language_registry()`(본체 `xx`·`en` + 커뮤니티 13개 언어)와 `community_registry_hub()`(`morpheme_segmentation.SegmenterTokenizer.v1` 포함)를 주입하고, 학습·초기화·디버그 서브커맨드(`train`, `pretrain`, `assemble`, `init config`, `debug config`, `debug data`, `debug model`)에는 `builtin_training_registry_hub()` 위에 `register_community_registries`를 병합하여 `@optimizers`·`@schedules`·`@scorers`를 온전히 보존합니다.

### 11-2. 16종 CLI 서브커맨드 구성 및 안전성 상한 (`commands/`, `DQ-221`~`DQ-226`, `DQ-349`~`DQ-351`, `DQ-379`~`DQ-381`, `DQ-383`)

| 분류 | 서브커맨드 | 핵심 기능 및 라이브러리 위임 경계 | 관련 원장 항목 |
|---|---|---|---|
| 설정·변환 (3종) | `init config`, `init fill-config`, `convert` | 비-트랜스포머 `quickstart_training`·`pretraining` 정적 설정 생성(`transformer` 명시 거부), 정적 기본 설정 병합(`--pretraining`, `--diff`), 및 8종 입력 포맷(`conllu`, `conllubio`, `conll`, `ner`, `iob`, `json`, `jsonl`, `.spacy`, `auto`) -> `.spacy`/`json` 변환(`E902`/`E903`). CoNLL-U 경로는 단일 입력 상한 `MAX_CONLLU_INPUT_BYTES = 256 MiB`와 역전·0기반·중첩 MWT 및 범위 초과 `HEAD`의 명시적 `SpacyError::InvalidInput` 차단을 강제 | `DQ-221`, `DQ-350`, `DQ-351`, `rej:reflection-fill-config` |
| 진단·정보 (5종) | `debug config`, `debug data`, `debug model`, `find-threshold`, `info` | 설정 보간·레지스트리 해석 진단, 코퍼스 통계·임계치 검증(오류 시 종료 코드 `1`), 모델 초기화·3회 업데이트·차원/기울기 진단, 5개 위치 인자 기반 임계치 탐색(`textcat`/`spancat`/`entity_linker` `set_threshold` 연동), 시스템·로컬 설치 모델 정보(`--markdown`, `--silent`, `--exclude`, `--url`) | `DQ-221`, `DQ-383` |
| 학습·실행 (6종) | `train`, `pretrain`, `evaluate` (`benchmark accuracy`), `assemble`, `apply`, `benchmark speed` | `spacy::init_nlp`·`train_with_options`·`pretrain_with_options`·`evaluate_language`·`load_with_options` 1:1 위임, `ConsoleLogger::with_writer` 스트림 연결, `evaluate` `--displacy-path`/`--displacy-limit`(기본 `25`, `parses.html`·`entities.html`·`spans.html`)·`--output` JSON·`--per-component`, `apply` `.spacy`/`.jsonl`/평문 -> `DocBin(store_user_data=true)`, `benchmark speed` 워밍업·배치 `WPS`/`DPS` 측정 | `DQ-222`, `DQ-223`, `DQ-378` |
| 패키징·배포 (2종) | `package`, `download` | `package`: `config.cfg`·`meta.json`(`lang`, `name`, `version`, PEP 426) 검증, `{output_dir}/{lang}_{name}-{version}/` 패키지 레이아웃과 `README.md` 조립, `--build sdist` 시 결정론적 `.tar.gz`를 `dist/{lang}_{name}-{version}.tar.gz`에 생성(`--build wheel` 명시 거부). `download`: 비공개 `HttpTransport`(`ureq 3.6` + `rustls`, 연결 타임아웃 `30초` 공통, 메타데이터 조회 `60초`/`10 MiB` 상한 대 아카이브 다운로드 `300초`/`2 GiB` 상한 이중 경로), 공식 모델 `compatibility.json` 기본 `"3.8"` 매칭(`--spacy-version` 오버라이드)·`OLD_MODEL_SHORTCUTS` 11종 치환 및 **커뮤니티 인덱스 모드 `--community`**(`--list` [위치 인자 `<MODEL>` 생략 허용; 무인자 단독 `download`는 `EXIT_USAGE(2)` 유지], 4축 필터 `--lang <ISO>`·`--commercial-only`·`--origin <mirrored\|cleanroom>`·`--component <NAME>`, `--registry-url <URL>` [기본 정본 Raw URL 우선 조회, 실패 시 내장 스냅샷 무음 폴백 금지 및 `--offline` 안내], `--offline` [`--community --list` 전용 `bundled_snapshot()` 조회], `--community <MODEL>` 임시 파일 수신 중 FIPS 180-4 스트리밍 SHA-256 및 `size_bytes` 사전 검증·불일치 시 해제 전 즉시 삭제 거부, 설치 완료 시 모델 ID·기원·원저작자·출처 URL/데이터셋·가중치 라이선스·`commercial_use == false` 비상업 제한 경고·`required_features` 고지), `.tar.gz`/`.whl` Zip Slip·심볼릭/하드 링크 차단 및 `Read::take` 실시간 상한(`MAX_ARCHIVE_ENTRIES = 10,000`, 단일 `1 GiB`, 누적 `4 GiB`), 및 `TempStagingGuard` RAII 임시 스테이징(`staging_dir`·`staged_final`) 정리 후 원자적 설치(`--install-dir` -> `SPACY_MODEL_DIR` -> `default_models_dir()`) | `DQ-224`, `DQ-225`, `DQ-226`, `DQ-349`, `DQ-351`, `DQ-379`~`DQ-381`, `DQ-383` |

---

## 12. 공통 위성 인프라 및 독립 배포 위성 크레이트 (`sat-bridge` · `sat-layout` · `sat-experimental` · `sat-transformers` · `sat-llm` · `lang-archive`, `DQ-230`~`DQ-351`, `DQ-370`~`DQ-386`)

`sat-bridge`, `sat-layout`, `sat-experimental`, `sat-transformers`, `sat-llm`, 그리고 `lang-archive` 아크는 spaCy 본체 6개 아크 완결 이후의 위성 확장 체계로서, 본체의 순수 MIT 의존성 트리 격리를 기계적으로 보장하는 공통 위성 인프라(`sat-bridge-1`), 외부 Rust NLP 엔진을 연결하는 독립 배포 MIT 위성 어댑터 2종(`sat-bridge-2`: `spacy-udpipe`, `spacy-stanza`), `docling` 기반 독립 배포 MIT 문서 레이아웃 전처리기(`sat-layout-1`: `spacy-layout`), 신규 외부 크레이트 0건의 순수 안전 Rust 실험 파이프라인 위성(`sat-experimental-1`, `sat-experimental-2`: `spacy-experimental`), `candle-core`/`candle-nn 0.11` 기반 독립 배포 MIT 트랜스포머 위성(`sat-transformers-1`~`sat-transformers-3`: `spacy-transformers`), `minijinja 3.1` 기반 독립 배포 MIT LLM 주석 위성(`sat-llm-1`, `sat-llm-2`: `spacy-llm`), 및 커뮤니티 다국어 파이프라인 메타데이터·SHA-256·선택적 `morpheme_segmentation v1.1.0` 브리지 위성(`lang-archive-1`, `lang-archive-2`: `spacy-community-pipeline`) 총 7종 독립 배포 MIT 위성 크레이트로 구성됩니다.

### 12-1. 공통 위성 인프라 및 본체 의존성 격리 체계 (`sat-bridge-1`, `DQ-230`~`DQ-239`, `DQ-286`, `DQ-319`, `DQ-370`, `DQ-371`, `DQ-374`)

- **다형 `DocTokenizer` 교체 경계 (`crates/spacy-language`, `DQ-230`~`DQ-233`, `DQ-239`)**: 객체 안전 `DocTokenizer: Send + Sync` 트레이트, `Language`의 단일 `Box<dyn DocTokenizer>` 소유 슬롯과 8종 접근자·교체 메서드, `DocTokenizerFactory` 우선·`TokenizerFactory` 후순위 `[nlp.tokenizer]` 일관 해석, `is_serializable()` 기반 `Language` 직렬화 분기(`is_serializable() == false`일 때 `"tokenizer"` 바이너리 파일 입출력을 생략하되 `config.cfg`와 `meta.json`은 보존), 및 `Language::pipe`의 `E088` 순서 보존 `tokenize_batch` 일괄 호출 연동을 제공합니다.
- **독립 경량 공용 크레이트 `crates/spacy-alignments` (`DQ-234`, `DQ-235`, `DQ-238`)**: `spacy-alignments -> spacy-tensor -> spacy-infra`의 단방향 경량 경계로 양방향 토큰 정렬을 분리하여, `spacy-transformers`·`spacy-layout`·`spacy-experimental` 등 위성 크레이트가 무거운 `spacy-training`이나 `spacy-ml` 없이 정렬 기능을 직접 소비할 수 있도록 기반을 마련했습니다. 기존 `spacy_training::alignment`와 최상위 `spacy::alignments`·`spacy::Alignment` 경로를 모두 보존합니다.
- **위성 공통 거버넌스, MIT `LICENSE` 동봉, 및 `crates/xtask` 6단계 CI (`DQ-236`, `DQ-237`, `DQ-239`, `DQ-286`, `DQ-319`, `DQ-358`, `DQ-364`, `DQ-370`, `DQ-371`, `DQ-374`)**: 모든 위성 크레이트는 `edition = "2024"`, `license = "MIT"`, `[lints] workspace = true`(`unsafe_code = "deny"`, `missing_docs = "deny"`, `broken_intra_doc_links = "deny"`), `위성 -> 본체` 단방향 의존, 외부 엔진 타입·에러 비노출, 및 루트 `[workspace.dependencies]` 단일 `crates.io` 버전 선언 규약을 따릅니다. 또한 독립 배포 위성 7종(`crates/spacy-{udpipe,stanza,layout,experimental,transformers,llm,community-pipeline}`) 디렉터리에는 루트 MIT `LICENSE` 전문을 바이트 동일 복사해 배치하고 각 `Cargo.toml`의 `include` 화이트리스트에 `"/LICENSE"`를 포함시켜 단독 소비 시에도 `.crate` 아카이브 내부에 라이선스 원문을 완비합니다(`DQ-370`, `DQ-371`; 본체 하위 9종과 `crates/spacy-cli`는 형제 저장소 `../udpipe`·`../stanza` 선례에 따라 별도 `LICENSE` 미배치·`license.workspace = true` 유지). `crates/xtask`는 하이픈 포함 위성·패키징·아카이브 아크명(`sat-bridge-1`, `sat-transformers-3`, `sat-llm-2`, `pkg-docs-2`, `release-1`, `lang-archive-1`, `lang-archive-2` 등)을 검증하는 `is_valid_source` 보완과 함께 `cargo tree -p spacy-resf --prefix none --edges normal` 기반의 `cargo xtask check-isolation`을 `cargo xtask ci`의 6단계(`Step 6/6`)로 통합하여 루트 `spacy-resf` 본체 10종 화이트리스트와 격리 대상 외부 크레이트 17종(`udpipe-resf`, `stanza-resf`, `docling`, `candle-core`, `candle-nn`, `candle-transformers`, `tokenizers`, `safetensors`, `hf-hub`, `burn`, `ort`, `clap`, `ureq`, `tar`, `zip`, `minijinja`, `morpheme_segmentation`) 블랙리스트를 상시 검증합니다(`DQ-374`).

### 12-2. `crates/spacy-udpipe` 독립 배포 위성 어댑터 (`sat-bridge-2`, `DQ-240`~`DQ-243`, `DQ-350`, `DQ-351`)

- **의존성 격리 및 MPL-2.0 고지 (`DQ-240`)**: `crates/spacy-udpipe`는 `#![deny(unsafe_code)]` 아래 `spacy-rules`, `spacy-language`, `spacy-core`, `spacy-infra`, `serde`, 및 `udpipe-resf = "1.0"`(`default-features = false`, 추론 전용 피처 한정으로 `train`·`candle-core` 비활성화)만 소비합니다. `crates/spacy-udpipe/README.md`에 MIT 라이선스, 원본 `TakeLab/spacy-udpipe`(MIT) 출처, 및 정적 링크 소비자를 위한 `udpipe-resf`(MPL-2.0) 소스 입수 경로(`https://github.com/luxiant/udpipe`, `https://crates.io/crates/udpipe-resf`)를 명시합니다.
- **불투명 래퍼 및 직접 구조체 파이프라인 (`DQ-241`, `DQ-242`)**: `udpipe_resf`의 타입과 에러를 공개 시그니처 밖으로 노출하지 않고 `UDPipeOptions`(`model_path`, `tag`, `parse`, `pretokenized`), `UDPipeTokenizer`(`DocTokenizer + Send + Sync`, 무락 `&self` `tokenize`/`tokenize_batch`, `is_serializable() == false`, 기본 `explain()` `SpacyError::InvalidInput`), 및 `SpacyError` 뒤로 격리합니다. 추론 경로는 CoNLL-U 문자열 직렬화 왕복 없이 `Model::new_tokenizer("")` 또는 `new_input_format("horizontal")` -> `InputFormat::read_sentences` -> `Model::annotate_batch` -> `sentences_to_doc` 직접 구조체 변환을 수행하며, 오프라인 `conllu_to_doc`과 `from_conllu_processor` 역시 동일한 `sentences_to_doc` 정본 함수를 공유합니다.
- **UD `Doc` 매핑, CoNLL-U 안전성 상한, 및 등록 진입점 (`DQ-242`, `DQ-243`, `DQ-350`, `DQ-351`)**: 빈·공백 전용 입력은 0토큰 `Doc`으로 반환하고, `SpaceAfter=No`와 다중어 토큰(MWT: 마지막 하위 워드 외 `spaces = false`, 마지막 하위 워드는 MWT의 `SpaceAfter=No` 적용) 규칙으로 `Doc::from_words`를 생성합니다. `conllu_to_doc`은 `MAX_CONLLU_INPUT_BYTES = 256 MiB` 입력 크기 상한과 역전·0기반·중첩·범위 초과 MWT 및 범위 초과 `HEAD`를 `SpacyError::InvalidInput`으로 차단합니다(`DQ-350`, `DQ-351`). `DQ-57`의 `E043` 충돌을 막기 위해 `(1) sent_start 선행 기록 -> (2) UPOS(빈 문자열과 "_"는 Pos::NoTag, 표준 21종은 Pos::from_name, 비표준 비공백은 Pos::X로 정규화)/XPOS/UFeats(Vocab::morphology)/LEMMA 기록 -> (3) parse == true 시 1-based 문장 내 HEAD의 전역 0-based 변환(head == 0 루트 자기 자신, 범위 이탈 SpacyError::InvalidInput 거부) 및 Doc::set_head·TokenMut::set_dep 후행 기록` 순서를 고정합니다. 편의 진입점 `load_from_path`, `load_from_path_with_options`(`config.cfg`의 `[nlp.tokenizer]` 자동 동기화), 및 명시적 등록 함수 `register_udpipe_registries`(`"spacy_udpipe.PipelineAsTokenizer.v1"`, 필수 `model_path` 누락·파일 부재 시 명시적 오류)를 제공합니다.

### 12-3. `crates/spacy-stanza` 독립 배포 위성 어댑터 (`sat-bridge-2`, `DQ-244`~`DQ-247`, `DQ-350`, `DQ-351`)

- **의존성 격리 및 Apache-2.0 고지 (`DQ-244`)**: `crates/spacy-stanza`는 `#![deny(unsafe_code)]`와 `default = []` CPU 전용 구성(별도 `cuda`·`metal` 피처 미선언으로 워크스페이스 `--features cuda` 체크 충돌 방지) 아래 `spacy-rules`, `spacy-language`, `spacy-core`, `spacy-infra`, `serde`, 및 `stanza-resf = "1.0"`(`default-features = false`, `cli`·`cuda`·`metal` 비활성화)만 소비합니다. `crates/spacy-stanza/README.md`에 MIT 라이선스, 원본 `explosion/spacy-stanza`(MIT) 출처, `stanza-resf 1.0.0` Apache-2.0 라이선스 고지, 및 업스트림 저장소에 별도 `NOTICE` 파일이 부재함을 실측 그대로 기재합니다.
- **불투명 래퍼, 실모델·오프라인 경로, CoNLL-U 안전성 상한, 및 다운로드 래퍼 (`DQ-245`, `DQ-247`, `DQ-350`, `DQ-351`)**: `stanza_resf` 타입과 에러를 공개 시그니처 밖으로 노출하지 않고 `StanzaDownloadMethod`(`#[non_exhaustive]` 3종 `None`, `ReuseResources`[`#[default]`], `DownloadResources`; `snake_case` 직렬화 및 `Display`/`FromStr`), `StanzaOptions`(`lang`, `dir`, `package`, `processors`, `tokenize_pretokenized`, `download_method`), `StanzaDownloadSummary`, `StanzaTokenizer`(`DocTokenizer + Send + Sync`, 무락 `&self` `tokenize`·`bulk_process` 기반 `tokenize_batch`, `is_serializable() == false`, 기본 `explain()` 오류), 및 `SpacyError` 뒤로 격리합니다. 실모델 조립은 `stanza_resf::default_pipeline_options(lang)`에서 출발해 신경망 프로세서 레지스트리를 포함시키고, 오프라인 결정론 경로로 실제 `PretokenizedTokenizer`·`IdentityLemmatizer` 기반 `from_offline_pretokenized`·`load_offline_pretokenized`와 `ConllReadOptions::new().with_reconstruct_text(true)` 기반 `conllu_to_doc`(소문자 `ner=`와 대문자 `NER=` 모두 수용, `MAX_CONLLU_INPUT_BYTES = 256 MiB` 입력 크기 상한 및 역전·0기반·중첩·범위 초과 MWT·범위 초과 `HEAD` 선행 검증 차단)을 제공합니다. 편의 진입점 `load_pipeline`, `load_pipeline_with_options`, 명시적 등록 함수 `register_stanza_registries`(`"spacy_stanza.PipelineAsTokenizer.v1"`), 및 추가 HTTP 크레이트 없이 `stanza-resf` 내장 다운로더를 감싸는 얇은 `download_model` 래퍼를 제공합니다.
- **UD 및 개체명(`doc.ents`) 4단계 매핑 (`DQ-246`)**: 빈·공백 전용 입력을 0토큰 `Doc`으로 처리하고, `SpaceAfter=No`·문자 오프셋 간격·MWT 규칙으로 `Doc::from_words`를 생성한 뒤 `(1) sent_start 선행 기록 -> (2) UPOS/XPOS/UFeats/LEMMA 기록 -> (3) depparse HEAD/DEPREL 후행 기록 -> (4) 문장별 sentence.ents()의 Span::token_range()를 MWT 확장 뒤 spacy::Doc 워드 구간으로 사상해 DQ-46·DQ-57 엄격 검증 하에 Doc::set_ents 반영` 순서를 고정합니다. 확장 태스크(`sentiment`, `constituency`, `coref`)의 강제 확장은 제외합니다.

### 12-4. `sat-bridge` 2층 하류 파이프라인 연계 통합 검증 (`DQ-248`)

- **1층 (상시 오프라인 CI 하류 연계 통합 테스트)**: `crates/spacy-udpipe/tests/integration.rs`와 `crates/spacy-stanza/tests/integration.rs`는 `[dev-dependencies]`에만 테스트용 본체 크레이트(`spacy-displacy`, `spacy-training`, `spacy-ml`)를 최소 연결하여 두 위성이 산출한 `Doc`에 대해 `Matcher`·`DependencyMatcher`·`PhraseMatcher` 질의, 하류 `EntityRuler`(기존 `doc.ents` 보존 `overwrite = false`와 덮어쓰기 `overwrite = true` 정책)·`SpanRuler` 연계, `spacy_displacy::render_doc`(`Dep` SVG 및 `Ent` HTML), `DocBin` 왕복 직렬화, `TokenizerScoringExt::score`, `Language::pipe` 및 `Arc<Language>` 멀티스레드 결정론, 그리고 `to_disk` -> `Language::load_from_disk`·`spacy_ml::load_with_options`(`register_*_registries` 주입 `RegistryHub` 전달) 왕복 복원을 상시 검증합니다.
- **2층 (선택적 실모델 E2E `#[ignore]` 테스트)**: `SPACY_UDPIPE_MODEL_PATH`와 `SPACY_STANZA_MODEL_DIR` 환경변수로 실제 로컬 모델을 적재해 추론과 하류 연계를 검증하는 `#[ignore]` 테스트를 상시 컴파일 보장 상태로 분리 제공합니다.

### 12-5. `crates/spacy-layout` 독립 배포 문서 레이아웃 전처리기 (`sat-layout-1`, `DQ-250`~`DQ-259`)

- **단방향 3종 본체 의존성, `docling` 피처 격리, 불투명 래퍼, 및 라이선스 고지 (`DQ-250`, `DQ-251`)**: `crates/spacy-layout`은 워크스페이스 15번째 멤버이자 독립 배포 MIT 크레이트로 `#![deny(unsafe_code)]` 아래 프로덕션 본체 의존성을 `spacy-language`, `spacy-core`, `spacy-infra` 3종으로 단방향 한정합니다(루트 `spacy` 본체 10종·외부 81종 의존성 트리 격리 불변, `DQ-236`, `DQ-237`). 외부 엔진은 루트 `[workspace.dependencies]`에 최상위 파사드 `docling = { version = "2.100", default-features = false }` 1종만 단일 선언하며, 기본 빌드(`default = []`)는 ONNX Runtime(`ort`)과 `tokio` 유입 0건의 선언적 포맷·Docling JSON 경로를 유지하고 PDF·이미지 ML 파이프라인은 선택적 `pdf = ["docling/pdf"]` 피처 1종으로만 분리합니다(`cuda`·`apple-accelerate` 동명 피처 미신설). `docling::DocumentConverter`, `DoclingDocument`, `ConversionError`는 크레이트 비공개 `Send + Sync` 불투명 `DoclingAdapter`와 `SpacyError` 뒤로 완전히 격리하며, `LayoutInput::DoclingJson` 경로에서는 `spacy_infra::serde::json_loads` 기반 프로브로 유효 JSON 객체 및 `schema_name == "DoclingDocument"` 또는 `body` 객체 존재를 선행 검증해 손상·비-Docling JSON의 일반 코드 블록 폴백을 차단합니다. `crates/spacy-layout/README.md`에 원본 `explosion/spacy-layout`(MIT) 출처, `docling 2.100.1`(MIT, `crates.io` 아카이브 내 별도 `LICENSE`·`NOTICE` 미동봉 실측), 및 `pdf` 피처 활성화 시 포함되는 `docling-pdf`(`MIT AND BSD-3-Clause`)·`docling-onnx`(MIT)·`ort`(`download-binaries`) 현황을 명시합니다.
- **순수 Rust 데이터 모델 6종, `Vocab` `ExtensionRegistry` 확장 7종, 및 강타입 트레이트 2종 (`DQ-252`~`DQ-254`)**: 외부 데이터프레임 크레이트와 `serde_json::Value` 노출 없이 `spacy_layout::types`에 `PageLayout`, `DocLayout`, `SpanLayout`, `TableCell`, `TableData`(`is_empty`, `shape`, `cell`, `row`, `column`, `to_markdown`, `to_csv`; `table.cells` 우선 및 `table.derive_cells()`·`header_row_count()` 병합 셀·헤더 복원), `SpanRef` 6종과 `to_ext_value`/`from_ext_value`를 제공합니다. `LayoutAttrs`(기본 8종 키 및 빈/공백·중복 검증 `validate()`)와 전역 싱글턴 없는 명시적 등록 함수 `register_layout_extensions`(`force == false` 시 원자적 `E090`) 및 멱등 `ensure_layout_extensions`를 통해 `Vocab` 내장 `ExtensionRegistry`에 저장 속성 4종(`doc._.layout`, `doc._.markdown`, `span._.layout`, `span._.data`)과 읽기 전용 계산 속성 3종(`doc._.pages`, `doc._.tables`, `span._.heading`, 쓰기 시 `E119`)을 등록합니다. 동적 `Underscore` 경로와 단일 내부 저장소를 공유하는 강타입 트레이트 `LayoutDocExt`·`LayoutSpanExt`를 병행 제공하여 동적·정적 조회 결과의 1:1 일치를 보장합니다.
- **`SpacyLayout` 소유 구조, `LayoutInput` 5종, 읽기 순서 `Doc`·`SpanGroup` 매핑, 및 스트리밍·`DocBin` 왕복 (`DQ-255`~`DQ-258`)**: `SpacyLayout`은 `Language`를 장기 대여하지 않는 `'static + Send + Sync` 전처리기로 정의하고 실행 시점에만 `nlp: &Language`를 불변 대여합니다. `LayoutOptions`(`separator = Some("\n\n")`, `attrs`, `headings = ["section_header", "page_header", "title"]`, `display_table: Option<DisplayTableFn>` 기본 `"TABLE"`)와 `LayoutInput<'a>` 5종(`Path`, `Bytes`, `Markdown`, `Html`, `DoclingJson`)을 제공하며, 파일 부재는 `SpacyError::Io`, 빈 파일명·미지원 확장자·`pdf` 미활성화 PDF/이미지 요청은 `SpacyError::InvalidInput`, 손상·비-Docling JSON은 `SpacyError::Serialization`으로 거부합니다. `SpacyLayout::call`은 읽기 순서 블록(`Node::PageInfo`·`Node::Prov` `BOTTOMLEFT`/`TOPLEFT` 좌상단 변환·`Node::Located` 512 역정규화·본문 라벨 매핑·비본문 가구 제외)을 결합해 빈 문서는 0토큰 빈 `Doc`으로, 비어 있지 않은 문서는 `nlp.make_doc(&full_text)`(`DocTokenizer` 및 `E088` 통과)와 `doc.char_span`(`Strict` → `Expand` → 빈 표시 텍스트 토큰 경계 `(tok, tok)`) 정렬 기반 `SpanGroup` 및 저장 속성 4종으로 매핑하여 `doc.text() == full_text` 무손실 불변식을 유지합니다. 지연 스트리밍 `pipe`·`pipe_tuples`와 `DocBin::with_options(attrs, true)` 새 `Vocab` 왕복 복원을 보장하며, 전처리기 책임을 지키기 위해 `Pipe` 컴포넌트나 `[components.*]` 팩토리에는 편입하지 않습니다.
- **2층 통합 검증 체계 (`DQ-259`)**: 1층(상시 오프라인 CI)은 `[dev-dependencies]`에만 `spacy-rules`·`spacy-displacy`를 최소 연결해 `crates/spacy-layout/tests/integration.rs`에서 다중 페이지 `DoclingJson`·Markdown·HTML·`Bytes`·`Path`·빈 문서, 동적 대 강타입 1:1 일치, 커스텀 `LayoutAttrs`·`display_table`, `DocBin(store_user_data = true)` 새 `Vocab` 왕복, 하류 `Sentencizer`·`EntityRuler`·`Matcher`·`PhraseMatcher`·`nlp.process_doc`·`spacy_displacy::render_doc` 연계, `Arc<SpacyLayout>`+`Arc<Language>` 멀티스레드 결정론 및 `pipe`/`pipe_tuples`, 그리고 오류 경로를 검증합니다. 2층(선택적 실 PDF `#[ignore]`)은 `SPACY_LAYOUT_TEST_PDF` 환경변수 기반 실 PDF 변환 및 하류 연계를 `pdf` 피처 미활성화 기본 빌드에서도 상시 컴파일되는 경계 아래 분리 제공합니다.

### 12-6. `crates/spacy-experimental` 독립 배포 실험 파이프라인 위성 (`sat-experimental-1` · `sat-experimental-2`, `DQ-261`~`DQ-281`, `DQ-345`, `DQ-351`)

- **의존성 격리, 본체 호환 가산 훅, 및 명시적 등록 계약 3종 (`DQ-261`~`DQ-263`, `DQ-273`, `DQ-279`, `DQ-281`, `DQ-345`, `DQ-351`)**: `crates/spacy-experimental`은 워크스페이스 16번째 멤버이자 독립 배포 MIT 크레이트(원본 `explosion/spacy-experimental` v0.6.4 MIT 참조)로 `#![deny(unsafe_code)]`, 신규 외부 크레이트 0건(`audit-cleanup-1`에서 미사용 프로덕션 `serde`를 제거하여 `tracing` 단독 재사용), 및 단방향 본체 7종(`spacy-training`~`spacy-infra`, 테스트 전용 `[dev-dependencies]` `spacy-displacy`) 의존과 선택적 가속 피처(`cuda`, `apple-accelerate` -> `spacy-training`) 단방향 전달을 유지합니다. 전역 가변 싱글턴과 `entry_points`를 배제하고 3종 명시적 등록 함수(`register_experimental_factories`/`experimental_factory_registry` 총 8종 팩토리, `register_experimental_registries`/`experimental_registry_hub` `@tokenizers` 1종·`@architectures` 5종·`@layers` 7종·`@misc` 7종·`@scorers` 8종, `register_experimental_dispatch`/`experimental_dispatch_registry`) 및 편의 진입점(`blank*`, `from_config*`, `load_from_disk*`)을 제공합니다.
- **순수 안전 Rust 확장 신경망 레이어군 및 아키텍처 5종 (`layers.rs`, `coref/model.rs`, `coref/span_resolver_model.rs`, `DQ-264`, `DQ-273`, `DQ-274`, `DQ-277`)**: `crates/spacy-tensor`를 수정하지 않고 기존 `Ops` 커널 조합으로 7종 `LayerOp`(`FlattenerOp`, `PairwiseBilinearOp`/`BiaffineOp`, `BilinearOp`, 단방향 단일 계층 `LstmOp`, `CorefClustererOp`, `HeadDataProviderOp`, `SpanResolverOp`)와 원본 5종 아키텍처(`spacy-experimental.SpanFinder.v1`, `PairwiseBilinear.v1`, `Bilinear.v1`, `Coref.v1`, `SpanResolver.v1`)를 구현합니다. 전 레이어와 아키텍처는 무락 `&self` `Send + Sync` 순전파, `begin_update`/`Backprop::apply` 역전파(다중 문서 배치 `Tok2VecListener` 역전파 포함), `Model::set_dropout_rate` 연동, `Model::to_bytes`/`from_bytes` 와이어 왕복, 중심 유한 차분 `gradcheck`, 및 `CpuOps::new()` 대 `CpuOps::deterministic()` `spacy_tensor::parity` 교차 검증을 통과합니다.
- **문자 토크나이저군 3종, `SpanFinder`, 및 `@misc` 후보 스팬 생성기 7종 (`char_tokenizer/`, `span_finder.rs`, `suggesters.rs`, `DQ-265`~`DQ-267`, `DQ-273`)**:
  - `CharPretokenizer`(`spacy-experimental.char_pretokenizer.v1`)와 학습형 `CharTaggerTokenizer`(`experimental_char_tagger_tokenizer`, 기본 `spacy.Tagger.v2`, 4종 속성 `["ORTH", "LOWER", "NORM", "SHAPE"]`)·`CharNerTokenizer`(`experimental_char_ner_tokenizer`)는 단일 원자 `Doc::retokenize` 병합과 후행 공백 `spacy = true` 정규화로 `doc.text() == orig_text` 무손실 불변식을 유지하며 `sent_start`를 보존하고 임시 `tag`/`ents`를 정리합니다.
  - `SpanFinder`(`experimental_span_finder`, 기본 `threshold = 0.3`, `min_length = 0`, `max_length = 0`, `predicted_key = "span_candidates"`, `training_key = "sc"`)는 원본 부분 경계 문자 오프셋 정렬 규약과 유효 경계 검증을 구현합니다.
  - `@misc` 후보 스팬 생성기 7종(`span_finder_suggester.v1`, `subtree_suggester.v1`, `ngram_subtree_suggester.v1`, `chunk_suggester.v1`[`Dep` 누락 `E029`], `ngram_chunk_suggester.v1`, `sentence_suggester.v1`[`SentStart` 누락 `E030`], `ngram_sentence_suggester.v1`)은 `SpanSuggester::Registered`로 `SpanCategorizer` 직렬화 왕복을 보존합니다.
- **모듈형 Biaffine 의존구문 파서 및 Chu-Liu-Edmonds MST (`biaffine/`, `DQ-269`~`DQ-271`, `DQ-273`)**: `mst_decode`·`chu_liu_edmonds`는 원본 `mst.pyx`의 가상 루트 `0`·대각선 자기 루프 점수·엄격 부등호 `>` 동률 결정론과 `NaN`/`±Inf`·비정방 행렬 거부를 구현하며, `ArcPredicter`(`experimental_arc_predicter`, `PairwiseBilinear.v1` + MST, 미분할 문서 `E030`)와 `ArcLabeler`(`experimental_arc_labeler`, `Bilinear.v1`, `add_label`/`labels` 동기화)가 결측 마스킹 교차 엔트로피로 학습하고 `TokenMut::set_dep` 및 `Doc::set_head`를 기록합니다.
- **상호참조 해결 2단 파이프라인, `SpanCleaner`, 및 `@scorers` 8종 (`coref/`, `scorers.rs`, `DQ-268`, `DQ-274`~`DQ-279`)**:
  - `CoreferenceResolver`(`experimental_coref`, `assigns = ["doc.spans"]`, `requires = []`)는 `Coref.v1`(단방향 단일 계층 LSTM -> `Dropout` -> `RoughScorer` 하삼각 `topk` -> 9버킷 거리 임베딩 -> 청크 `AnaphoricityScorer` `LeakyReLU(0.01)` + 더미 `1e-7`)으로 싱글턴을 제외한 연결 요소 헤드 클러스터를 1-based `{span_cluster_prefix}_{ii}`에 기록합니다(기존 키 덮어쓰기 거부, `doc.len() < 2` 안전 통과, `E109`/`E923`/`E931`·공백/미정렬/비유한 점수 거부, `log_norm - log_marg` 주변 로그 우도 역전파).
  - `SpanResolver`(`experimental_span_resolver`, `requires = ["doc.spans"]`, `assigns = ["doc.spans"]`, `default_score_weights = {"span_coref_clusters_accuracy": 1.0}`)는 `SpanResolver.v1`(짝수 `max_distance` 상대 거리 임베딩 -> 3단 FFNN -> 2단 `Conv1d` [`padding = window_size`] -> 문장 외부 `-inf` 및 추론 시 `start <= head <= end` 마스킹)으로 입력 헤드 클러스터를 유효 `[start, end)` 멘션 스팬 클러스터로 확장합니다.
  - `SpanCleaner`(`experimental_span_cleaner`, `is_trainable() == false`, `is_serializable() == false`, `cfg() == Some({"prefix": ...})`)는 빈/공백 전용 `prefix`를 `SpacyError::InvalidInput`으로 거부하고 `key.starts_with(&self.prefix)`로 중간 헤드 클러스터를 결정론적으로 제거하며 `config.cfg`로 `prefix`를 왕복 보존합니다.
  - `@scorers` 8종(`tokenizer_scorer.v1`, `tokenizer_senter_scorer.v1`, `span_finder_scorer.v1`, `biaffine_parser_scorer.v1`, `arc_predicter_scorer.v1`, `arc_labeler_scorer.v1`, `coref_scorer.v1` [LEA, `coval` MIT 원출처 고지·빈 클러스터 방어], `span_resolver_scorer.v1` [`span_{output_prefix}_accuracy`·누락 키 0점 안전 집계])을 `ScorerFn`과 중립 `ScoreMap`으로 단일화합니다.
- **3축 오프라인 검증 체계 (`tests/integration.rs`, `tests/coref_integration.rs`, `DQ-272`, `DQ-280`)**: 1축(전 레이어·5종 아키텍처 중심 유한 차분 `gradcheck`, `CpuOps::new()` vs `CpuOps::deterministic()` `parity`, MST 결정론), 2축(8종 컴포넌트·7종 `@misc`·8종 `@scorers` 오프라인 학습 수렴·직렬화 왕복·`std::thread::scope` 멀티스레드 결정론·오류 경계), 3축(공유 `tok2vec` 다단 파이프라인 `init_nlp_with_options`·`set_pipeline_ops_with`·`train_with_options` EMA 체크포인팅·`load_from_disk`·`DocBin`·`Sentencizer`·`spacy_displacy::render_doc` 연계)을 상시 오프라인 CI와 선택적 가속 피처 2종(`cuda`, `apple-accelerate`)에서 검증합니다.

### 12-7. `crates/spacy-transformers` 독립 배포 트랜스포머 위성 (`sat-transformers-1` ~ `sat-transformers-3`, `DQ-283`~`DQ-316`, `DQ-350`, `DQ-351`)

- **단일 백엔드, 순수 Rust 학습 확장, 비상충 피처 경계, 및 격리 (`backend/`, `DQ-283`~`DQ-286`, `DQ-294`, `DQ-314`, `DQ-356`, `DQ-364`)**: `crates/spacy-transformers`(패키지명 `spacy-resf-transformers`, 라이브러리명 `spacy_transformers`)는 워크스페이스 17번째 멤버이자 독립 배포 MIT 크레이트로 `#![deny(unsafe_code)]`, 워크스페이스 상속 `missing_docs = "deny"`, 및 단방향 본체 7종(`spacy-resf-training`, `spacy-resf-ml`, `spacy-resf-language`, `spacy-resf-core`, `spacy-resf-alignments`, `spacy-resf-tensor`, `spacy-resf-infra` + 테스트 전용 `[dev-dependencies]` `spacy-resf-displacy`) 의존을 유지합니다. 외부 크레이트는 `candle-core 0.11`, `candle-nn 0.11`, `tokenizers 0.23` (`fancy-regex`), `safetensors 0.8` (`std`), 선택적 `hf-hub 0.4` (`ureq`) 5종만 루트 `[workspace.dependencies]`에 단일 선언하고 공개 시그니처 밖으로 일절 노출하지 않습니다(C/C++·OpenSSL 비의존). 워크스페이스 공용 가속 피처와 충돌하지 않도록 피처명을 `default = []`, `hub`, `candle-cuda`, `candle-metal`, `candle-accelerate`로 분리했습니다. 백엔드 계층은 `burn`/`../udpipe`/`../stanza` 학습 확장 선례를 따라 무락 `&self` `Send + Sync` 추론 뷰(`TrfEvalParams`)와 학습용 가변 저장소(`TrfVarStore`, 결정론적 `safetensors` I/O)를 분리하고, 단일(2D/3D) 및 다중층 3D 외부 VJP 역전파 브리지, `GradAccumulator`, 피크 정규화 글로벌 L2 클리핑(`clip_grad_norm_l2`), `FloatSchedule` 연동 디커플드 `TrfAdamW`, 및 선택적 동기 `HfHubClient`를 순수 안전 Rust로 제공합니다.
- **서브워드 토크나이저, 스팬 추출·정렬·`Doc._.trf_data`, 및 풀링 (`tokenization.rs`, `span_getters.rs`, `align.rs`, `data_classes.rs`, `extensions.rs`, `pooling.rs`, `DQ-287`~`DQ-292`)**: 불투명 `Send + Sync` `SubwordTokenizer`는 Hugging Face `tokenizer.json`, WordPiece(`vocab.txt`), Byte-BPE(`vocab.json` + `merges.txt`), 및 SentencePiece/Unigram(Fairseq XLM-R/CamemBERT 어댑터와 순수 안전 Rust 최소 protobuf `.model` 판독기 포함) 4종 포맷을 지원하며 `WordpieceBatch`, `SpecialTokenIds`, `TruncationPolicy`, `strip_bos_eos`, `with_non_ws_tokens`를 제공합니다. 5종 `SpanGetter`(`DocSpans`, `SentSpans` [`E030`], `StridedSpans`, `Registered`, `Custom`), `crates/spacy-alignments` 직접 소비 정렬과 중첩 창 누적·`split_by_doc`/`unsplit_by_doc`, 명시적 `Vocab` `Doc._.trf_data` 확장 및 강타입 `TrfDocExt`(`DocBin(store_user_data = true)` 왕복), 그리고 4종 `PoolingKind`(`ReduceMean`/`ReduceMax`/`ReduceLast`/`ReduceFirst`)·학습형 `ScalarWeight`·`trfs2arrays`를 제공합니다.
- **5종 네이티브 인코더 백본 및 `safetensors` 안전성 상한 로더 (`encoders/`, `backend/params.rs`, `DQ-295`~`DQ-297`, `DQ-307`, `DQ-350`, `DQ-351`)**: `Bert`, `Roberta`, `Albert`, `XlmRoberta`, `Camembert` 5종 인코더를 `candle-core`/`candle-nn 0.11` 위에 직접 구현합니다(RoBERTa `(mask.cumsum(dim=1) * mask) + pad_token_id` 위치 오프셋, ALBERT `num_hidden_layers % num_hidden_groups == 0` 인자화 투영·그룹 반복 가중치 공유, `-1e9` 패딩 어텐션 바이어스, 시드 결정론적 베르누이 드롭아웃, `forward_eval` 대 `forward_train` 분리 및 다중층 VJP 중심 유한 차분 통과). `EncoderLoader`와 `TrfVarStore`/`TrfEvalParams` 역직렬화 경로는 로컬 `config.json` + 단일/샤딩 `model.safetensors(.index.json)` 적재 시 아키텍처 접두어(`bert.`, `roberta.`, `albert.`, `xlm_roberta.`, `xlm-roberta.`, `camembert.`)와 레거시 `LayerNorm.gamma`/`beta`를 정규화하고, `MAX_SAFETENSORS_HEADER_BYTES = 100 MiB` 헤더 크기 상한, PyTorch pickle 확장자(`.bin`/`.pt`/`.pth`/`.pkl`/`.pickle`) 및 매직 바이트(`PK`/`0x80`) 차단(`rej:pickle-serialization`), 형상·바이트 길이 `checked_mul` 오버플로 차단, 및 `F32`/`F64`/`F16`/`BF16` 텐서 `NaN`/`Inf` 거부를 일관 강제하며(`DQ-350`, `DQ-351`), 오프라인 합성 생성자 `from_config_random`과 선택적 `hub` 다운로드를 제공합니다.
- **상류 미세조정 컴포넌트 2종 및 양대 아키텍처군 (`pipeline/`, `architectures.rs`, `DQ-298`~`DQ-305`, `DQ-307`)**: `Transformer`(`"transformer"`, `batch_by_length` `max_batch_items = 4096`, `AnnotationSetter`)와 `CuratedTransformer`(`"curated_transformer"`, `WithStridedSpans.v1` `window / 2 <= stride <= window`, 공백 전용 스팬 필터링, `all_layer_outputs`, `frozen`)는 무락 `&self` 추론, 5종 `exclude` 직렬화(`Custom` 거부), 및 `TrfListenerChannel` 2단계 게시/수거 프로토콜(`spacy-training` 3종 가산 훅과 `TrfAdamW` 학습률 동기화·무스케일링 합산 `GradAccumulator::finish(false)` 연동)을 구현합니다. `spacy-transformers` 7종(`TransformerListener.v1`, `TransformerModel.v1~v3`, `Tok2VecTransformer.v1~v3`)과 `spacy-curated-transformers` 인코더 5종·정본 리스너 3종·호환 별칭 2종(`E203` 엄격 차단)·피스 인코더 6종·보조 등록물(`null_annotation_setter.v1`, `gradual_transformer_unfreezing.v1`, `@model_loaders` 6종)을 지원합니다.
- **경량 추론 전용 Hugging Face 분류 파이프라인 및 3종 명시적 등록 (`hf_pipelines/`, `registry.rs`, `DQ-308`~`DQ-311`)**: `LabelConfig`(`id2label`·`label2id`·`ProblemType` 엄격 검증), `SequenceClassificationModel`(BERT/ALBERT `pooled_output`/CLS → `classifier`, RoBERTa 계열 CLS → `classifier.dense` `tanh` → `classifier.out_proj`; `SingleLabel`/`MultiLabel`/`Regression`), 및 `TokenClassificationModel`(5종 공통 `last_hidden_state` → `classifier` → 토큰별 소프트맥스) 위에 추론 전용 `HFTextClassificationPipe`(`"hf_text_pipe"`, `Doc.cats`/커스텀 확장, 빈·공백 문서 `[CLS]/[SEP]` 분류, 6종 `exclude` 직렬화, `Scorer::score_cats`)와 `HFTokenClassificationPipe`(`"hf_token_pipe"`, `AggregationStrategy` 5종, `SubwordTokenizer` 오프셋 + `spacy-alignments` BIO/IOB2/BILUO 스팬 복원, `AlignmentMode` 3종, 내부 순수 Rust `filter_spans` 겹침 해소, `TokenCatAnnotate` 4종 [`Ents` + `overwrite_ents`, `Spans(key)` + `attrs["scores"]`, `Tag`, `Pos`], 6종 `exclude` 직렬화, `Scorer::score_spans`/`score_token_attr`)를 구현합니다. 3종 명시적 등록(`transformers_factory_registry` 총 4종 팩토리·엄격 로컬/Hub 모델 해석, `transformers_registry_hub`, `transformers_dispatch_registry` 학습/평가 통합 등록)과 편의 진입점(`blank*`, `from_config*`, `load_from_disk*`)을 제공합니다.
- **2층 교차 호환 검증 및 라이선스 고지 (`tests/`, `README.md`, `DQ-293`, `DQ-306`, `DQ-312`, `DQ-313`, `DQ-315`)**: 1층(상시 오프라인 CI: `integration.rs`, `phase2_integration.rs`, `phase3_integration.rs` — 5종 백본·로컬 `python3 + numpy` 골든 패리티·VJP 중심 유한 차분·미세조정 대 동결 대조·혼합 파이프라인·`DocBin`·`spacy-displacy` 시각화)과 2층(선택적 실모델 `#[ignore]` 하네스 `parity_pretrained.rs` — `SPACY_TRF_ENCODER_DIR`, `SPACY_TRF_TEXT_MODEL_DIR`, `SPACY_TRF_TOKEN_MODEL_DIR`, `SPACY_TRF_PYTHON_GOLDEN`, `#[cfg(feature = "hub")]` `SPACY_TRF_HUB_REPO`)을 완비했으며, `crates/spacy-transformers/README.md`에 원본 5개 Explosion 저장소(MIT)와 외부 크레이트 5종 라이선스(`NOTICE` 부재 실측 포함)를 명시했습니다.

### 12-8. `crates/spacy-llm` 독립 배포 LLM 주석 위성 (`sat-llm-1` · `sat-llm-2`, `DQ-317`~`DQ-344`, `DQ-350`, `DQ-351`)

- **의존성 격리, 피처 경계, 및 핵심 프로토콜 (`ty.rs`, `DQ-317`~`DQ-320`, `DQ-330`, `DQ-342`, `DQ-356`, `DQ-364`)**: `crates/spacy-llm`(패키지명 `spacy-resf-llm`, 라이브러리명 `spacy_llm`)은 워크스페이스 18번째 멤버이자 독립 배포 MIT 크레이트로 `#![deny(unsafe_code)]`, 워크스페이스 상속 `missing_docs = "deny"`, 및 단방향 본체 6종(`spacy-resf-training`, `spacy-resf-ml`, `spacy-resf-rules`, `spacy-resf-language`, `spacy-resf-core`, `spacy-resf-infra` + 테스트 전용 `[dev-dependencies]` `spacy-resf-displacy`) 의존을 유지합니다. 신규 외부 크레이트는 `minijinja 3.1` (`default-features = false, features = ["builtins", "std_collections"]`, 전이 외부 의존성 0건, `Apache-2.0`) 1종만 루트 `[workspace.dependencies]`에 단일 선언하고, 선택 피처 `rest = ["dep:ureq"]`와 `hf = ["dep:tokenizers", "dep:safetensors"]`는 기존 워크스페이스 선언을 재사용합니다(`cuda`·`apple-accelerate` 동명 피처 미신설). `spacy_llm::ty`에 중립 모델(`PromptInput::{Text, Messages}`, `ChatMessage`, `FewShotExample`, `ShardSpan`, `DocPrompts`)과 객체 안전 무락 `&self + Send + Sync` 프로토콜(`LlmBackend`, `LlmTask` [`score` 포함], `TokenEstimator`, `ShardMapper`, `ShardReducer`, `Normalizer`, `TaskResponseParser`)을 정의합니다.
- **불투명 `minijinja 3.1` 템플릿, 16종 내장 `.jinja`, 리더·정규화기, 및 결정론적 캐시 (`templates.rs`, `readers.rs`, `normalizer.rs`, `cache.rs`, `DQ-321`, `DQ-322`, `DQ-324`, `DQ-330`)**: `PromptTemplate`과 `TemplateEngine`은 기본 `UndefinedPolicy::Strict` 하에 `ExtValue -> minijinja::Value` 직접 변환 및 Python 호환 내부 브리지(`dict.items()`, `str.join()`, `span.to_str()`, `item.model_dump_json()`, `preannotate(example)`)를 `DQ-3` 불투명 격리로 제공하여 원본 `spacy-llm v0.7.4` 16종 `.jinja` 템플릿(`raw.v1`, `ner.v1~v3`, `spancat.v1~v3`, `textcat.v1~v3`, `lemma.v1`, `rel.v1`, `entity_linker.v1`, `sentiment.v1`, `summarization.v1`, `translation.v1`)을 원문 그대로(`verbatim`) 내장·렌더링합니다. `FileReader.v1`(UTF-8), `FewShotReader.v1`(JSON/JSONL/YAML + `.gz`), 4종 내장 정규화기(`LowercaseNormalizer.v1` → `StripAndLowercase`), 그리고 `hash64` 키·`Option<u64>` 조회·`DocBin(store_user_data = true)` 디스크 영속화(`prompt_template.txt`·`index.jsonl`·`<batch_id>.spacy`, 0 경계 엄격 거부)를 갖춘 `LlmCache`를 제공합니다.
- **4모듈 백엔드, `LLMWrapper`, 3종 합성 코어, 및 전체 11종 태스크군 (`models/`, `pipeline/llm.rs`, `tasks/`, `DQ-323`, `DQ-325`~`DQ-327`, `DQ-330`~`DQ-338`, `DQ-350`, `DQ-351`)**:
  - `models/` 4모듈은 `MockBackend`, 46종 REST `@llm_models`(`HttpTransport`, `#[cfg(feature = "rest")]` `UreqHttpTransport`, HTTP `429/500/502/503/504`·타임아웃 지수 백오프 재시도, 명시적 `verify_auth`), 6종 HF 패밀리(`Dolly`, `Falcon`, `Llama2`, `Mistral`, `OpenLLaMA`, `StableLM`, `LocalTextGenerator`, `#[cfg(feature = "hf")]` `HfLocalModelBundle` — `MAX_SAFETENSORS_HEADER_BYTES = 100 MiB` 헤더 상한, pickle 확장자[`.bin`/`.pt`/`.pth`/`.pkl`/`.pickle`]·매직 바이트[`PK`/`0x80`] 거부, 형상·바이트 길이 `checked_mul` 오버플로 차단, `F32`/`F64`/`F16`/`BF16` `NaN`/`Inf` 거부 일관 적용), 그리고 `ClosureBackend`/`ExternalBackendAdapter`(LangChain Python 래퍼 `SpacyError::Config` 거부)를 제공합니다.
  - `LLMWrapper`(`"llm"`, `Pipe + ScorablePipe`, `is_trainable() == false`, `doc._.llm_io` 저장, `"cfg"`·`"vocab"`·`"task"` 3종 `exclude` 직렬화)와 `BuiltinTaskCore`·`LabelledTaskCore`(`E187`)·`SpanTaskCore`(표준 `v1`/`v2` 및 CoT `v3` 파싱, `LabelCheck.v1`·`LabelCheckCoT.v1`)·이진 분할 샤딩 위에 기준 2종(`NoOpTask`, `RawTask`), 핵심 4종(`NerTask` `v1~v3` [`filter_spans` + `Doc::set_ents`], `SpanCatTask` `v1~v3` [겹침 `SpanGroup`], `TextCatTask` `v1~v3` [이진 자동 배타 승격], `LemmaTask` `v1` [`LemmaParser.v1`·`LemmaScorer.v1`]), 그리고 확장 5종(`RelTask` `v1` [`RelationItem`, 다중 샤드 `ent_offset` 보정], `EntityLinkerTask` `v1` [본체 `KnowledgeBase` 단방향 소비, 무상태 `&self` `CandidateSelector`, 보조 팩토리 4종, `"NIL"` 복구], `SentimentTask` `v1` [유한 `f64`/`Null` 복구], `SummarizationTask` `v1` [`max_n_words` > 0], `TranslationTask` `v1` [비공백 `target_lang` 필수]) 전체 11종 태스크군을 완결합니다.
- **6종 명시적 `Vocab` 확장·`LlmDocExt`, 평가 연동, 및 5종 네임스페이스 전수 레지스트리 (`extensions.rs`, `registry.rs`, `DQ-328`, `DQ-339`, `DQ-340`)**: 전역 싱글턴 없이 `Vocab` `ExtensionRegistry`에 6종 확장(`llm_io`, `llm_reply`, `rel`, `sentiment`, `summary`, `translation`)을 등록하는 `register_llm_extensions`/`ensure_llm_extensions`와 단일 `doc.user_data` 저장소를 읽는 강타입 `LlmDocExt`(`DocBin(store_user_data = true)` 왕복 보존)를 제공합니다. `LLMWrapper`의 `ScorablePipe::score`는 태스크별 정량 평가(`ents_*`, `spans_{key}_*`, `cats_*`, `lemma_acc`, `nel_*`, `acc_sentiment`, `rel_p/r/f/per_type`)로 위임하며, 3종 명시적 등록(`FactoryRegistry` `"llm"` 1종, `RegistryHub` `"llm_tasks"` 18종·`"llm_misc"` 22종·`"misc"` 4종·`"llm_models"` 53종·`"llm_queries"` 1종, `TrainingDispatchRegistry` `ScorablePipe`)과 편의 진입점(`blank*`, `from_config*`, `load_from_disk*`)을 제공합니다.
- **2층 통합 검증 및 라이선스 고지 (`tests/`, `README.md`, `DQ-329`, `DQ-341`, `DQ-343`)**: 1층(상시 오프라인 CI: `integration.rs`·`phase2_integration.rs` — 전체 11종 태스크군·16종 `.jinja`·다중 샤드·`exclude` 직렬화·6종 확장/`LlmDocExt`/`DocBin`·`ScorablePipe`/`evaluate_with_options`·`["llm_ner", "llm_rel"]`/`["llm_ner", "llm_entity_linker"]`/혼합 파이프라인/`spacy-displacy`·`std::thread::scope`·`--features rest` 로컬 `TcpListener` 모의 HTTP·`--features hf` 로컬 디렉터리 검증)과 2층(선택적 실 환경 `#[ignore]` 하네스 `live_backends.rs` — `SPACY_LLM_API_KEY`·`SPACY_LLM_REST_MODEL`·`SPACY_LLM_HF_MODEL_DIR`)을 완비했으며, `crates/spacy-llm/README.md`에 원본 `explosion/spacy-llm` v0.7.4(MIT)와 외부 크레이트 라이선스(`minijinja 3.1.0`·`ureq 3.6.0` `NOTICE` 부재 실측 포함)를 명시했습니다.

### 12-9. `crates/spacy-community-pipeline` 독립 배포 커뮤니티 파이프라인 위성 (`lang-archive-1` · `lang-archive-2` · `community-release-1`, `DQ-371`~`DQ-388`)

- **순수 MIT 기본 빌드, 루트 4종 패치 단일화, 및 `morpheme_segmentation v1.1.0` 선택 피처 게이트 (`DQ-371`~`DQ-373`, `DQ-383`, `DQ-388`)**: `crates/spacy-community-pipeline`(패키지명 `spacy-resf-community-pipeline`, `crates.io` 정식 게시 버전 `1.0.0` · `docs.rs` 첫 빌드 성공 `6311827`, 라이브러리명 `spacy_community_pipeline`)은 워크스페이스 19번째 멤버이자 독립 배포 MIT 크레이트로 `#![deny(unsafe_code)]`, 워크스페이스 상속 `missing_docs = "deny"`·`broken_intra_doc_links = "deny"`, 루트 MIT `LICENSE` 동봉(`include` 화이트리스트 `["/Cargo.toml", "/LICENSE", "/README.md", "/src/**", "/tests/**"]`), 및 단방향 본체 4종(`spacy-resf-ml`, `spacy-resf-rules`, `spacy-resf-language`, `spacy-resf-infra` + 테스트 전용 `[dev-dependencies]` `spacy-resf-core`, `flate2`, `tar`, `ureq`) 의존을 유지합니다. 기본 피처 `default = []`에서는 순수 MIT 메타데이터 인덱스·필터링·SHA-256 해셔만 컴파일되어 Apache-2.0 코드와 비-MIT 내장 사전 데이터가 유입되지 않으며, 선택 피처로 `segmenter = ["dep:morpheme_segmentation"]`, `bundled-dicts = ["segmenter", "morpheme_segmentation/bundled-dicts"]`, 13개 개별 언어 피처(`lang-bg`, `lang-cs`, `lang-sk`, `lang-la`, `lang-hu`, `lang-tr`, `lang-fa`, `lang-tl`, `lang-id`, `lang-th`, `lang-vi`, `lang-ar`, `lang-ur`), 편의 묶음 피처(`community-mirrored` 9종, `community-cleanroom` 4종, `all-community-languages` 13종), 및 60개 언어 전체 피처(`all-segmenter-languages = ["segmenter", "morpheme_segmentation/all-languages"]`)를 제공합니다. `morpheme_segmentation`의 모든 외부 타입과 오류는 공개 API 시그니처 밖으로 노출하지 않고 `SpacyError` 뒤로 격리합니다.
- **명시적 레지스트리 주입, 순수 안전 Rust FIPS 180-4 SHA-256 해셔, 엄격 인덱스 검증기, 및 5단계 위임 로더 (`registry.rs`, `sha256.rs`, `index.rs`, `loader.rs`, `DQ-373`, `DQ-375`~`DQ-378`, `DQ-383`)**:
  - `registry.rs`: 전역 가변 싱글턴 없이 `register_community_languages(&mut LanguageRegistry)`와 `register_community_registries(&mut RegistryHub)` 및 본체 기본 레지스트리 위에 병합하는 `community_language_registry()`·`community_registry_hub()`를 제공합니다. `segmenter`나 요청된 `lang-<iso>` 피처가 비활성화된 상태에서는 `xx`나 공백 토크나이저로 조용히 폴백하지 않고 누락 피처명을 안내하는 `SpacyError::Config` 또는 `E048` 대응 `SpacyError::Domain`을 반환합니다.
  - `sha256.rs`: 외부 암호화 크레이트 추가 없이 `#![deny(unsafe_code)]` 아래 FIPS 180-4 스트리밍 해셔(`Sha256Hasher`, `sha256_hex`, `sha256_reader`)를 구현하고 NIST 표준·블록 경계 벡터를 검증합니다.
  - `index.rs`: `CommunityRegistry`(`from_str`, `from_file`, `validate`, `validate_for_testing`, `models`, `get`, `resolve_latest_compatible`, `filter`, `bundled_snapshot`)와 `RegistryFilter`(`lang`, `origin`, `commercial_only`, `runtime_tier`, `component`)를 제공합니다. 입력 상한 `MAX_REGISTRY_BYTES = 10 MiB`, 아카이브 크기 범위 `1..=2 GiB`(`MAX_ARCHIVE_SIZE_BYTES`), `schema_version == 1`, `id` 사전순 정렬·중복 금지, 경로 탈출(`..`/`/`/`\`) 차단, 프로덕션 `https://` 미러 URL 강제, 64자리 소문자 SHA-256, Archetype별 `granularity`·`required_features` 정합성, 및 SPDX 라이선스에 `-NC`가 포함될 때 `commercial_use == true`를 거부하는 교차 검증을 강제합니다.
  - `loader.rs`: `CommunityLoadOptions<'a>`, `blank_community`, `load_community_model`, `load_community_model_with_options`를 제공하며, 호출자가 생략한 레지스트리 슬롯에 커뮤니티 레지스트리를 주입한 뒤 `spacy_ml::load_with_options`의 5단계 탐색 경로로 위임합니다. 모델의 토크나이저 라우팅은 패키징 단계의 `config.cfg` 정본 고정 방식(Archetype A `bg`·`cs`·`sk`·`la`는 `spacy.Tokenizer.v1` + `RulePackLanguageSpec`, Archetype B `ar`·`fa`·`hu`·`id`·`tl`·`tr`·`ur` 및 Archetype C `th`·`vi`는 `@tokenizers = "morpheme_segmentation.SegmenterTokenizer.v1"` + 확정 `granularity`)을 따르므로 로더가 `config.cfg`를 암묵적으로 덮어쓰지 않습니다(`DQ-376`).
- **정본 `community-models/registry.json`·내장 `src/bundled_registry.json` 바이트 1:1 동기화, `community-models/recipes/` 경량 클린룸 레시피, 및 `community-models-v1` 불변 Release 호스팅 (`DQ-375`, `DQ-380`, `DQ-383`~`DQ-385`)**:
  - 리포지토리 루트 `community-models/registry.json`에 13개 언어 14종 CPU 파이프라인(미러링 6종 + 클린룸 8종)을 `id` 사전순으로 등재하고, `build.rs` 없이 `crates/spacy-community-pipeline/src/bundled_registry.json`에 원시 바이트 1:1 동일 사본을 `include_str!`로 내장합니다.
  - `community-models/recipes/`에는 8개 클린룸 언어(`ar`, `hu`, `id`, `la`, `sk`, `th`, `ur`, `vi`)의 재현 가능한 경량 텍스트 레시피(`<lang>/sources.json`, `<lang>/config.cfg` [`vi`의 `UD_Vietnamese-VTB` `"!"` XPOS 충돌 방지용 `neg_prefix = "!__NEG__"` 및 `th`의 독립 `ner` `Tok2Vec` 포함], `scripts/{pretokenized_tokenizer.py,train_colab.py}`, `colab_train.ipynb`, `README.md`)만 버전 관리하며, 대용량 원본 코퍼스·중간 `.spacy`·학습 가중치는 Git 저장소와 `.crate` 패키지(`include` 화이트리스트)에서 원천 격리합니다(`DQ-384`).
  - 실제 14종 결정론적 `.tar.gz` 아카이브와 `SHA256SUMS.txt`(총 15개 에셋)는 크레이트 배포 태그(`v1.0.0`)와 분리된 전용 불변 GitHub Release 태그 `community-models-v1`에 호스팅하며, 이미 등재된 아카이브는 제자리 덮어쓰기 없이 버전 증가와 새 해시 등재로만 갱신합니다(`DQ-380`).
- **2층 교차 검증 및 라이선스 고지 (`tests/integration.rs`, `tests/real_models_smoke.rs`, `README.md`, `DQ-371`, `DQ-382`, `DQ-385`)**: 1층 상시 오프라인 CI(`tests/integration.rs`)는 정본과 `src/bundled_registry.json`의 바이트 1:1 일치(외부 `.crate` 언팩 시 스키마 검증 가드), 등재된 14종 전 모델의 `required_features`가 `crates/spacy-community-pipeline/Cargo.toml`의 `[features]`에 실존하는지 교차 검증, `community-models/recipes/` 하위 8개 언어 `sources.json`·`config.cfg` 정적 파싱 및 `-NC` 라이선스 대 `commercial_use` 정합·`cleanroom` 등재 항목 1:1 대응 검증, 및 Archetype A/B/C 무손실 토크나이저·로더 왕복을 상시 수행합니다. 2층 선택 실모델 검증(`tests/real_models_smoke.rs`, `#[ignore]` 2건, 상시 컴파일 보장)은 로컬 14종 전수 설치 디렉터리 스모크(`SPACY_COMMUNITY_MODEL_DIR`)와 실네트워크 `community-models-v1` 다운로드·스트리밍 SHA-256·로드 스모크(`SPACY_LIVE_COMMUNITY_TEST=1`)를 제공하되 필수 환경변수나 `all-community-languages,bundled-dicts` 피처 누락 시 무음 통과 없이 즉시 실패합니다. `crates/spacy-community-pipeline/README.md`에는 MIT 크레이트 라이선스, `morpheme_segmentation v1.1.0` Apache-2.0 코드 및 `bundled-dicts` 업스트림 사전 데이터 라이선스, 14종 등록 카탈로그의 개별 가중치 라이선스(`CC-BY-SA-4.0`, `CC-BY-3.0`, `CC-BY-NC-SA-3.0`, `CC-BY-NC-SA-4.0`, `GPL-3.0-only`), 및 7개 구문 전용 클린룸 모델의 `ner` 미포함 안내와 대안을 명시합니다.

---

## 13. 전역 아키텍처 불변식 및 다층 품질·문서·가속·격리·호환 검증 체계 (`DQ-173`, `DQ-228`, `DQ-237`, `DQ-248`, `DQ-259`, `DQ-272`, `DQ-280`, `DQ-286`, `DQ-293`, `DQ-306`, `DQ-312`, `DQ-313`, `DQ-314`, `DQ-319`, `DQ-329`, `DQ-341`, `DQ-342`, `DQ-347`, `DQ-352`, `DQ-353`, `DQ-354`, `DQ-358`, `DQ-360`, `DQ-361`, `DQ-363`~`DQ-368`, `DQ-374`, `DQ-381`, `DQ-382`, `DQ-385`, `DQ-386`)

### 전역 불변식

1. **Python spaCy 동등 경험 (`F-1`)**: 공개 타입명, `_` 접미사 조회 관례, 비트 호환 해시, `.cfg` 문법, `[E###]`·`[W###]` 진단 코드, `.spacy`·Thinc·`msgpack_numpy`·`.npy` 와이어 포맷, 21종 내장 팩토리 학습·추론, `init_nlp`·`train`·`pretrain`, `displacy`, `spacy-resf` CLI 16종, 5단계 `spacy::load`, 그리고 `spacy::prefer_gpu`·`require_gpu`·`require_cpu` 흐름에서 Python spaCy 사용자가 동일한 결과를 얻도록 설계합니다.
2. **시점 중립성 및 외부 의존성 통제 (`F-2`, `DQ-3`)**: 워크스페이스 전역에서 `edition = "2024"`와 안정 도구 체인(MSRV `1.95`)을 유지하며 nightly 기능과 실험적 피처를 금지합니다. 모든 외부 의존성은 루트 `[workspace.dependencies]` 한 곳에서만 선언하고 내부 래퍼와 `SpacyError` 뒤로 격리합니다.
3. **무패닉 안전성, 전역 위생 0건, 및 국소 FFI 격리 (`DQ-9`, `DQ-161`, `DQ-347`, `DQ-351`)**: 프로덕션 코드(`#[cfg(test)]`·`tests/` 바깥)에서 기본 빌드 `unsafe`, 닫힌 이연 `SpacyError::Unimplemented`, `TODO`/`FIXME`/`XXX`/`HACK`, `todo!()`, `unimplemented!()`, `panic!()`, `.unwrap()`, `// INVARIANT:` 없는 `.expect()`, `.unwrap_or_default()`, 에러를 삼키는 `let _ = ...`, 및 `Display`/`#[error(...)]` 내 `DD:` 표지 11개 항목 전량 0건을 유지하며, `unsafe`는 가속 피처 내부 최소 FFI 함수(`// SAFETY:` 필수)에만 국한합니다.
4. **전역 가변 상태 배제, 락 분리, 및 결정론 (`DQ-14`, `DQ-39`, `DQ-74`, `DQ-128`, `DQ-169`)**: 프로세스 전역 가변 싱글턴과 암묵적 전역 GPU 디바이스 상태를 전면 배제합니다. 추론 경로와 시각화 렌더러는 `&self`와 `Send + Sync`로 멀티스레드 동시 실행을 지원하고, 설정·가중치 변경은 `&mut self`로 분리하며, 직렬화·순회·타이브레이크·패키징 엔트리 순서는 `BTreeMap`/`BTreeSet`/고정 시드 해셔로 결정론을 보장합니다.
5. **공개 문서 세트, `missing_docs = "deny"`, 및 출고 전 6대 문서 감사 (`DQ-363`~`DQ-368`, `DQ-386`)**: 18개 배포 크레이트는 `[workspace.lints.rust] missing_docs = "deny"`와 `[workspace.lints.rustdoc] broken_intra_doc_links = "deny"`를 상속하며, 모든 공개 문서(루트 `README.md` 9단 표준 및 커뮤니티 검증 매트릭스, 하위 17종 `crates/spacy-*/README.md` 4단 통일 및 위성 7종 제3자 라이선스 고지, `community-models/recipes/README.md`, Keep a Changelog 1.1.0 `CHANGELOG.md`, 오프라인 `examples/` 3종)와 18개 배포 크레이트 `//!`·`///` 주석은 문체·경계(내부 표지 0건)·SSOT·실존/실행성·시각/링크·솔직성의 6대 문서 감사 위반 0건을 유지합니다.

### 3층 검증 및 선택적 외부 환경 테스트 실행 안내 (`DQ-173`, `DQ-228`, `DQ-352`, `DQ-353`, `DQ-354`, `DQ-361`, `DQ-365`, `DQ-367`, `DQ-368`, `DQ-382`, `DQ-385`)

프로젝트는 오프라인 CPU 전용 CI·문서·예제·크로스 타깃 검증 환경, 선택 피처 조합(가속 3종 + 기존 위성 5종 + 커뮤니티 파이프라인/CLI 피처군) 및 오프라인 포맷·와이어 감사 환경, 그리고 실제 하드웨어·네트워크·Python spaCy가 설치된 외부 환경을 모두 포괄하는 3층 검증 체계를 유지합니다. 로컬 호스트 제약(`Linux x86_64` CPU, 7.4 GiB RAM, NVIDIA GPU·Apple Silicon·Python `spacy` 모델 부재)과 커뮤니티 검증 요청 항목은 루트 `README.md`의 `Verification Matrix and Community Contributions` 표에 사실대로 공개합니다.

1. **1층 — 기본 순수 Rust CI · Doc-test · `docs.rs` 이식 피처 · 오프라인 예제 3종 · 크로스 타깃 2종 (`default = []`, `DQ-358`, `DQ-361`, `DQ-365`, `DQ-367`, `DQ-374`, `DQ-382`, `DQ-385`)**:
   ```bash
   # 정본 6단계 CI (fmt, clippy, test+doctest, doc -D warnings, check-ledger, check-isolation)
   cargo xtask ci

   # 전 18개 배포 크레이트 Doc-test (기본 56건) 및 docs.rs 이식 피처 Doc-test (+3건) · 문서 빌드 2종
   cargo test --doc --workspace
   cargo test --doc -p spacy-resf-transformers --features hub --offline
   cargo test --doc -p spacy-resf-llm --features "rest,hf"
   RUSTDOCFLAGS="-D warnings" cargo doc -p spacy-resf-transformers --features hub --no-deps --offline
   RUSTDOCFLAGS="-D warnings" cargo doc -p spacy-resf-llm --features "rest,hf" --no-deps

   # 오프라인 자립 실행 예제 3종 (순수 본체 의존성)
   cargo run --example basic_pipeline
   cargo run --example train_and_evaluate
   cargo run --example displacy_render

   # 크로스 타깃 2종 컴파일 검증
   cargo check --workspace --target x86_64-pc-windows-gnu
   cargo check -p spacy-resf-displacy --target wasm32-unknown-unknown
   ```
   `cargo xtask ci`는 `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`(단위·통합 `478 passed; 0 failed; 21 ignored` + Doc-test `56 passed; 0 failed; 0 ignored`), `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo xtask check-ledger`(총 399건, `DD:` 표지 829건), 그리고 `cargo xtask check-isolation`(루트 `spacy-resf` 본체 10종 화이트리스트 및 외부 17종 블랙리스트, 전이적 일반 외부 크레이트 81종 불변) 6단계를 경고와 오류 0건으로 검증합니다. 이 단계에는 `crates/spacy-displacy`의 3종 렌더러·XSS/스킴 차단·`DisplacyServer` 안전성 상한(`431`/`503`/패닉 격리) HTTP 왕복 테스트, `crates/spacy-cli/tests/cli_e2e.rs`의 16종 서브커맨드(`benchmark accuracy` 포함) 전 생애주기·종료 코드 `0`/`1`/`2` 매트릭스·안전성 상한 거부 E2E·로컬 `TcpListener` 모의 HTTP 커뮤니티 다운로드/필터/SHA-256 5대 시나리오, `crates/spacy-udpipe/tests/integration.rs`·`crates/spacy-stanza/tests/integration.rs`의 1층 오프라인 하류 연계·`evaluate_with_options`·`DocBin(store_user_data = true)`·`spacy_ml::load_with_options` 통합 테스트, `crates/spacy-layout/tests/integration.rs`의 1층 오프라인 레이아웃·`DocBin(store_user_data = true)`·하류 `Language` `to_disk`/`load_from_disk` 연계 통합 테스트, `crates/spacy-experimental/tests/{integration.rs,coref_integration.rs}`의 3축 오프라인 통합 테스트 및 단일 복합 9단계 파이프라인, `crates/spacy-transformers/tests/{integration.rs,phase2_integration.rs,phase3_integration.rs}`의 1층 오프라인 인코더·미세조정·경량 분류·`spacy_ml::load_with_options`·`python3 + numpy` 골든 대조·혼합 파이프라인 통합 테스트, `crates/spacy-llm/tests/{integration.rs,phase2_integration.rs}`의 1층 오프라인 전체 11종 LLM 태스크·16종 `.jinja`·`LlmCache`·`DocBin`·`KnowledgeBase`·`ScorablePipe`·`spacy_ml::load_with_options`·`spacy-displacy` 통합 테스트, 그리고 `crates/spacy-community-pipeline/tests/integration.rs`의 정본-내장 `registry.json` 바이트 1:1 일치·14종 `required_features` `[features]` 실존 교차 검증·`community-models/recipes/` 8개 언어 `sources.json` 및 `config.cfg` 정적 파싱 검증이 포함됩니다(`DQ-352`, `DQ-365`, `DQ-368`, `DQ-381`, `DQ-385`).
2. **2층 — 선택 피처 조합(가속 3종 + 위성 5종 + 커뮤니티 피처군) 및 오프라인 포맷·와이어 감사 (`DQ-353`, `DQ-361`, `DQ-382`)**:
   ```bash
   # 워크스페이스 가속 피처 3종 (CPU 전용 환경에서도 경고·오류 0건 검증)
   for f in "cuda" "apple-accelerate" "cuda,apple-accelerate"; do
     cargo clippy --all-targets --features "$f" -- -D warnings
     cargo test --features "$f"
     RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features "$f"
   done
   cargo test -p spacy-resf-tensor -p spacy-resf-ml --features "cuda,apple-accelerate"

   # 위성 및 CLI 선택 피처
   # (a) spacy-resf-layout pdf: 완전 오프라인 정적 검사(ORT 바이너리 다운로드 차단) 및 로컬 ORT 정적 라이브러리 보유 시 테스트
   ORT_SKIP_DOWNLOAD=1 cargo clippy -p spacy-resf-layout --all-targets --features pdf -- -D warnings
   ORT_OFFLINE=1 ORT_LIB_PATH=/path/to/onnxruntime/lib cargo test -p spacy-resf-layout --features pdf

   # (b) spacy-resf-transformers hub (오프라인 컴파일·단위·Doc-test)
   cargo clippy -p spacy-resf-transformers --all-targets --features hub --offline -- -D warnings
   cargo test -p spacy-resf-transformers --features hub --offline

   # (c) spacy-resf-llm rest / hf / rest,hf (모의 TCP 서버·로컬 HF 디렉터리 오프라인 검증)
   for f in "rest" "hf" "rest,hf"; do
     cargo clippy -p spacy-resf-llm --all-targets --features "$f" -- -D warnings
     cargo test -p spacy-resf-llm --features "$f"
   done

   # (d) spacy-resf-community-pipeline 개별/전체 분절기 피처 및 spacy-resf-cli community-segmenters
   for f in "lang-bg" "lang-hu,bundled-dicts" "lang-th,bundled-dicts" "all-community-languages,bundled-dicts"; do
     cargo clippy -p spacy-resf-community-pipeline --all-targets --features "$f" -- -D warnings
     cargo test -p spacy-resf-community-pipeline --features "$f"
   done
   cargo clippy -p spacy-resf-cli --all-targets --features community-segmenters -- -D warnings
   cargo test -p spacy-resf-cli --features community-segmenters
   ```
   `nvcc`와 macOS 프레임워크가 없는 CPU 환경에서도 워크스페이스 가속 피처 3종, 기존 위성 선택 피처 5종, 및 커뮤니티 분절기 피처 조합 전체의 경고·오류 0건 빌드·테스트를 검증합니다(`ort-sys`의 `build.rs`는 Cargo `--offline` 플래그와 별도로 `ORT_SKIP_DOWNLOAD=1`/`ORT_OFFLINE=1`을 확인하므로 오프라인 검사 시 해당 환경변수를 병기합니다). 또한 오프라인 Python(`python3 + numpy + msgpack + tarfile + zlib`) 검증 테스트를 통해 `pretrain` 체크포인트(`model{epoch}.bin`), `train` 산출물(`model-best`/`model-last`), `package` 결정론적 `.tar.gz`, `convert`/`apply` `.spacy` `DocBin`, 및 `displacy` HTML/SVG 출력의 와이어 스키마와 바이트 무결성을 검증합니다.
3. **3층 — 선택적 외부 환경 교차 검증 및 릴리스 벤치마크 (`#[ignore]` 28건 1:1 정합, `--all-targets` 상시 컴파일 보장, `DQ-353`, `DQ-368`, `DQ-385`)**:
   필수 환경변수나 선택 피처가 누락된 상태로 `--ignored`를 실행하면 무음 통과(false-positive) 없이 필요한 환경변수·피처 플래그·실행 명령을 명시적으로 안내하며 실패합니다.
   - **NVIDIA CUDA GPU 실기 커널 패리티 (`crates/spacy-tensor/tests/parity_cuda.rs`, 2건)**:
     ```bash
     cargo test --release -p spacy-resf-tensor --features cuda --test parity_cuda -- --ignored --nocapture
     ```
   - **Apple Silicon macOS Accelerate 실기 커널 패리티 (`crates/spacy-tensor/tests/parity_apple.rs`, 2건, macOS 한정)**:
     ```bash
     cargo test --release -p spacy-resf-tensor --features apple-accelerate --test parity_apple -- --ignored --nocapture
     ```
   - **신경망 파이프라인 E2E 가속 및 CPU 실모델 패리티 (`crates/spacy-ml/tests/parity_accel_pipeline.rs` 2건, `crates/spacy-ml/src/tests.rs` 1건)**:
     ```bash
     # 합성 6단계 + EntityLinker 가속 패리티 (CUDA / Apple Silicon)
     cargo test --release -p spacy-resf-ml --features cuda --test parity_accel_pipeline parity_accel_synthetic_six_stage_and_entity_linker -- --ignored --nocapture
     cargo test --release -p spacy-resf-ml --features apple-accelerate --test parity_accel_pipeline parity_accel_synthetic_six_stage_and_entity_linker -- --ignored --nocapture

     # 실모델(en_core_web_sm) 가속 패리티 (SPACY_MODEL_DIR 필수)
     SPACY_MODEL_DIR=/path/to/en_core_web_sm cargo test --release -p spacy-resf-ml --features cuda --test parity_accel_pipeline parity_accel_real_en_core_web_sm_from_env -- --ignored --nocapture

     # 실모델(en_core_web_sm/md/lg) 결정론 CPU 패리티 (SPACY_MODEL_DIR 필수)
     SPACY_MODEL_DIR=/path/to/en_core_web_sm cargo test -p spacy-resf-ml --lib tier3_en_core_web_sm_real_model_parity_from_env -- --ignored --nocapture
     ```
   - **실네트워크 `spacy-resf download` 및 Python `spaCy` <-> Rust `spacy` 양방향 교차 로드 (`crates/spacy-cli/tests/external_compat.rs`, 2건)**:
     ```bash
     # 실네트워크 GitHub explosion/spacy-models 다운로드 및 추론 검증
     cargo test -p spacy-resf-cli --test external_compat tier3_live_network_download_and_load_en_core_web_sm -- --ignored --nocapture

     # Python spaCy와 Rust spacy 간 모델 디렉터리·DocBin 양방향 교차 로드 검증 (SPACY_PYTHON 필수)
     SPACY_PYTHON=/path/to/python3 cargo test -p spacy-resf-cli --test external_compat tier3_python_spacy_bidirectional_serialization_cross_load -- --ignored --nocapture
     ```
   - **위성 크레이트 실모델·실 PDF·사전학습 트랜스포머·실 LLM·커뮤니티 14종 아카이브 E2E 검증 (`crates/spacy-udpipe/tests/integration.rs` 1건, `crates/spacy-stanza/tests/integration.rs` 1건, `crates/spacy-layout/tests/integration.rs` 1건, `crates/spacy-transformers/tests/parity_pretrained.rs` 5건, `crates/spacy-llm/tests/live_backends.rs` 3건 [`rest` 1·`hf` 1·피처 미활성 가드 `tier2_environment_variables_reference_smoke` 1], `crates/spacy-community-pipeline/tests/real_models_smoke.rs` 2건, `DQ-248`, `DQ-259`, `DQ-313`, `DQ-341`, `DQ-353`, `DQ-385`)**:
     ```bash
     # 실제 .udpipe/.udpipe2 로컬 모델 추론 및 하류 연계 검증
     SPACY_UDPIPE_MODEL_PATH=/path/to/model.udpipe2 cargo test -p spacy-resf-udpipe --test integration tier2_real_udpipe_model_end_to_end -- --ignored --nocapture

     # 실제 Stanza 로컬 모델 디렉터리 추론 및 하류 연계 검증
     SPACY_STANZA_MODEL_DIR=/path/to/stanza_resources cargo test -p spacy-resf-stanza --test integration tier2_real_stanza_model_end_to_end -- --ignored --nocapture

     # 실제 PDF 변환 및 하류 연계 검증 (`--features pdf` 및 SPACY_LAYOUT_TEST_PDF 필수)
     SPACY_LAYOUT_TEST_PDF=/path/to/document.pdf cargo test -p spacy-resf-layout --features pdf --test integration tier2_real_pdf_conversion_and_downstream_pipeline -- --ignored --nocapture

     # 실제 Hugging Face 사전학습 safetensors 체크포인트 및 Python 골든 교차 패리티 검증
     SPACY_TRF_ENCODER_DIR=/path/to/encoder cargo test -p spacy-resf-transformers --test parity_pretrained tier2_pretrained_encoder_transformer_and_curated_parity -- --ignored --nocapture
     SPACY_TRF_TEXT_MODEL_DIR=/path/to/seq-classifier cargo test -p spacy-resf-transformers --test parity_pretrained tier2_pretrained_sequence_classification_hf_text_pipe -- --ignored --nocapture
     SPACY_TRF_TOKEN_MODEL_DIR=/path/to/tok-classifier cargo test -p spacy-resf-transformers --test parity_pretrained tier2_pretrained_token_classification_hf_token_pipe -- --ignored --nocapture
     SPACY_TRF_PYTHON_GOLDEN=/path/to/golden.json cargo test -p spacy-resf-transformers --test parity_pretrained tier2_python_golden_json_numerical_and_annotation_parity -- --ignored --nocapture
     SPACY_TRF_HUB_REPO=hf-internal-testing/tiny-random-BertModel cargo test -p spacy-resf-transformers --features hub --test parity_pretrained tier2_hub_remote_smoke_load -- --ignored --nocapture

     # 실제 LLM REST API 및 로컬 Hugging Face safetensors 디렉터리 스모크 검증
     SPACY_LLM_REST_MODEL=spacy.GPT-4.v3 SPACY_LLM_API_KEY=... cargo test -p spacy-resf-llm --features rest --test live_backends tier2_live_rest_api_ner_smoke -- --ignored --nocapture
     SPACY_LLM_HF_MODEL_DIR=/path/to/hf-model cargo test -p spacy-resf-llm --features hf --test live_backends tier2_live_local_hf_model_dir_validation_smoke -- --ignored --nocapture

     # 커뮤니티 다국어 파이프라인 14종 로컬 설치 디렉터리 전수 스모크 및 community-models-v1 실네트워크 다운로드·SHA-256·로드 스모크
     SPACY_COMMUNITY_MODEL_DIR=/path/to/installed_community_models cargo test -p spacy-resf-community-pipeline --test real_models_smoke tier2_local_installed_community_models_smoke --features all-community-languages,bundled-dicts -- --ignored --nocapture
     SPACY_LIVE_COMMUNITY_TEST=1 cargo test -p spacy-resf-community-pipeline --test real_models_smoke tier3_live_community_registry_and_download_smoke --features all-community-languages,bundled-dicts -- --ignored --nocapture
     ```
   - **`O-3` 메모리 할당·상태 전이 릴리스 벤치마크 (`crates/spacy-core/tests/bench_o3.rs` 3건, `crates/spacy-ml/tests/bench_o3_parser.rs` 3건, `DQ-56`, `DQ-145`)**:
     ```bash
     # spacy-resf-core Doc/DocBin/Retokenizer 할당 처리량 벤치마크 (3건)
     cargo test -p spacy-resf-core --release --test bench_o3 -- --ignored --nocapture

     # spacy-resf-ml ArcEager/BiluoPushDown 탐욕·빔 상태 전이 처리량 벤치마크 (3건)
     cargo test -p spacy-resf-ml --release --test bench_o3_parser -- --ignored --nocapture
     ```

---

## 14. 본체·위성·감사·패키징·릴리스·커뮤니티 아카이브 아크 완결 현황, 이연 항목 현황, 및 지원 경계

### 14-1. spaCy 본체 6개 아크, 위성 확장 5개 아크, `audit-cleanup`, `pkg-docs`, `release`, `lang-archive`, 및 `community-release` 아크(19개 멤버) 최종 완결 현황

프로젝트는 spaCy 본체 6개 아크(총 16개 페이즈)에 걸쳐 기반 계층부터 텐서·핵심 문서 컨테이너·언어/토크나이저·규칙 매칭/파이프라인·경량 `thinc` 및 신경망 추론/가속·7계층 학습/평가/사전학습·`displacy` 시각화·순수 Rust CLI까지 본체 전 계층을 단방향 안전 Rust 아키텍처로 완결했습니다. 이어서 위성 확장 로드맵 5개 아크(`sat-bridge`, `sat-layout`, `sat-experimental`, `sat-transformers`, `sat-llm`)로 18개 워크스페이스 멤버를 구축하고, `audit-cleanup`(`audit-cleanup-1`, `audit-cleanup-2`), `pkg-docs`(`pkg-docs-1`, `pkg-docs-2`), 및 `release`(`release-1`)를 거쳐 17개 배포 크레이트의 `crates.io` `v1.0.0` 공식 게시와 `docs.rs` 17/17 첫 빌드 성공을 완수했습니다. 그 위에 `lang-archive`(`lang-archive-1`, `lang-archive-2`)를 통해 본체 10종·외부 81종 순수 MIT 격리를 1바이트도 변경하지 않은 채 19번째 독립 배포 MIT 위성 `crates/spacy-community-pipeline`(`spacy-resf-community-pipeline`), `FORBIDDEN_EXTERNAL_CRATES` 17종(`"morpheme_segmentation"` 차단), `spacy-resf download --community` 탐색·필터링·스트리밍 FIPS 180-4 SHA-256 사전 검증·`community-segmenters` 피처, `community-models/recipes/` 8개 언어 경량 클린룸 레시피, 및 `community-models-v1` 13개 언어 14종 하이브리드 CPU 파이프라인 아카이브 등재·2층 검증·공개 문서 동기화를 완료한 뒤, `community-release`(`community-release-1`)에서 무변경 16개 크레이트의 `1.0.0`을 유지한 채 `spacy-resf-community-pipeline` `1.0.0` 신규 등록과 `spacy-resf-cli` `1.1.0` 소수 버전 승격 배포, 실인덱스 클린 스모크·CLI `--locked` 2구성 실설치, `docs.rs` 2/2 첫 빌드 성공(`6311827`, `6311832`), 및 크레이트별 주석 태그 2종(`spacy-resf-community-pipeline-v1.0.0`, `spacy-resf-cli-v1.1.0`)까지 전량 완결했습니다.

| 아크 | 페이즈 구성 | 핵심 크레이트 및 산출물 | 관련 원장 범위 | 상태 |
|---|---|---|---|---|
| `infra` | `infra-1`, `infra-2` | `spacy-infra`, `xtask`, `SpacyError`, MurmurHash, `PreshMap`/`BloomFilter`, `serde`, `Registry`/`RegistryHub`, `.cfg` `Config` | `F-1`~`F-2`, `DQ-1`~`DQ-27`, 기각 3종 | 완료 |
| `core` | `core-1`, `core-2` | `spacy-core`, 1~3계층 도메인 상수, `StringStore`, `Lexeme`, `Morphology`, `Lookups`, `Vocab`, `Doc`/`Token`/`Span`/`Retokenizer`/`Underscore`/`DocBin` | `DQ-28`~`DQ-57`, `O-1(닫힘)` | 완료 |
| `language` | `language-1`, `language-2` | `spacy-language`, `tracing` 진단 파사드, `LanguageDefaults`/`xx`, `fancy-regex` `Tokenizer`, `pipe_analysis`, `Pipe`/`FactoryRegistry`, `Language` 병렬·직렬화 | `DQ-58`~`DQ-84`, `O-2(닫힘)` | 완료 |
| `rules` | `rules-1`, `rules-2` | `spacy-rules`, `Matcher`/`PhraseMatcher`/`DependencyMatcher`, `KnowledgeBase`/`InMemoryLookupKB`, 규칙 파이프 7종, `lookups`, `LANG_ALIASES`·`en` | `DQ-85`~`DQ-111` | 완료 |
| `ml` | `ml-1`~`ml-4` | `spacy-tensor`(`msgpack_numpy`/`.npy`/`Ops`/`CpuOps`/`CudaOps`/`AppleOps`), `spacy-ml`(`thinc` 코어, `spacy.ml`, 상태 전이 엔진, 21종 내장 팩토리, `spacy::load`, `set_pipeline_ops`) | `DQ-112`~`DQ-174`, `O-3(닫힘)`, `O-4(닫힘)` | 완료 |
| `training` | `training-1`~`training-4` | `spacy-training`(확장 트레이트 5종, `Alignment`/`Example`/`Corpus`/`Scorer`, `Schedule`/`Optimizer`, 21종 학습·동적 오라클, `init_nlp`/`train`/`ConsoleLogger`/`pretrain`), `spacy-displacy`, `spacy-cli` 16종, 5단계 `spacy::load` | `DQ-175`~`DQ-229` | 완료 |
| `sat-bridge` | `sat-bridge-1`, `sat-bridge-2` | `DocTokenizer` 교체 경계, `spacy-alignments`, `xtask check-isolation` 6단계 CI, 독립 MIT 위성 `spacy-udpipe`(`udpipe-resf 1.0`) 및 `spacy-stanza`(`stanza-resf 1.0`), 2층 하류 연계 통합 검증 | `DQ-230`~`DQ-249` | 완료 |
| `sat-layout` | `sat-layout-1` | 독립 MIT 위성 `spacy-layout`(`docling 2.100`, 기본 선언적 + 선택적 `pdf`), 순수 Rust 레이아웃·표 모델 6종, `Vocab` `ExtensionRegistry` 7종 및 `LayoutDocExt`/`LayoutSpanExt`, `SpacyLayout`·`pipe`·`DocBin` 왕복, 2층 통합 검증 | `DQ-250`~`DQ-260` | 완료 |
| `sat-experimental` | `sat-experimental-1`, `sat-experimental-2` | 본체 위성 호환 가산 훅(`spacy-ml`·`spacy-training`), 독립 MIT 위성 `spacy-experimental`(신규 외부 크레이트 0건, 8종 팩토리·5종 아키텍처·7종 `@layers`·7종 `@misc`·8종 `@scorers`: 문자 토크나이저군·`SpanFinder`·Biaffine/MST·상호참조 `CoreferenceResolver`/`SpanResolver`/`SpanCleaner`, `cuda`/`apple-accelerate` 전달), 3축 오프라인 통합 검증 | `DQ-261`~`DQ-282` | 완료 |
| `sat-transformers` | `sat-transformers-1`~`sat-transformers-3` | `spacy-training` 3종 최소 가산 훅(`train_loop.rs` 무변경), `xtask check-isolation` 확장 블랙리스트, 독립 MIT 위성 `spacy-transformers`(`candle-core`/`candle-nn 0.11`·`tokenizers 0.23`·`safetensors 0.8`·선택적 `hf-hub 0.4` 격리, 5종 인코더 백본, 4종 토크나이저·정렬·풀링·`Doc._.trf_data`, `Transformer`/`CuratedTransformer`/`TrfListenerChannel` 미세조정, 양대 아키텍처군·보조 레지스트리, 경량 `hf_text_pipe`/`hf_token_pipe`, 3종 명시적 등록, 2층 교차 호환 검증) | `DQ-283`~`DQ-316` | 완료 |
| `sat-llm` | `sat-llm-1`, `sat-llm-2` | `xtask check-isolation` `minijinja` 블랙리스트(외부 16종), 독립 MIT 위성 `spacy-llm`(`minijinja 3.1` + 선택적 `rest`/`hf` 격리, 16종 내장 `.jinja`, `FileReader`/`FewShotReader`/정규화기, `BuiltinTaskCore`/`LabelledTaskCore`/`SpanTaskCore`/샤딩, 결정론적 `LlmCache`, 4모듈 백엔드[Mock·REST 46종·HF 6종·External], `LLMWrapper`, 전체 11종 태스크군[`"llm_tasks"` 18종], 6종 확장/`LlmDocExt`, `KnowledgeBase`·`ScorablePipe` 평가 연동, 5종 네임스페이스 전수 레지스트리, 2층 검증) | `DQ-317`~`DQ-344` | 완료 |
| `audit-cleanup` | `audit-cleanup-1`, `audit-cleanup-2` | 미실시 3개 위성 의존성 감사(`spacy-experimental` 미사용 `serde` 제거), 본체 가산 훅 10종 `v1.0.0` 동결, 전역 프로덕션 안전성·위생 11개 항목 0건 달성, `spacy-displacy::serve`·`spacy-cli` HTTP/아카이브·`DocBin`/`safetensors`/CoNLL-U 안전성 상한 보강, 17개 배포 크레이트 오프라인 E2E 보강, 선택 피처 8종 및 `#[ignore]` 26건 1:1 정비, `docs/architecture.md` 18개 멤버 일괄 갱신 | `DQ-345`~`DQ-355` | 완료 |
| `pkg-docs` | `pkg-docs-1`, `pkg-docs-2` | 17개 배포 크레이트 `spacy-resf`/`spacy-resf-*` `v1.0.0` 개명(`[lib] name`·`crates/spacy-*` 보존)·`spacy-resf` CLI 바이너리 전환, `xtask check-isolation` 동기화, `[workspace.lints]`(`missing_docs = "deny"`, `broken_intra_doc_links = "deny"`)·`[package.metadata.docs.rs]` 이식 피처 9종·17개 `include`/`readme` 화이트리스트, 17개 크레이트 영문 Rustdoc(내부 표지 922→0 정화)·오프라인 Doc-test 55+3건, 공개 문서 세트(루트 `README.md` 9단 + 검증 매트릭스, 하위 16종 `README.md` 4단 통일 및 제3자 라이선스 고지, `CHANGELOG.md`, 오프라인 `examples/` 3종), 출고 전 6대 문서 감사 0건, 크로스 타깃 2종·`docs.rs` 2종·선택 피처 8종·6단계 CI 전량 통과 | `DQ-356`~`DQ-369` | 완료 |
| `release` | `release-1` | 독립 배포 위성 6종 MIT `LICENSE` 동봉·`include` `"/LICENSE"` 정렬 및 본체 하위 9종·CLI 형제 선례 정렬(`DQ-370`), 17개 `.crate` 아카이브(`< 10 MiB`, 합계 `1,532.7 KiB`, 비배포 누출 0건)·`cargo publish --workspace --dry-run` 전량 통과, 배포 전/후 클린 외부 소비자 스모크 A/B/C 및 `cargo install spacy-resf-cli --version 1.0.0 --locked` 통과, 9단계 단방향 DAG 순차 `crates.io` `1.0.0` 17/17 게시 및 Sparse 인덱스 반영, `docs.rs` 17/17 첫 빌드 성공(`5876610`~`5878086`), `v1.0.0` 주석 태그(`64d1e2b2f05979b383a76fa7b15d4acfb2d09051`) 부착·원격 푸시, 및 프로젝트 `v1.0.0` 공식 종결 | `DQ-370` | 완료 |
| `lang-archive` | `lang-archive-1`, `lang-archive-2` | 19번째 독립 MIT 위성 `spacy-community-pipeline`(`default = []` 순수 MIT, `morpheme_segmentation v1.1.0` 선택 피처 격리, 루트 `[patch.crates-io]` 본체 4종 단일화, `Cargo.lock` 고유 외부 486종), `xtask check-isolation` `morpheme_segmentation` 블랙리스트(외부 17종), 순수 안전 Rust FIPS 180-4 SHA-256·`CommunityRegistry`·5단계 위임 로더, `spacy-resf download --community` 탐색·4축 필터·스트리밍 SHA-256 사전 검증·`community-segmenters` 피처 및 오프라인 E2E, `community-models/recipes/` 8개 언어 클린룸 레시피, `community-models-v1` 13개 언어 14종 아카이브 Release 호스팅·`registry.json`/`bundled_registry.json` 정식 등재·`real_models_smoke.rs`(`#[ignore]` 2건, 워크스페이스 전체 `#[ignore]` 28건), 및 `docs/architecture.md`·공개 문서 동기화·6대 감사 | `DQ-371`~`DQ-387`, `O-5`~`O-6(살아 있음)` | 완료 |
| `community-release` | `community-release-1` | 무변경 16개 크레이트 `1.0.0` 보존 아래 `spacy-resf-community-pipeline` `1.0.0`(`48.7 KiB`) 신규 등록 및 `spacy-resf-cli` `1.1.0`(`93.1 KiB`) 독립 소수 버전 승격, `CHANGELOG.md` `[1.1.0] - 2027-01-01`(`## [1.0.0]` 원형 보존)·공개 `README.md` 설치 버전 동기화·`Cargo.lock` yanked `serde` 3종 `1.0.230` 표적 패치(고유 외부 486종 불변·yanked 0건), 배포 전/후 실인덱스 클린 소비자 스모크 A/B 및 `cargo install spacy-resf-cli --version 1.1.0 --locked`(기본 + `--features community-segmenters`) 실설치 통과, 2단계 단방향 DAG 순차 `crates.io` 정식 게시, `docs.rs` 2/2 첫 빌드 성공(`6311827`, `6311832`), 및 크레이트별 주석 태그 2종(`spacy-resf-community-pipeline-v1.0.0`, `spacy-resf-cli-v1.1.0` → `c1225703d332e58f25848dc27c95383bdf28378f`) 부착·원격 푸시 | `DQ-388` | 완료 |

### 14-2. 이연 항목 현황 (`docs/decisions/deferred.json`, 총 6건: 닫힘 4건 · 살아 있음 2건)

초기 `infra-1`에서 등재한 4건의 이연 항목(`O-1`~`O-4`)은 각 해당 아크에서 실구현 또는 실측 근거를 확보하여 모두 공식 종결했으며, `lang-archive-1`에서 CPU 하이브리드 커뮤니티 아카이브 범위 밖으로 분리한 2건(`O-5`, `O-6`)이 살아 있는 조건부 이연 항목으로 관리됩니다.

| ID | 제목 | 현재 상태 | 처분 또는 재개 조건 요약 |
|---|---|---|---|
| `O-1` | Python spaCy 에러 코드 체계 매핑 도입 | **닫힘 (소비)** | `core-1`에서 `DQ-29`(`SpacyError::Domain`, `code()`)로 소비하여 공식 종료했습니다. |
| `O-2` | `tracing` 기반 구조화 로깅 도입 | **닫힘 (소비)** | `language-1`에서 `DQ-59`(`tracing` 파사드 및 `[W###]` 구조화 진단 헬퍼, 구독자 미포함)로 소비해 전 라이브러리 계층에서 실사용합니다. |
| `O-3` | 외부 아레나 할당기(`bumpalo` 등) 도입 여부 재검토 | **닫힘** | `core-2`(`4.21M tok/s`, `DQ-56`)와 `ml-3` 상태 전이 릴리스 벤치마크(`ArcEager` `5.98M tok/s`·`BiluoPushDown` `5.88M tok/s`, 탐욕 `w=1` 할당 비중 `0.73%`, `DQ-145`) 실측이 기준치를 크게 상회함에 따라 외부 아레나 할당기 미도입으로 공식 종결했습니다. |
| `O-4` | `srsly` `msgpack_numpy` 바이너리 확장 타입 지원 | **닫힘 (소비)** | `ml-1`에서 `spacy_tensor::msgpack_numpy`와 순수 Rust `.npy` 코덱(`DQ-115`, `DQ-116`)으로 소비하여 `Vectors`, `Doc`/`DocBin` 텐서, `InMemoryLookupKB` 엔티티 벡터, 및 Thinc 모델 가중치 직렬화를 완결했습니다. |
| `O-5` | 2차 트랜스포머 기반 커뮤니티 모델군(`he` 및 각 언어 `_trf`) 편입 이연 | **살아 있음** | `he_ner_news_trf`(HebSpacy), `sk_dep_web_md`(SlovakBERT), 및 각 언어 `_trf` 변형은 PyTorch `.bin` 가중치의 `safetensors` 무손실 변환 절차와 `spacy-resf-transformers` 오프라인 추론 패리티 검증을 다루는 후속 트랜스포머 커뮤니티 아크 개막 시 재개합니다. |
| `O-6` | 제외 언어군 3종(`lv`, `grc`, `bn`) 커뮤니티 모델 편입 이연 | **살아 있음** | `lv`(CPU 표준 모델 확보 또는 트랜스포머 커뮤니티 아크 개막 시), `grc`(`morpheme_segmentation` 고대 그리스어 규칙팩·사전 추가 시), `bn`(명시적 라이선스를 갖춘 공식 UD 학습 트리뱅크 공개 시) 선결 조건이 충족될 때 재개합니다. |

### 14-3. `v1.0.0` 의도적 비목표 지원 경계 5개 분류 및 `v1.0.0` 공식 출시 기준선 (`DQ-347`, `DQ-354`, `DQ-368`, `DQ-370`)

본체 6개 아크, 위성 확장 로드맵 5개 아크(`sat-bridge`, `sat-layout`, `sat-experimental`, `sat-transformers`, `sat-llm`), 출고 전 감사 아크(`audit-cleanup`), v1.0.0 패키징·`docs.rs`·공개 문서 아크(`pkg-docs`), 그리고 최종 릴리스 아크(`release`)의 출시 검증 기준선은 아래 5개 의도적 비목표(non-goals) 지원 경계를 영구 유지합니다.

1. **생태계 보조 도구 분리**: 별도 워크플로·외부 로거·터미널 장식·레거시 호환 패키지(`weasel`/`spacy project`, `wasabi`, `spacy-loggers`, `spacy-legacy`)는 워크스페이스 범위에 포함하지 않으며, 본체 내장 `ConsoleLogger`와 `CliIo`로 대체합니다(`DQ-208`, `DQ-219`).
2. **루트 본체의 `xx`·`en` 외 개별 언어 규칙팩 및 `spacy-lookups-data` 정적 내장 제외**: 루트 `spacy-resf` 본체에는 `xx`와 `en` 언어 규칙 및 `LANG_ALIASES`(73개 정규 코드, 94개 별칭) 라우팅과 외부 사전 적재 경계(`spacy_rules::lookups`)만 내장하여 본체 10종·전이적 일반 외부 81종의 순수 MIT 격리를 보존합니다. 추가 다국어 규칙팩과 형태소·사전 분절기는 본체를 오염시키지 않고 독립 위성 `spacy-resf-community-pipeline`의 `LanguageRegistry`·`RegistryHub` 명시적 주입 경로로 확장합니다(`DQ-108`, `DQ-109`, `DQ-371`~`DQ-373`).
3. **Python 런타임 종속 기능 영구 제외**: 임의 바이트코드 실행 위험이 있는 Python `pickle`(PyTorch `.bin`/`.pt`/`.pth`/`.pkl`/`.pickle` 포함), `catalogue` `entry_points` 런타임 자동 스캔, 함수 시그니처 리플렉션 기반 `fill_config`, 동적 Python 코드 실행 플래그 `--code`/`-c`, Python wheel 패키징 `--build wheel`, 및 Python `LangChain` 래퍼(`spacy.CallLangChain.v1`)는 명시적 `SpacyError` 거부로 영구 제외합니다(`rej:pickle-serialization`, `rej:catalogue-entry-points`, `rej:reflection-fill-config`, `DQ-220`, `DQ-224`, `DQ-325`, `DQ-347`).
4. **자체 대형 생성형 로컬 Causal LM 추론 엔진 제외**: `crates/spacy-llm`의 `hf` 피처는 로컬 Hugging Face `safetensors` 디렉터리 안전 검증·`tokenizers` 어댑터·호출자 구현 `LocalTextGenerator` 경계를 제공하며, 자체 대형 생성형 로컬 Causal LM 추론 런타임 구현은 비목표로 분리합니다(`DQ-325`, `DQ-330`).
5. **기본 빌드(`default = []`) 분리 선택적 피처 경계**: 기본 빌드는 전 크레이트에서 순수 안전 Rust(`unsafe` 0건) 및 순수 MIT CPU 전용 실행을 보장하며, 하드웨어 가속(`cuda`, `apple-accelerate`, `candle-cuda`, `candle-metal`, `candle-accelerate`), 외부 런타임·네트워크·모델 로더(`pdf`, `hub`, `rest`, `hf`), 및 다국어 형태소 분절기·내장 사전(`segmenter`, `bundled-dicts`, `lang-*`, `community-segmenters`)은 모두 선택적 Cargo 피처로 엄격히 분리합니다(`DQ-160`, `DQ-250`, `DQ-283`, `DQ-317`, `DQ-353`, `DQ-372`, `DQ-378`).

**프로젝트 `v1.0.0` 공식 출시 기록 (`release-1`, `2026-12-17`, `DQ-370`)**:
- **배포 완료 및 원격 기준선**: 초기 17개 배포 크레이트(`spacy-resf`, 본체 하위 9종, 초기 독립 배포 위성 6종, `spacy-resf-cli`) 전량이 9단계 단방향 DAG 순서대로 `crates.io` `1.0.0`에 게시(`2026-12-17T04:44:09Z` ~ `2026-12-17T06:36:43Z`)되고 Sparse 인덱스에 반영되었으며, 순수 `crates.io` `1.0.0` 사후 스모크 A/B/C와 `cargo install spacy-resf-cli --version 1.0.0 --locked` 실설치·실행 및 `docs.rs` 17/17 첫 빌드 성공(빌드 ID `5876610`~`5878086`)을 완수했습니다(주석 태그 `v1.0.0` → 게시 커밋 `64d1e2b2f05979b383a76fa7b15d4acfb2d09051`).

### 14-4. `lang-archive` 13개 언어 14종 하이브리드 커뮤니티 파이프라인 아카이브 편입 현황 및 공식 종결 결산 (`DQ-371`~`DQ-387`)

`lang-archive` 아크(`lang-archive-1`, `lang-archive-2`)는 4대 호환성 게이트(spaCy `3.8` 비-pickle 와이어 포맷, 순수 Rust `spacy-resf` 등록 아키텍처·팩토리 적합성, `morpheme_segmentation v1.1.0` 토큰 경계 정합성, 및 SPDX 라이선스·출처 명확성) 실측 결과에 따라 업스트림 공개 모델을 결정론적 `.tar.gz`로 재패키징한 미러링 5개 언어 6종과 공식 UD `r2.19` 트리뱅크(+ 태국어 `ThaiNER` `1.3`)에서 자체 학습·재패키징한 클린룸 8개 언어 8종(총 13개 언어 14종)을 `community-models/registry.json`과 `community-models-v1` GitHub Release에 정식 등재하여 완결했습니다.

| 모델 ID | 언어 | 기원 | 파이프라인 컴포넌트 | `ner` 포함 여부 | 토크나이저 백엔드 (`granularity`) | SPDX 라이선스 | `commercial_use` | 압축 크기 |
|---|---|---|---|---|---|---|---|---:|
| `ar_dep_news_sm-1.0.0` | 아랍어 (`ar`) | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | 미포함 (구문 전용) | `morpheme_segmenter` (Archetype B, `clitic_split`) | `CC-BY-NC-SA-3.0` | `false` (`-NC` 제한) | `8,622,192` B |
| `bg_news_lg-3.8.0` | 불가리아어 (`bg`) | `mirrored` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | 포함 | `native_rule_pack` (Archetype A, `null`) | `CC-BY-NC-SA-3.0` | `false` (`-NC` 제한) | `256,888,703` B |
| `cs_core_news_sm-0.2.1` | 체코어 (`cs`) | `mirrored` | `tok2vec`, `morphologizer`, `parser`, `trainable_lemmatizer`, `ner` | 포함 | `native_rule_pack` (Archetype A, `null`) | `CC-BY-NC-SA-3.0` | `false` (`-NC` 제한) | `10,913,268` B |
| `fa_core_news_md-3.8.0` | 페르시아어 (`fa`) | `mirrored` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | 포함 | `morpheme_segmenter` (Archetype B, `word_with_morph`) | `CC-BY-SA-4.0` | `true` | `67,915,222` B |
| `fa_core_news_sm-3.8.0` | 페르시아어 (`fa`) | `mirrored` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | 포함 | `morpheme_segmenter` (Archetype B, `word_with_morph`) | `CC-BY-SA-4.0` | `true` | `13,492,248` B |
| `hu_dep_news_sm-1.0.0` | 헝가리어 (`hu`) | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | 미포함 (구문 전용) | `morpheme_segmenter` (Archetype B, `word_with_morph`) | `CC-BY-NC-SA-3.0` | `false` (`-NC` 제한) | `7,497,808` B |
| `id_dep_news_sm-1.0.0` | 인도네시아어 (`id`) | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | 미포함 (구문 전용) | `morpheme_segmenter` (Archetype B, `clitic_split`) | `CC-BY-SA-4.0` | `true` | `7,438,060` B |
| `la_dep_news_sm-1.0.0` | 라틴어 (`la`) | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | 미포함 (구문 전용) | `native_rule_pack` (Archetype A, `null`) | `CC-BY-SA-4.0` | `true` | `8,249,734` B |
| `sk_dep_news_sm-1.0.0` | 슬로바키아어 (`sk`) | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | 미포함 (구문 전용) | `native_rule_pack` (Archetype A, `null`) | `CC-BY-SA-4.0` | `true` | `8,529,632` B |
| `th_core_news_sm-1.0.0` | 태국어 (`th`) | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | 포함 | `morpheme_segmenter` (Archetype C, `word_with_morph`) | `CC-BY-SA-4.0 AND CC-BY-3.0` | `true` | `12,974,427` B |
| `tl_calamancy_md-0.2.0` | 타갈로그어 (`tl`) | `mirrored` | `tok2vec`, `trainable_lemmatizer`, `tagger`, `morphologizer`, `parser`, `ner` | 포함 | `morpheme_segmenter` (Archetype B, `word_with_morph`) | `MIT AND GPL-3.0-only AND CC-BY-NC-SA-4.0` | `false` (`-NC` 제한) | `212,375,026` B |
| `tr_core_news_md-3.4.2` | 튀르키예어 (`tr`) | `mirrored` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`, `ner` | 포함 | `morpheme_segmenter` (Archetype B, `word_with_morph`) | `CC-BY-SA-4.0` | `true` | `154,873,017` B |
| `ur_dep_news_sm-1.0.0` | 우르두어 (`ur`) | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | 미포함 (구문 전용) | `morpheme_segmenter` (Archetype B, `word_with_morph`) | `CC-BY-NC-SA-4.0` | `false` (`-NC` 제한) | `7,706,628` B |
| `vi_dep_news_sm-1.0.0` | 베트남어 (`vi`) | `cleanroom` | `tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser` | 미포함 (구문 전용) | `morpheme_segmenter` (Archetype C, `word_with_morph`) | `CC-BY-SA-4.0` | `true` | `7,192,818` B |

- **7개 구문 전용 클린룸 모델의 `ner` 미포함 사실 및 대안**: `ar_dep_news_sm`, `hu_dep_news_sm`, `id_dep_news_sm`, `la_dep_news_sm`, `sk_dep_news_sm`, `ur_dep_news_sm`, `vi_dep_news_sm` 7종은 공식 UD 트리뱅크가 개체명 스팬 주석을 수록하지 않고 제3자 실버 코퍼스의 라이선스 미확증 및 도메인·분절 경계 편향을 배제하는 원칙에 따라 구문 5종 컴포넌트(`tok2vec`, `tagger`, `morphologizer`, `trainable_lemmatizer`, `parser`)만 포함합니다. 통계적 `ner`가 포함된 7종 모델(미러링 6종 + `th_core_news_sm`)은 `spacy-resf download --community --list --component ner`로 조회할 수 있으며, 구문 전용 모델 언어에서 개체 추출이 필요한 경우 하류에 규칙 기반 `EntityRuler`(`spacy-resf-rules`) 또는 `spacy-resf-llm` NER 태스크(`spacy.NER.v1`~`v3`)를 결합합니다.
- **6종 `-NC` 비상업 라이선스 제한 명시**: 등재된 14종 중 6종(`ar_dep_news_sm`, `bg_news_lg`, `cs_core_news_sm`, `hu_dep_news_sm`, `tl_calamancy_md`, `ur_dep_news_sm`)은 업스트림 트리뱅크 또는 모델 가중치의 `-NC` 조항에 따라 `commercial_use: false`로 엄격히 분류되며, 상업적 이용이 허용되는 8종은 `spacy-resf download --community --list --commercial-only`로 필터링할 수 있습니다.
- **`lang-archive` 아크 공식 종결 기준선**: 워크스페이스 **19개 멤버**(배포 대상 18종 + 비배포 `xtask`), 결정 원장 `DQ-387` 시점 총 398건(`미전사분: 0`), `FORBIDDEN_EXTERNAL_CRATES` **17종**, 루트 `spacy-resf` 본체 **10종**·전이적 일반 외부 **81종** 불변, `Cargo.lock` 고유 외부 **486종**, `#[ignore]` 실환경·벤치마크 스위트 **28건** 1:1 정합, 및 14/14 원격 HTTP 200·스트리밍 SHA-256·실모델 추론 검증 통과 상태로 `lang-archive` 아크를 완결했습니다.
- **`community-release` 아크 공식 종결 및 배포 기준선 (`community-release-1`, `2027-01-01`, `DQ-388`)**: 게시 커밋 `PUBLISH_COMMIT_SHA = c1225703d332e58f25848dc27c95383bdf28378f`에서 2단계 단방향 DAG 순서대로 `spacy-resf-community-pipeline` `1.0.0`(`2026-12-31T17:12:11Z`)과 `spacy-resf-cli` `1.1.0`(`2026-12-31T17:12:31Z`)을 `crates.io`에 정식 게시하고 Sparse 인덱스 반영·사후 실인덱스 클린 스모크 A-1/A-2·`cargo install spacy-resf-cli --version 1.1.0 --locked`(기본 및 `--features community-segmenters`, yanked 경고 0건) 실설치·`docs.rs` 2/2 첫 빌드 성공(빌드 ID `6311827`, `6311832`)·크레이트별 주석 태그 2종(`spacy-resf-community-pipeline-v1.0.0` [`01b0ee98ade6959d66a4b72cf362a419d897e0ae`], `spacy-resf-cli-v1.1.0` [`676cbe0d4352c3119216d202756c55d7829ada08`]) 원격 푸시를 완수하여, 배포 대상 18종 전량 `crates.io` 게시 및 `docs.rs` 18/18 빌드 성공, 결정 원장 총 **399건**(`invariants` 2건 [`F-1`~`F-2`], `decisions` 388건 [`DQ-1`~`DQ-388`], `deferred` 6건 [닫힘 4건 `O-1`~`O-4`, 살아 있음 2건 `O-5`~`O-6`], `rejected` 3건, `glossary` 0건, **`미전사분: 0`**), `DD:` 표지 **829건**(`examples/*.rs` 3건 포함 총 **832건**), 루트 `spacy-resf` 본체 **10종**·전이적 일반 외부 **81종** 불변, `Cargo.lock` 고유 외부 **486종**(yanked **0건**) 상태로 **`community-release` 아크를 공식 종결**합니다.
