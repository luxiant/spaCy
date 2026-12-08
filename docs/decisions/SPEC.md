# 결정 원장 스키마 명세 (`SPEC.md`)

이 문서는 `docs/decisions/` 아래에 배치하는 결정 원장 레지스터 5종의 JSON 스키마, 식별자 형식, 전역 불변식, 그리고 병합·검증 계약을 규정합니다(`DQ-5`, `DQ-6`).

---

## 1. 공통 최상위 JSON 구조

모든 레지스터 파일은 아래의 공통 최상위 JSON 객체 구조를 따라야 합니다.

```json
{
  "register": "<레지스터 이름>",
  "schema_version": "1.0",
  "entries": []
}
```

- `register`: 파일 이름과 1:1로 대응하는 레지스터 식별 문자열입니다(`"invariants"`, `"decisions"`, `"deferred"`, `"rejected"`, `"glossary"` 중 하나).
- `schema_version`: 스키마 버전 문자열이며, 현재 정본 버전은 `"1.0"`입니다.
- `entries`: 해당 레지스터에 수록된 항목 객체의 배열입니다.

---

## 2. 레지스터별 필수 필드와 ID 정규식

각 레지스터 파일의 `entries` 배열에 포함되는 모든 항목은 아래 표의 ID 정규식과 필수 필드를 충족해야 합니다.

| 파일 경로 | `register` 값 | ID 정규식 | 필수 필드 | 허용 어휘 및 타입 제약 |
|---|---|---|---|---|
| `docs/decisions/invariants.json` | `"invariants"` | `^F-[1-9][0-9]*$` | `id`, `title`, `statement`, `basis`, `source` | 모든 필수 필드는 비어 있지 않은 문자열이어야 합니다. |
| `docs/decisions/decisions.json` | `"decisions"` | `^DQ-[1-9][0-9]*$` | `id`, `title`, `statement`, `basis`, `source`, `status` | `status`는 `"active"`, `"superseded"`, `"deprecated"` 중 하나여야 합니다. |
| `docs/decisions/deferred.json` | `"deferred"` | `^O-[1-9][0-9]*$` | `id`, `title`, `reason`, `reopen_trigger`, `state`, `source` | `state`는 `"살아 있음"`, `"발화"`, `"닫힘"` 중 하나여야 합니다. |
| `docs/decisions/rejected.json` | `"rejected"` | `^rej:[a-z0-9]+(?:-[a-z0-9]+)*$` | `id`, `title`, `killing_reason`, `reopen_trigger`, `source` | `reopen_trigger`는 문자열 또는 `null`(`string \| null`)이어야 합니다. |
| `docs/decisions/glossary.json` | `"glossary"` | `^term:[a-z0-9]+(?:-[a-z0-9]+)*$` | `id`, `term`, `definition`, `source` | 모든 필수 필드는 비어 있지 않은 문자열이어야 합니다. |

---

## 3. 전역 불변식

1. **전역 ID 유일성**: 5종 레지스터 파일 전체를 합친 범위에서 모든 항목의 `id` 값은 중복 없이 고유해야 합니다.
2. **출처(`source`) 형식**: 모든 항목의 `source` 필드는 `<아크>-<n> (YYYY-MM-DD)` 형식을 따라야 합니다(예: `infra-1 (2026-12-09)`).
3. **닫힌 이연 항목의 보존**: `deferred.json`에서 상태가 `"닫힘"`으로 전환된 항목이라도 배열에서 삭제하지 않고 상태를 갱신해 참조 무결성을 유지합니다.
4. **수록 원칙**: 결정 원장에는 리포지토리 코드에 직접 반영되는 설계 결정, 불변식, 이연, 기각, 용어만 수록하며, 코드에 직접 반영되지 않는 절차·운영 사안은 원장에 등재하지 않습니다.

---

## 4. 병합 및 검증 계약

### 4.1. `ENTRY_CARD_<아크>_<n>.json` 병합 계약

- 페이즈에서 원장에 신규 항목을 추가하거나 기존 항목을 수정할 때는 리포지토리 루트의 `ENTRY_CARD_<아크>_<n>.json` 문면 전량을 임의 수정 없이 전사합니다.
- 병합은 최상위 키 `new`를 먼저 반영한 뒤 `amend`를 배열 순서대로 적용합니다(`new` -> `amend`).
- `amend`의 동사는 `append`, `set`, `remove` 세 가지이며, `set`과 `remove`는 승인 결정 ID 배열(`authorizes`)을 필수로 포함합니다.
- 병합 과정에서 항목 하나라도 스키마나 일치 조건에 어긋나면 건너뛰지 않고 병합 전체를 중단합니다.
- 병합과 등가 검증이 완료되면 리포지토리 루트의 `ENTRY_CARD_<아크>_<n>.json` 파일을 삭제하여 동일 문면이 두 곳에 중복으로 남지 않게 합니다.

### 4.2. `cargo xtask check-ledger` 기계적 검증 계약

워크스페이스 내부의 순수 Rust 검증기인 `cargo xtask check-ledger`는 아래 항목을 기계적으로 강제하며, 위반이 1건이라도 발견되면 0이 아닌 종료 코드로 실패합니다.

1. `docs/decisions/` 아래 5종 레지스터 파일의 존재 여부와 공통 최상위 JSON 구조(`register`, `schema_version`, `entries`) 일치 여부
2. 각 레지스터별 필수 필드 존재 여부, 타입 제약(`reopen_trigger`의 `string | null` 포함), ID 정규식 일치 여부, 허용 `status` 및 `state` 어휘 일치 여부
3. 5종 레지스터 전체의 전역 `id` 유일성 및 `source` 형식(`<아크>-<n> (YYYY-MM-DD)`) 일치 여부
4. `src/` 및 `crates/` 하위 모든 `.rs` 소스 파일의 `// DD:<ID>` 표지가 5종 레지스터에 실재하는 `id`를 가리키는지 여부(미존재 ID 참조 시 실패)
