//! Core integer type aliases matching Python spaCy's `typedefs.pxd`.
//!
//! Open-ended string hashes, symbol identifiers, attribute codes, and 64-bit
//! lexical flag bitfields share `u64` representation for zero-overhead parity
//! with Python spaCy.

// DD:DQ-30 — Use u64 aliases for open-ended hashes and symbol identifiers.
// DD:DQ-31 — Establish core-1 common integer aliases matching typedefs.pxd.

/// 64-bit string hash identifier (`hash_t` in Python spaCy).
pub type HashId = u64;

/// 64-bit reserved symbol identifier (`symbol_t` / `attr_t` in Python spaCy).
pub type SymbolId = u64;

/// 64-bit token or lexeme attribute identifier (`attr_t` in Python spaCy).
pub type AttrT = u64;

/// 64-bit lexical boolean flag bitmask (`flags_t` in Python spaCy).
pub type FlagsT = u64;
