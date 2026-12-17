# spacy-resf-tensor

Deterministic dense, ragged, and padded tensor types, wire-compatible `msgpack_numpy` and `.npy` codecs, and object-safe CPU/CUDA/Accelerate linear algebra backends (`Ops`) for [`spacy-resf`](https://github.com/luxiant/spacy).

Most users should depend on `spacy-resf` directly unless they require only the tensor and linear algebra layer.

## Usage

```toml
[dependencies]
spacy-resf-tensor = "1.0"
```

```rust
use spacy_tensor::{CpuOps, Floats2d, Ops};

fn main() -> spacy_infra::error::Result<()> {
    let ops = CpuOps::new();
    let a = Floats2d::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
    let b = Floats2d::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0])?;
    let c = ops.gemm(&a, &b, false, false)?;
    assert_eq!(c.as_slice()?, &[19.0, 22.0, 43.0, 50.0]);
    Ok(())
}
```

## Feature Flags

| Feature | Default | Description |
| --- | --- | --- |
| `default` | Yes | Pure safe Rust CPU backend (`CpuOps`) backed by `faer` |
| `cuda` | No | Optional NVIDIA CUDA backend (`CudaOps`) via dynamic `cudarc` loading |
| `apple-accelerate` | No | Optional macOS Apple Accelerate CBLAS/AMX backend (`AppleOps`) |

## License

Licensed under `MIT`. See the root [LICENSE](https://github.com/luxiant/spacy/blob/main/LICENSE) for details.
