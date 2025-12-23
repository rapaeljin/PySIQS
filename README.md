# Self-Initializing Quadratic Sieve (SIQS) — Python Implementation

This repository contains a **pure-Python implementation of the Self-Initializing Quadratic Sieve (SIQS)** for integer factorization, with performance-critical sections accelerated using **Numba**, **NumPy**, and optional **multiprocessing**.

The implementation is capable of factoring integers up to ~90 decimal digits on modern hardware, depending on parameters and available CPU cores. It combines Pollard–Rho for small factors with SIQS for harder composites.

---

## Features

- **Full SIQS pipeline**
  - Multiplier selection
  - Polynomial generation (self-initializing)
  - Logarithmic sieving
  - Partial relation handling
  - Linear algebra over GF(2)
- **Hybrid factorization**
  - Miller–Rabin primality test
  - Pollard–Rho for small/medium factors
  - SIQS for large semiprimes
- **Performance optimizations**
  - Numba-JIT accelerated sieving and linear algebra
  - NumPy vectorized arithmetic
  - Optional multiprocessing for polynomial batches
- **CLI interface**
  - Accepts integers or arithmetic expressions
  - Supports quiet mode and CPU selection

---

## Requirements

- Python **3.9+** (recommended)
- Required packages:
  ```bash
  pip install numpy numba psutil
  ```

---

## Usage

### Command-line

```bash
python siqs.py N
```

where `N` can be:

* an integer
* an arithmetic expression using `+ - * / ** ^`
* factorial notation `!`

Examples:

```bash
python siqs.py 10403
python siqs.py "99991*10007"
python siqs.py "50! - 1"
```

### Options

| Option                | Description                  |
| --------------------- | ---------------------------- |
| `-q`, `--quiet`       | Suppress progress output     |
| `-w N`, `--workers N` | Number of worker processes   |
|                       | `0` or `1`: single-threaded  |
|                       | `-1`: use physical CPU cores |

Example:

```bash
python siqs.py 12345678910111213141516 -w -1
```


## Performance Notes

* Best suited for **50–80 digit composites**
* Numba JIT warm-up can take a few seconds on first run
* Multiprocessing scales well for polynomial generation
* Memory usage grows with factor base size and relations

---

## Limitations

* Not optimized for:
  * Numbers larger than 100 digits requires days to perform
  * Very unbalanced composites
* Linear algebra is CPU-bound and memory-intensive
* No GPU acceleration

---

## Educational Value

This implementation is well-suited for:

* Studying SIQS internals
* Experimenting with parameter tuning
* Research and teaching in computational number theory

The code favors **clarity and correctness** while still achieving respectable performance.

---

## License

This code is provided as-is for educational and research purposes.
No warranty is implied.

---

## References

* Pomerance, *A Tale of Two Sieves*
* Silverman, *The Multiple Polynomial Quadratic Sieve*
* Crandall & Pomerance, *Prime Numbers: A Computational Perspective*
* Wikipedia: Quadratic Sieve
