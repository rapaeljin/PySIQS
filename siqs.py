import sys
from bisect import bisect
from functools import reduce
from itertools import count
from math import ceil, gcd, log, sqrt
from multiprocessing import Pool
from operator import mul
from random import randrange
from sys import stdout

import numba as nb
import numpy as np
from psutil import cpu_count


COLLECT_THRESHOLD = 10
MULTIPLYER_UPPER_LIMIT = 1000
PARTIAL_TABLE_MAX_SIZE = 2**24
SIQS_FACTOR_LOWERBOUND = 1000
SIQS_FACTOR_UPPERBOUND = 4000

_MULTIPROCESSING_GLOBAL_ARGS = None


###############################################################################
# Helpers
###############################################################################


def legendre_symbol(n, p):
    if p == 2:
        return n & 1
    l = pow(n, p - 1 >> 1, p)
    return -1 if l == p - 1 else l


def modular_sqrt(n, p):
    if p == 2:
        return n & 1
    if p % 4 == 3:
        return pow(n, p + 1 >> 2, p)

    q, s = p - 1, 0
    while not q & 1:
        q, s = q >> 1, s + 1
    z = 1
    while pow(z, p - 1 >> 1, p) != p - 1:
        z += 1

    m, c, t, r = s, pow(z, q, p), pow(n, q, p), pow(n, q + 1 >> 1, p)
    while True:
        if t == 0:
            return 0
        elif t == 1:
            return r % p
        else:
            T, i = t, 0
            while T != 1:
                T, i = (T*T) % p, i + 1
            b = pow(c, 1 << m - i - 1, p)
            m, c, t, r = i, (b*b) % p, (t*b*b) % p, (r*b) % p


def primes(n):
    n_flags = n - 2 >> 1
    flags = bytearray(n_flags)  # boolean flag for odd number: [3, 5, 7, ...]
    p = p2_idx = 3  # starts from 3, and sieve from its square.
    while p2_idx < n_flags:
        i = p - 3 >> 1
        if not flags[i]:
            for j in range(p2_idx, n_flags, p):
                flags[j] = 1    # 0 for prime, 1 for composite.
        p2_idx += (p << 1) + 2
        p += 2

    yield 2
    for i in range(n_flags):
        if not flags[i]:
            yield (i << 1) + 3


def isprime(n, k=50):
    """determines whether n is prime, with Miller-rabin test."""
    if n < 10:
        return n in {2, 3, 5, 7}
    if n < 100:
        return not any(n % p == 0 for p in (2, 3, 5, 7))
    if not n & 1: # check whether n is even.
        return False

    d, s = n - 1, 0
    while not d & 1:
        d, s = d >> 1, s + 1

    # https://en.wikipedia.org/wiki/Miller%E2%80%93Rabin_primality_test
    if n < 2047:
        test = (2,)
    elif n < 1_373_653:
        test = (2, 3)
    elif n < 9_080_191:
        test = (31, 73)
    elif n < 25_326_001:
        test = (2, 3, 5)
    elif n < 3_215_031_751:
        test = (2, 3, 5, 7)
    elif n < 4_759_123_141:
        test = (2, 7, 61)
    elif n < 1_122_004_669_633:
        test = (2, 3, 14, 1662803)
    elif n < 2_152_302_898_747:
        test = (2, 3, 5, 7, 11)
    elif n < 3_474_749_660_383:
        test = (2, 3, 5, 7, 11, 13)
    elif n < 341_550_071_728_321:
        test = (2, 3, 5, 7, 11, 13, 17)
    elif n < 3_825_123_056_546_413_051:
        test = (2, 3, 5, 7, 11, 13, 17, 19, 23)
    elif n < 18_446_744_073_709_551_616:
        test = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    else:
        test = tuple(randrange(2, n) for _ in range(k)) # about 1 in 4^k odds to fail

    for a in test:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_rho(n, maxiter=10**5, batch=1024, trial=5):
    for _ in range(trial):
        y = randrange(n)
        c = randrange(1, n-2)
        r = q = g = 1
        while r < maxiter:
            x = y
            for _ in range(r):
                y = (y*y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(batch, r - k)):
                    y = (y*y + c) % n
                    q = (q * abs(x - y)) % n
                g = gcd(q, n)
                k += batch
            if g > 1:
                break
            r <<= 1
        if g == n:
            for _ in range(r):
                ys = (ys*ys + c) % n
                g = gcd(abs(x - ys), n)
                if g > 1:
                    break
        if 1 < g < n:
            return g
    return 0


###############################################################################
# Multiplyer selection
###############################################################################


def siqs_multiplyer_selector(n, B):
    cand = {1}
    for p in (2, 3, 5, 7, 11, 13, 17, 19):
        new = set()
        for x in cand:
            y = x*p
            if y < MULTIPLYER_UPPER_LIMIT:
                new.add(y)
        cand |= new
    ks = sorted(cand)

    scoring_primes = [p for p in primes(min(B, 2000)) if p != 2]
    weights = [log(p)/(p - 1) for p in scoring_primes]
    n_mods = [n % p for p in scoring_primes]

    def two_adic_bonus(N):
        r = N & 0b111
        if r == 1:
            return 0.20
        if r == 5:
            return -0.05
        return 0.0

    best_k = 1
    best_score = float("-inf")

    for k in ks:
        N = n*k
        score = two_adic_bonus(N)
        for p, w, nm in zip(scoring_primes, weights, n_mods):
            a = (nm * (k % p)) % p
            ls = legendre_symbol(a, p)
            if ls == 1:
                score += w
            elif ls == -1:
                score -= w
            else:
                score += 2.0*w
        if score > best_score:
            best_score = score
            best_k = k

    return best_k


###############################################################################
# Polynomial generation
###############################################################################


class SiqsFactorbase:
    __slots__ = ("p", "p32", "root", "logp", "B", "B2", "F", "lower", "upper", "allproduct")

    def __init__(self, n, B):
        self.p = [p for p in primes(B) if legendre_symbol(n, p) != -1]
        self.p32 = np.array(self.p, dtype=np.int32)
        self.root = [modular_sqrt(n, p) for p in self.p]
        self.logp = np.round(np.log(self.p32)*1000).astype(np.int32)
        self.B, self.B2, self.F = B, B**2, len(self.p)
        self.lower = bisect(self.p, SIQS_FACTOR_LOWERBOUND)
        self.upper = bisect(self.p, SIQS_FACTOR_UPPERBOUND)
        self.allproduct = reduce(mul, self.p)


class SiqsPolynomial:
    __slots__ = ("data")

    def __init__(self, n, M, fbase):
        approx = sqrt(2*float(n))/M
        best_a = best_idx = None

        for _ in range(50):
            a = 1
            idx = set()
            while a < approx/SIQS_FACTOR_UPPERBOUND:
                i = 0
                while i == 0 or i in idx:
                    i = randrange(fbase.lower, fbase.upper)
                a *= fbase.p[i]
                idx.add(i)
            i = bisect(fbase.p, approx/a)
            while i in idx or i >= fbase.upper:
                i -= 1
            if fbase.lower <= i:
                a *= fbase.p[i]
                idx.add(i)
            if best_a is None or abs(a - approx) < abs(best_a - approx):
                best_a, best_idx = a, idx
        a, idx = best_a, best_idx

        Bs = []
        for i in idx:
            q = fbase.p[i]
            tmem = fbase.root[i]
            aq = a//q
            gamma = tmem*pow(aq, -1, q) % q
            if gamma > q//2:
                gamma = q - gamma
            Bs.append(gamma*aq)
        Bs.sort()
        b = sum(Bs)

        Bainv2 = np.empty((len(Bs), len(fbase.p)), dtype=np.int32)
        soln1 = np.empty(len(fbase.p), dtype=np.int32)
        soln2 = np.empty(len(fbase.p), dtype=np.int32)
        for j in range(len(fbase.p)):
            p, tmem = fbase.p[j], fbase.root[j]
            try:
                ainv = pow(a, -1, p)
                soln1[j] = (ainv*(tmem-b) + M) % p
                soln2[j] = (ainv*(-tmem-b) + M) % p
                for i in range(len(Bs)):
                    Bainv2[i][j] = 2*Bs[i]*ainv % p
            except ValueError:
                Bainv2[:, j] = soln1[j] = soln2[j] = -1

        self.data = (a, b, Bs, Bainv2, soln1, soln2)

    def generator(self, p32):
        a, b, Bs, Bainv2, soln1, soln2 = self.data
        yield a, b, soln1, soln2
        s = (1 << len(Bs)-1) - 1
        mask = (soln1 != -1)
        for i in range(1, 1 << len(Bs)-1):
            v = i & -i
            e = -1 if s & v else 1
            s = s ^ v
            v = v.bit_length() - 1
            b += e*2*Bs[v]
            soln1[mask] = (soln1[mask] - e*Bainv2[v, mask]) % p32[mask]
            soln2[mask] = (soln2[mask] - e*Bainv2[v, mask]) % p32[mask]
            yield a, b, soln1, soln2


###############################################################################
# Sieving and collecting smooth numbers
###############################################################################


@nb.njit("i4[:](i4, i4, i4[:], i4[:], i4[:], i4[:])")
def siqs_sieve(M, threshold, p_arr, logp_arr, soln1, soln2):
    sieve = np.zeros(2*M, dtype=np.int32)
    for p, logp, s1, s2 in zip(p_arr, logp_arr, soln1, soln2):
        if p < 20 or s1 < 0:
            continue
        for i in range(s1, sieve.size, p):
            sieve[i] += logp
        for i in range(s2, sieve.size, p):
            sieve[i] += logp
    return np.arange(-M, M, dtype=np.int32)[sieve > threshold]


def siqs_smooth_pairs(n, M, threshold, fbase, a, b, soln1, soln2):
    sieve = siqs_sieve(M, threshold, fbase.p32, fbase.logp, soln1, soln2)
    result = []
    for x in sieve:
        X = a*int(x) + b
        Y = X**2 - n
        q = abs(Y)//a
        if q == 0:
            continue
        k = fbase.allproduct
        while True:
            k = k % q
            g = gcd(k, q)
            if g == 1:
                break
            q //= g
        if q < fbase.B2:
            Y //= q
            result.append((X, Y, q))
    return result


def siqs_one_set_of_polynomial(n, M, threshold, fbase):
    return [relations for a, b, soln1, soln2 in SiqsPolynomial(n, M, fbase).generator(fbase.p32)
                      for relations in siqs_smooth_pairs(n, M, threshold, fbase, a, b, soln1, soln2)]


def siqs_worker_init(n, M, threshold, fbase):
    global _MULTIPROCESSING_GLOBAL_ARGS
    _MULTIPROCESSING_GLOBAL_ARGS = (n, M, threshold, fbase)


def siqs_worker(_):
    n, M, threshold, fbase = _MULTIPROCESSING_GLOBAL_ARGS
    return siqs_one_set_of_polynomial(n, M, threshold, fbase)


def siqs_collect_from_pair(pair, direct, partial, partialdict):
    X, Y, q = pair
    if q == 1:
        direct.append((X, Y, 1))
    elif q in partialdict:
        X2, Y2 = partialdict[q]
        partial.append((X*X2, Y*Y2, q))
    else:
        partialdict[q] = (X, Y)
    if len(partialdict) > PARTIAL_TABLE_MAX_SIZE:
        partialdict.clear()


def siqs_collect_relations(n, M, threshold, fbase, verbose, workers):
    direct, partial, partialdict = [], [], {}

    if workers < 2:
        for cnt in count(1):
            for pair in siqs_one_set_of_polynomial(n, M, threshold, fbase):
                siqs_collect_from_pair(pair, direct, partial, partialdict)
                if len(direct) + len(partial) >= fbase.F + COLLECT_THRESHOLD:
                    break
            if verbose:
                stdout.write(f"Polynomial set {cnt}: {len(direct)}+{len(partial)} collected "
                             f"({(len(direct)+len(partial))/fbase.F:.2%})\r")
            if len(direct) + len(partial) >= fbase.F + COLLECT_THRESHOLD:
                    break

    else:
        with Pool(workers, initializer=siqs_worker_init, initargs=(n, M, threshold, fbase)) as pool:
            for cnt in count(1):
                smooths = sum(pool.map(siqs_worker, range(workers)), [])
                for pair in smooths:
                    siqs_collect_from_pair(pair, direct, partial, partialdict)
                    if len(direct) + len(partial) >= fbase.F + COLLECT_THRESHOLD:
                        break
                if verbose:
                    stdout.write(f"Polynomial set {cnt*workers}: {len(direct)}+{len(partial)} collected "
                                 f"({(len(direct)+len(partial))/fbase.F:.2%})\r")
                if len(direct) + len(partial) >= fbase.F + COLLECT_THRESHOLD:
                        break
    return direct + partial


###############################################################################
# Exponent matrix and linear algebra
###############################################################################


def siqs_exponent_matrix(yy, fbase):
    result = np.zeros((len(yy), fbase.F+1), dtype=np.uint32)
    p_set = {p:i for i, p in enumerate(fbase.p)}
    stack = []
    for i, y in enumerate(yy):
        if y < 0:
            result[i][-1] = 1  # last element is the exponent of -1.
            y = -y
        # stage 1: trial division
        for j, p in enumerate(fbase.p):
            while y % p == 0:
                y //= p
                result[i][j] += 1
            if p > 65536 or p*p > y:
                break
        if y in p_set:
            result[i][p_set[y]] += 1
            continue
        elif y == 1:
            continue
        # stage 2: pollard rho
        stack.append(y)
        while stack:
            y = stack.pop()
            if y in p_set:
                result[i][p_set[y]] += 1
            else:
                d = pollard_rho(y, maxiter=int(fbase.B**0.5), trial=100)
                stack.extend((y//d, d))
    return result


@nb.njit("Tuple((u4[:,:], u4[:], u4[:]))(u4[:,:])")
def linalg_initialize_bitmatrix(exponents):
    nrow, ncol = exponents.shape
    array = np.zeros((ceil(nrow/32), ncol), dtype=np.uint32)
    for i in range(nrow):
        for j in range(ncol):
            if exponents[i][j] & 1:
                array[i>>5][j] ^= 1<<(i&31)
    mark = np.zeros(ceil(nrow/32), dtype=np.uint32)
    pivot = np.zeros(ncol, dtype=np.uint32)
    return array, mark, pivot


@nb.njit("void(u4[:,:], u4[:], u4[:], i4)")
def linalg_reduce(array, mark, pivot, j):
    q = r = 0
    x = 1
    while array[q][j] == 0:
        q += 1
        if q >= array.shape[0]:
            return
    while not array[q][j] & x:
        x <<= 1
        r += 1
    i = q << 5 ^ r
    mark[q] |= x
    pivot[j] = i
    for k in range(array.shape[1]):
        if k != j and array[q][k] & x:
            for l in range(q, array.shape[0]):
                array[l][k] ^= array[l][j]


def linalg_kernel(exponents, verbose):
    array, mark, pivot = linalg_initialize_bitmatrix(exponents)
    nrow, ncol = exponents.shape
    for j in range(ncol):
        linalg_reduce(array, mark, pivot, j)
        if verbose and ((j + 1) % 100 == 0 or (j + 1) == ncol):
            stdout.write(f"calculating kernel... ({(j + 1)/ncol:.2%})\r")
    kernels = []
    for i in range(nrow):
        if not mark[i>>5] & 1<<(i&31):
            vector = [pivot[j] for j in range(ncol) if array[i>>5][j] & 1<<(i&31)]
            vector.append(i)
            kernels.append(vector)
    return kernels


def parameter_choice(n):
    d = log(n, 10)
    if d < 50:
        B, M, T = 23000, 65536, 1.8
    elif d < 55:
        B, M, T = 39000, 65536, 1.8
    elif d < 60:
        B, M, T = 66000, 65536, 2.0
    elif d < 65:
        B, M, T = 110000, 65536, 2.0
    elif d < 70:
        B, M, T = 170000, 65536*2, 2.2
    elif d < 75:
        B, M, T = 270000, 65536*2, 2.2
    elif d < 80:
        B, M, T = 430000, 65536*4, 2.2
    elif d < 85:
        B, M, T = 666000, 65536*4, 2.2
    elif d < 90:
        B, M, T = 1020000, 65536*8, 2.4
    elif d < 95:
        B, M, T = 1540000, 65536*8, 2.4
    elif d < 100:
        B, M, T = 2310000, 65536*16, 2.4
    else:
        B, M, T = 3440000, 65536*16, 2.4
    return B, M, T


###############################################################################
# Main function
###############################################################################


def siqs(n: int, verbose=True, B=None, M=None, T=None, workers=1) -> int:
    """Self Initializing Quadratic sieve

    Parameters
    ==========
    n: int
        integer to factor
    verebose: bool
        whether to print the internal message
    B: int
        upper bound of prime number in factor base
    M: int
        the sieving interval for x in [-M, M]
    T: float
        error tolerance for sieving. if this value is specified,
        then the sieving threshold will be log(M) + log(n/2)/2 - T*log(B).
    workers: int
        number of parallel cpus for multiprocessing.
        if 0 or 1, single thread is used.
        if -1, psutil.cpu_count(logical=False) is used.
    """
    B_default, M_default, T_default = parameter_choice(n)
    B = B_default if B is None else B
    M = M_default if M is None else M
    T = T_default if T is None else T
    if workers == -1:
        workers = cpu_count(logical=False) or cpu_count(logical=True)
    write = stdout.write if verbose else lambda *args: None

    if log(n, 10) > 50:
        multiplyer = siqs_multiplyer_selector(n, B)
        N = n*multiplyer
        write(f"multiplyer {multiplyer} is selected.\n")
    else:
        multiplyer = 1
        N = n
    fbase = SiqsFactorbase(N, B)
    threshold = round((log(M) + log(N/2)/2 - T*log(B))*1000)
    write(f"B={B}, M={M}, size(fbase)={fbase.F}, T={T}\n")

    # generate polynomials and sieve
    data = siqs_collect_relations(N, M, threshold, fbase, verbose, workers)
    xx, yy, zz = map(list, zip(*data))

    # build matrix and calculate nullspace
    write("\nbuilding matrix...\r")
    exponents = siqs_exponent_matrix(yy, fbase)
    kernels = linalg_kernel(exponents, verbose)
    write(f"\n{len(kernels)} ways to generate congruence\n")

    # generating the congruence of squares
    for nullspace_indices in kernels:
        lhs = rhs = 1
        for i in nullspace_indices:
            lhs = lhs*xx[i] % N
            rhs = rhs*zz[i] % N
        final_exponents = np.sum(exponents[nullspace_indices], axis=0)/2
        for j in range(fbase.F):
            e = int(final_exponents[j])
            if e:
                rhs = (rhs*pow(fbase.p[j], e, N)) % N

        d = gcd(lhs + rhs, N)
        d //= gcd(d, multiplyer)
        if 1 < d < n:
            return d

    return 0


###############################################################################
# Driver code
###############################################################################


if __name__ == "__main__":
    import argparse
    import collections
    import datetime
    import math
    import re
    import sys

    parser = argparse.ArgumentParser(description="Integer factorization program")
    parser.add_argument("equation", metavar="N",
        help="the target integer to factor or an equation of the target number."
             "available operators: +, -, *, /, **(^)"
    )
    parser.add_argument("-q", "--quiet", action="store_true",
        help="if set, algorithm runs quietly."
    )
    parser.add_argument("-w", "--workers", type=int, default=1,
        help="number of parallel cpus for multiprocessing."
             "if 0 or 1, single thread is used."
             "if -1, psutil.cpu_count(logical=False) is used."
    )
    args = parser.parse_args()
    verbose = not args.quiet
    workers = args.workers

    equation = args.equation
    equation = equation.replace("^", "**")
    equation = equation.replace("/", "//")
    equation = re.sub(r'([\w]+)!|\((.+?)\)!', r'math.factorial(\1\2)', equation)
    N = int(eval(equation))
    if N < 1:
        print("input number N is not a positive integer.")
        sys.exit()
    if N == 1:
        print("really? yo wanna put 1 in the FaCtOrIzAtIoN pRoGrAm?")
        sys.exit()
    if isprime(N):
        print("input number N is a prime number.")
        sys.exit()

    t_start = datetime.datetime.now()
    stack = [N]
    factors = []
    failed = []
    while stack:
        n = stack.pop()
        if isprime(n):
            factors.append(n)
        else:
            d = pollard_rho(n)
            if d:
                if verbose: print(f"found factor {d} from pollard rho")
                stack.extend([n//d, d])
            else:
                d = siqs(n, verbose=verbose, workers=workers)
                if d:
                    if verbose: print(f"found factor {d} from quadratic sieve")
                    stack.extend([n//d, d])
                else:
                    failed.append(n)
    t_finish = datetime.datetime.now()

    factors = collections.Counter(factors)
    result = " x ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(factors.items()))
    print(f"{N}")
    print(f"= {result}", end='')
    if failed:
        print(" x (" + " x ".join(str(f) for f in failed) + ")")
    else:
        print()
    if verbose:
        print(f"Wall time: {t_finish - t_start}")