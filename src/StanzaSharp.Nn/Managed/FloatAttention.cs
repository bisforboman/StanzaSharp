using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace StanzaSharp.Nn.Managed;

/// <summary>
/// The sentence embeddings' attention, softmax(q·kᵀ / √d)·v, in float32 (docs/performance/round-52-float-attention.md; owner's
/// decision, 2026-12-28; a pipeline's encoder keeps it in double, ManagedTransformer's own kernels). Every path computes the same sixteen lanes (one Vector512, two Vector256, four
/// Vector128 or a loop) with the same operations in the same order, the multiply-adds fused, so all give the same bits; only
/// a CPU or AOT target without a fused multiply-add rounds twice, as in the GEMMs.
/// </summary>
internal static unsafe class FloatAttention
{
    private const int Lanes = 16;

    // Sixteen float lanes. Fma: a * b + c; Scale2: p * 2^n; ZeroBelow: value where x >= limit, else 0.
    private interface IW16<T> where T : struct, IW16<T>
    {
        static abstract T Load(float* p);

        static abstract T All(float v);

        static abstract void Store(T a, float* p);

        static abstract T Fma(T a, T b, T c);

        static abstract T Mul(T a, T b);

        static abstract T Sub(T a, T b);

        static abstract T Add(T a, T b);

        static abstract T Max(T a, T b);

        static abstract T Round(T a);

        static abstract T Scale2(T p, T n);

        static abstract T ZeroBelow(T x, T limit, T value);
    }

    private readonly struct Z(Vector512<float> v) : IW16<Z>
    {
        private readonly Vector512<float> _v = v;

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z Load(float* p) => new(Vector512.Load(p));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z All(float v) => new(Vector512.Create(v));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static void Store(Z a, float* p) => a._v.Store(p);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z Fma(Z a, Z b, Z c) => new(Vector512.MultiplyAddEstimate(a._v, b._v, c._v));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z Mul(Z a, Z b) => new(a._v * b._v);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z Sub(Z a, Z b) => new(a._v - b._v);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z Add(Z a, Z b) => new(a._v + b._v);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z Max(Z a, Z b) => new(Vector512.Max(a._v, b._v));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z Round(Z a) => new(Vector512.Round(a._v));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z Scale2(Z p, Z n) => new(p._v * ((Vector512.ConvertToInt32Native(n._v) + Vector512.Create(127)) << 23).AsSingle());

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Z ZeroBelow(Z x, Z limit, Z value) => new(value._v & Vector512.GreaterThanOrEqual(x._v, limit._v));
    }

    private readonly struct Y(Vector256<float> a, Vector256<float> b) : IW16<Y>
    {
        private readonly Vector256<float> _a = a, _b = b;

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y Load(float* p) => new(Vector256.Load(p), Vector256.Load(p + 8));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y All(float v) => new(Vector256.Create(v), Vector256.Create(v));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Store(Y a, float* p)
        {
            a._a.Store(p);
            a._b.Store(p + 8);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y Fma(Y a, Y b, Y c) => new(Vector256.MultiplyAddEstimate(a._a, b._a, c._a), Vector256.MultiplyAddEstimate(a._b, b._b, c._b));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y Mul(Y a, Y b) => new(a._a * b._a, a._b * b._b);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y Sub(Y a, Y b) => new(a._a - b._a, a._b - b._b);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y Add(Y a, Y b) => new(a._a + b._a, a._b + b._b);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y Max(Y a, Y b) => new(Vector256.Max(a._a, b._a), Vector256.Max(a._b, b._b));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y Round(Y a) => new(Vector256.Round(a._a), Vector256.Round(a._b));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] private static Vector256<float> S2(Vector256<float> p, Vector256<float> n) => p * ((Vector256.ConvertToInt32Native(n) + Vector256.Create(127)) << 23).AsSingle();

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y Scale2(Y p, Y n) => new(S2(p._a, n._a), S2(p._b, n._b));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Y ZeroBelow(Y x, Y l, Y v) => new(v._a & Vector256.GreaterThanOrEqual(x._a, l._a), v._b & Vector256.GreaterThanOrEqual(x._b, l._b));
    }

    private readonly struct X(Vector128<float> a, Vector128<float> b, Vector128<float> c, Vector128<float> d) : IW16<X>
    {
        private readonly Vector128<float> _a = a, _b = b, _c = c, _d = d;

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X Load(float* p) => new(Vector128.Load(p), Vector128.Load(p + 4), Vector128.Load(p + 8), Vector128.Load(p + 12));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X All(float v) => new(Vector128.Create(v), Vector128.Create(v), Vector128.Create(v), Vector128.Create(v));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Store(X x, float* p)
        {
            x._a.Store(p);
            x._b.Store(p + 4);
            x._c.Store(p + 8);
            x._d.Store(p + 12);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X Fma(X x, X y, X z) => new(Vector128.MultiplyAddEstimate(x._a, y._a, z._a), Vector128.MultiplyAddEstimate(x._b, y._b, z._b), Vector128.MultiplyAddEstimate(x._c, y._c, z._c), Vector128.MultiplyAddEstimate(x._d, y._d, z._d));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X Mul(X x, X y) => new(x._a * y._a, x._b * y._b, x._c * y._c, x._d * y._d);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X Sub(X x, X y) => new(x._a - y._a, x._b - y._b, x._c - y._c, x._d - y._d);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X Add(X x, X y) => new(x._a + y._a, x._b + y._b, x._c + y._c, x._d + y._d);

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X Max(X x, X y) => new(Vector128.Max(x._a, y._a), Vector128.Max(x._b, y._b), Vector128.Max(x._c, y._c), Vector128.Max(x._d, y._d));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X Round(X x) => new(Vector128.Round(x._a), Vector128.Round(x._b), Vector128.Round(x._c), Vector128.Round(x._d));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] private static Vector128<float> S2(Vector128<float> p, Vector128<float> n) => p * ((Vector128.ConvertToInt32Native(n) + Vector128.Create(127)) << 23).AsSingle();

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X Scale2(X p, X n) => new(S2(p._a, n._a), S2(p._b, n._b), S2(p._c, n._c), S2(p._d, n._d));

        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static X ZeroBelow(X x, X l, X v) => new(v._a & Vector128.GreaterThanOrEqual(x._a, l._a), v._b & Vector128.GreaterThanOrEqual(x._b, l._b), v._c & Vector128.GreaterThanOrEqual(x._c, l._c), v._d & Vector128.GreaterThanOrEqual(x._d, l._d));
    }

    /// <summary>
    /// One sentence's head: q at <paramref name="qkv"/>, k at qkv + h, v at qkv + 2h, <paramref name="n"/> rows of
    /// <paramref name="d"/> (row stride 3h); context rows of d (stride h).
    /// </summary>
    public static void Run(float* qkv, float* context, int n, int h, int d, float scale)
    {
        if (Gemm.Path == KernelPath.Vector512 && Vector512.IsHardwareAccelerated)
            Core<Z>(qkv, context, n, h, d, scale);
        else if (Gemm.Path is KernelPath.Vector512 or KernelPath.Vector256)
            Core<Y>(qkv, context, n, h, d, scale);
        else if (Gemm.Path == KernelPath.Vector128)
            Core<X>(qkv, context, n, h, d, scale);
        else
            Rows(qkv, context, n, h, d, scale);
    }

    // e^x for x <= 0, zero below -87: 2^n * a degree-7 Taylor polynomial (truncation under 1e-8).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T Exp<T>(T x) where T : struct, IW16<T>
    {
        var limit = T.All(-87f);
        var c = T.Max(x, limit);
        var n = T.Round(T.Mul(c, T.All(1.44269504f)));
        var r = T.Fma(n, T.All(-0.693145752f), c);
        r = T.Fma(n, T.All(-1.42860677e-6f), r);
        var p = T.Fma(r, T.All(1.0f / 5040), T.All(1.0f / 720));
        p = T.Fma(r, p, T.All(1.0f / 120));
        p = T.Fma(r, p, T.All(1.0f / 24));
        p = T.Fma(r, p, T.All(1.0f / 6));
        p = T.Fma(r, p, T.All(0.5f));
        p = T.Fma(r, p, T.All(1f));
        p = T.Fma(r, p, T.All(1f));
        return T.ZeroBelow(x, limit, T.Scale2(p, n));
    }

    // A lane of the vector version, with the same bits.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Exp(float x)
    {
        if (!(x >= -87f))
            return 0;
        float n = MathF.Round(x * 1.44269504f), r = float.MultiplyAddEstimate(n, -1.42860677e-6f, float.MultiplyAddEstimate(n, -0.693145752f, x));
        float p = float.MultiplyAddEstimate(r, 1.0f / 5040, 1.0f / 720);
        p = float.MultiplyAddEstimate(r, p, 1.0f / 120);
        p = float.MultiplyAddEstimate(r, p, 1.0f / 24);
        p = float.MultiplyAddEstimate(r, p, 1.0f / 6);
        p = float.MultiplyAddEstimate(r, p, 0.5f);
        p = float.MultiplyAddEstimate(r, p, 1f);
        p = float.MultiplyAddEstimate(r, p, 1f);
        return p * BitConverter.Int32BitsToSingle(((int)n + 127) << 23);
    }

    // Core's arithmetic an element at a time (the Scalar path).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows(float* qkv, float* context, int n, int h, int d, float scale)
    {
        int stride = 3 * h;
        var pool = ArrayPool<float>.Shared;
        var p = pool.Rent(n);
        Span<float> lanes = stackalloc float[Lanes];
        try
        {
            for (int i = 0; i < n; i++)
            {
                float* q = qkv + ((long)i * stride), c = context + ((long)i * h);
                float max = float.NegativeInfinity;
                for (int j = 0; j < n; j++)
                {
                    float* k = qkv + ((long)j * stride) + h;
                    float s = 0;
                    for (int e = 0; e < d; e++)
                        s = float.MultiplyAddEstimate(q[e] * scale, k[e], s);
                    p[j] = s;
                    max = MathF.Max(max, s);
                }

                lanes.Clear();
                for (int j = 0; j < n; j++)
                    lanes[j % Lanes] += p[j] = Exp(p[j] - max);
                float sum = 0;
                foreach (float lane in lanes)
                    sum += lane;
                float inverse = 1 / sum;
                for (int j = 0; j < n; j++)
                    p[j] *= inverse;
                for (int e = 0; e < d; e++)
                {
                    float s = 0;
                    for (int j = 0; j < n; j++)
                        s = float.MultiplyAddEstimate(p[j], qkv[((long)j * stride) + (2 * h) + e], s);
                    c[e] = s;
                }
            }
        }
        finally
        {
            pool.Return(p);
        }
    }

    // Four query rows at a time (the last block repeats its last row and drops the repeats). Keys are stored sixteen to a
    // panel, element by element, so one broadcast query element serves sixteen scores: each is a chain of fused
    // multiply-adds over the elements in order. The panel's missing keys get −∞, so their weight is 0. Values are padded
    // with zeros to a multiple of sixteen columns; each context element is a chain over the keys in order.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Core<T>(float* qkv, float* context, int n, int h, int d, float scale) where T : struct, IW16<T>
    {
        int n16 = (n + 15) & ~15, d16 = (d + 15) & ~15, stride = 3 * h;
        var pool = ArrayPool<float>.Shared;
        var buffer = pool.Rent((n16 * d) + (n * d16) + (4 * n16) + (4 * d));
        try
        {
            // The rented buffer only through spans (no pointer arithmetic on it), each part pinned on its own.
            Span<float> keyPanels = buffer.AsSpan(0, n16 * d), valueRows = buffer.AsSpan(n16 * d, n * d16),
                scoreRows = buffer.AsSpan((n16 * d) + (n * d16), 4 * n16), queryRows = buffer.AsSpan((n16 * d) + (n * d16) + (4 * n16), 4 * d);
            keyPanels[((n16 - 16) * d)..].Clear();
            for (int j = 0; j < n; j++)
            {
                float* key = qkv + ((long)j * stride) + h;
                var panel = keyPanels.Slice(j / 16 * 16 * d, 16 * d);
                for (int e = 0; e < d; e++)
                    panel[(e * 16) + (j % 16)] = key[e];
                var value = valueRows.Slice(j * d16, d16);
                new ReadOnlySpan<float>(key + h, d).CopyTo(value);
                value[d..].Clear();
            }

            fixed (float* keys = keyPanels, values = valueRows, scores = scoreRows, queries = queryRows)
            {
                // Two panels' sums and operands fit the registers of AVX-512 only (32 of them, a register per sixteen lanes).
                bool twoPanels = typeof(T) == typeof(Z);
                float* lanes = stackalloc float[16];
                for (int i = 0; i < n; i += 4)
                {
                    int rows = Math.Min(4, n - i);
                    for (int r = 0; r < 4; r++)
                    {
                        float* q = qkv + ((long)(i + Math.Min(r, rows - 1)) * stride);
                        for (int e = 0; e < d; e++)
                            queries[(e * 4) + r] = q[e] * scale;
                    }

                    int pj = 0;
                    for (; twoPanels && pj + 32 <= n16; pj += 32)
                    {
                        T a0 = default, a1 = default, a2 = default, a3 = default, b0 = default, b1 = default, b2 = default, b3 = default;
                        float* ka = keys + (pj * d), kb = ka + (16 * d), q = queries;
                        for (int e = 0; e < d; e++, ka += 16, kb += 16, q += 4)
                        {
                            T x = T.Load(ka), y = T.Load(kb), v = T.All(q[0]);
                            a0 = T.Fma(v, x, a0); b0 = T.Fma(v, y, b0); v = T.All(q[1]);
                            a1 = T.Fma(v, x, a1); b1 = T.Fma(v, y, b1); v = T.All(q[2]);
                            a2 = T.Fma(v, x, a2); b2 = T.Fma(v, y, b2); v = T.All(q[3]);
                            a3 = T.Fma(v, x, a3); b3 = T.Fma(v, y, b3);
                        }

                        T.Store(a0, scores + pj); T.Store(b0, scores + pj + 16);
                        T.Store(a1, scores + n16 + pj); T.Store(b1, scores + n16 + pj + 16);
                        T.Store(a2, scores + (2 * n16) + pj); T.Store(b2, scores + (2 * n16) + pj + 16);
                        T.Store(a3, scores + (3 * n16) + pj); T.Store(b3, scores + (3 * n16) + pj + 16);
                    }

                    for (; pj < n16; pj += 16)
                    {
                        T a0 = default, a1 = default, a2 = default, a3 = default;
                        float* ka = keys + (pj * d), q = queries;
                        for (int e = 0; e < d; e++, ka += 16, q += 4)
                        {
                            T x = T.Load(ka);
                            a0 = T.Fma(T.All(q[0]), x, a0); a1 = T.Fma(T.All(q[1]), x, a1);
                            a2 = T.Fma(T.All(q[2]), x, a2); a3 = T.Fma(T.All(q[3]), x, a3);
                        }

                        T.Store(a0, scores + pj); T.Store(a1, scores + n16 + pj); T.Store(a2, scores + (2 * n16) + pj); T.Store(a3, scores + (3 * n16) + pj);
                    }

                    for (int r = 0; r < rows; r++)
                    {
                        float* s = scores + (r * n16);
                        for (int j = n; j < n16; j++)
                            s[j] = float.NegativeInfinity;
                        var m = T.Load(s);
                        for (int j = 16; j < n16; j += 16)
                            m = T.Max(m, T.Load(s + j));
                        T.Store(m, lanes);
                        float max = lanes[0];
                        for (int j = 1; j < 16; j++)
                            max = Math.Max(max, lanes[j]);
                        var top = T.All(max);
                        T total = default;
                        for (int j = 0; j < n16; j += 16)
                        {
                            var e = Exp(T.Sub(T.Load(s + j), top));
                            T.Store(e, s + j);
                            total = T.Add(total, e);
                        }

                        T.Store(total, lanes);
                        float sum = 0;
                        for (int j = 0; j < 16; j++)
                            sum += lanes[j];
                        var inv = T.All(1 / sum);
                        for (int j = 0; j < n16; j += 16)
                            T.Store(T.Mul(T.Load(s + j), inv), s + j);
                    }

                    for (int c = 0; c < d; c += 16)
                    {
                        T a0 = default, a1 = default, a2 = default, a3 = default;
                        float* v = values + c, s0 = scores, s1 = s0 + n16, s2 = s1 + n16, s3 = s2 + n16;
                        for (int j = 0; j < n; j++, v += d16)
                        {
                            T x = T.Load(v);
                            a0 = T.Fma(T.All(s0[j]), x, a0); a1 = T.Fma(T.All(s1[j]), x, a1);
                            a2 = T.Fma(T.All(s2[j]), x, a2); a3 = T.Fma(T.All(s3[j]), x, a3);
                        }

                        Keep(a0, context + ((long)i * h) + c, d - c, lanes);
                        if (rows > 1)
                            Keep(a1, context + ((long)(i + 1) * h) + c, d - c, lanes);
                        if (rows > 2)
                            Keep(a2, context + ((long)(i + 2) * h) + c, d - c, lanes);
                        if (rows > 3)
                            Keep(a3, context + ((long)(i + 3) * h) + c, d - c, lanes);
                    }
                }
            }
        }
        finally
        {
            pool.Return(buffer);
        }
    }

    // The first count lanes (all sixteen, but in the last columns of a head width that is no multiple of sixteen).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Keep<T>(T value, float* target, int count, float* lanes) where T : struct, IW16<T>
    {
        if (count >= Lanes)
        {
            T.Store(value, target);
            return;
        }

        T.Store(value, lanes);
        for (int e = 0; e < count; e++)
            target[e] = lanes[e];
    }
}
