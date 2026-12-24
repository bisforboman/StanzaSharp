using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Text.Json.Nodes;
using StanzaSharp.Constituency;
using StanzaSharp.Depparse;
using StanzaSharp.Lemma;
using StanzaSharp.Mwt;
using StanzaSharp.Ner;
using StanzaSharp.Nn;
using StanzaSharp.Nn.Managed;
using StanzaSharp.Pos;
using StanzaSharp.Sentiment;
using StanzaSharp.Tokenize;
using TorchSharp;
using Xunit.Abstractions;
using static TorchSharp.torch;

namespace StanzaSharp.Tests;

/// <summary>
/// The managed backend's kernels (issue #29, docs/managed-backend-spike.md) against TorchSharp and the golden data, on
/// every <see cref="KernelPath"/> this machine runs natively. <see cref="Gemm.Path"/> and <see cref="ManagedThreads.Count"/>
/// are process-wide, and only this class sets them; xUnit runs a class's tests one at a time, and the collection runs
/// alone, so tests of the managed backend elsewhere never see another path.
/// </summary>
[Collection(ManagedKernelsCollection.Name)]
public class ManagedBackendTests(ITestOutputHelper output, ManagedBackendTests.Fixture fixture) : IClassFixture<ManagedBackendTests.Fixture>
{
    /// <summary>The word vectors and both backends' charlms, loaded on first use and shared by the class's tests (read-only).</summary>
    public sealed class Fixture : IDisposable
    {
        private readonly Lazy<Pretrain> _pretrain = new(() => Pretrain.Load(Repo.Model("pretrain/conll17")));
        private readonly Lazy<CharLanguageModel> _forward = new(() => CharLanguageModel.Load(Repo.Model("forward_charlm/1billion"))),
            _backward = new(() => CharLanguageModel.Load(Repo.Model("backward_charlm/1billion")));

        private readonly Lazy<ManagedCharLanguageModel> _managedForward = new(() => ManagedCharLanguageModel.Load(Repo.Model("forward_charlm/1billion"))),
            _managedBackward = new(() => ManagedCharLanguageModel.Load(Repo.Model("backward_charlm/1billion")));

        internal Pretrain Pretrain => _pretrain.Value;
        internal CharLanguageModel Forward => _forward.Value;
        internal CharLanguageModel Backward => _backward.Value;
        internal ManagedCharLanguageModel ManagedForward => _managedForward.Value;
        internal ManagedCharLanguageModel ManagedBackward => _managedBackward.Value;

        public void Dispose()
        {
            if (_forward.IsValueCreated)
                _forward.Value.Dispose();
            if (_backward.IsValueCreated)
                _backward.Value.Dispose();
            if (_pretrain.IsValueCreated)
                _pretrain.Value.Dispose();
        }
    }

    /// <summary>
    /// The paths to test: Vector512 and Vector256 only where they are hardware (elsewhere they would be emulated, never
    /// chosen). Vector512 needs AVX-512, which CI's x64 runners have only sometimes (docs/backends.md).
    /// </summary>
    private static readonly KernelPath[] NativePaths =
        [.. Enum.GetValues<KernelPath>().Where(p => p switch
        {
            KernelPath.Vector512 => Vector512.IsHardwareAccelerated,
            KernelPath.Vector256 => Vector256.IsHardwareAccelerated,
            _ => true,
        })];

    // Theory data are path names: KernelPath is internal, and a public test method can't take it.
    public static TheoryData<string> Paths() => [.. NativePaths.Select(p => p.ToString())];

    public static TheoryData<string, int, int, int, int> GemmCases()
    {
        var data = new TheoryData<string, int, int, int, int>();
        foreach (var path in NativePaths.Select(p => p.ToString()))
        {
            data.Add(path, 1, 7, 16, 1);
            data.Add(path, 37, 300, 125, 4); // ragged M, K over one K block, N not a whole panel
            data.Add(path, 200, 1024, 256, 8);
        }

        return data;
    }

    private static T With<T>(string path, int threads, Func<T> body) => With(Enum.Parse<KernelPath>(path), threads, body);

    /// <summary>Runs <paramref name="body"/> with the given path and thread count, then restores both.</summary>
    private static T With<T>(KernelPath path, int threads, Func<T> body)
    {
        var (beforePath, beforeThreads) = (Gemm.Path, ManagedThreads.Count);
        (Gemm.Path, ManagedThreads.Count) = (path, threads);
        try
        {
            return body();
        }
        finally
        {
            (Gemm.Path, ManagedThreads.Count) = (beforePath, beforeThreads);
        }
    }

    private static float[] Random(int n, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
    }

    private static float[] Unpad(float[] padded, int rows, int width, int paddedWidth) =>
        Enumerable.Range(0, rows).SelectMany(r => padded.AsSpan(r * paddedWidth, width).ToArray()).ToArray();

    [Theory]
    [MemberData(nameof(GemmCases))]
    public void Gemm_MatchesLinear(string path, int m, int k, int n, int threads)
    {
        var a = Random(m * k, 1);
        var w = Random(n * k, 2);
        var bias = Random(n, 3);
        var packed = new PackedMatrix(w, n, k);
        var paddedBias = new float[packed.PaddedN];
        bias.CopyTo(paddedBias, 0);
        var actual = Unpad(With(path, threads, () => Gemm.Run(a, m, packed, paddedBias)), m, n, packed.PaddedN);
        using var expected = nn.functional.linear(torch.tensor(a, [m, k]), torch.tensor(w, [n, k]), torch.tensor(bias));
        TokenizerTests.AssertClose(expected.data<float>().ToArray(), actual, 1e-4f, "gemm");
    }

    /// <summary>
    /// A GEMM column depends only on its 16-column panel: a panel view of a packed matrix (the highway LSTM's gate and
    /// gate/highway GEMMs) and a matrix packed from a panel-aligned row subset (depparse's per-scorer W1/W2) give the
    /// whole GEMM's columns bit for bit, ragged M and K over one K block included.
    /// </summary>
    [Theory]
    [MemberData(nameof(Paths))]
    [Trait("Backend", "Managed")]
    public void Gemm_ColumnPanelsAreIndependent(string path)
    {
        const int m = 37, k = 300, n = 7 * PackedMatrix.NR + 5, split = 3; // panels [0, 3) and [3, 8)
        var a = Random(m * k, 21);
        var w = Random(n * k, 22);
        var bias = Random(8 * PackedMatrix.NR, 23);
        var whole = new PackedMatrix(w, n, k);
        int cut = split * PackedMatrix.NR;
        var parts = new[]
        {
            (new PackedMatrix(whole, 0, split), 0),
            (new PackedMatrix(whole, split, whole.Panels - split), cut),
            (new PackedMatrix(w.AsSpan(cut * k), n - cut, k), cut),
        };
        var expected = With(path, 4, () => Gemm.Run(a, m, whole, bias));
        foreach (var (part, first) in parts)
        {
            var actual = With(path, 4, () => Gemm.Run(a, m, part, bias[first..]));
            for (int r = 0; r < m; r++)
            {
                for (int j = 0; j < part.N; j++)
                {
                    Assert.Equal(BitConverter.SingleToInt32Bits(expected[r * whole.PaddedN + first + j]),
                        BitConverter.SingleToInt32Bits(actual[r * part.PaddedN + j]));
                }
            }
        }
    }

    /// <summary>
    /// <see cref="Gemm.RunRows"/> gives rows the bits the whole GEMM gives them, in chunks of every remainder mod MR,
    /// with m % MR == 1 (the whole GEMM's last row through the single-row kernel) and not.
    /// </summary>
    [Theory]
    [MemberData(nameof(Paths))]
    public unsafe void Gemm_RowRangesGiveTheWholeGemmsBits(string path)
    {
        const int k = 300, n = 3 * PackedMatrix.NR;
        var w = new PackedMatrix(Random(n * k, 32), n, k);
        var bias = Random(n, 33);
        foreach (int m in new[] { 97, 100, 1 })
        {
            var a = Random(m * k, 31);
            var expected = With(path, 4, () => Gemm.Run(a, m, w, bias));
            foreach (int chunk in new[] { 1, 5, 7, 13, 96 })
            {
                var actual = new float[m * n];
                With(path, 4, () =>
                {
                    fixed (float* pa = a, pb = bias, pc = actual)
                    {
                        for (int r0 = 0; r0 < m; r0 += chunk)
                            Gemm.RunRows(pa + r0 * k, r0, Math.Min(m, r0 + chunk), m, k, w, pb, pc + r0 * n, n);
                    }

                    return 0;
                });
                Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), actual.Select(BitConverter.SingleToInt32Bits));
            }
        }
    }

    /// <summary>
    /// The LSTM step's blocked kernel against a scalar reference with the same order (each block of kb terms from zero,
    /// the blocks added up, init last), bit for bit: fused multiply-adds on the SIMD paths, a·b + c on Scalar.
    /// </summary>
    [Theory]
    [MemberData(nameof(Paths))]
    [Trait("Backend", "Managed")]
    public unsafe void KernelBlocked_SumsInBlocksThenAddsInit(string path)
    {
        const int nr = PackedMatrix.NR, k = 300, kb = 128;
        bool fused = path != nameof(KernelPath.Scalar) && (System.Runtime.Intrinsics.X86.Fma.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported);
        var a = Random(Gemm.MR * k, 11);
        var b = Random(k * nr, 12);
        var init = Random(Gemm.MR * nr, 13);
        var aRows = stackalloc float*[Gemm.MR];
        var initRows = stackalloc float*[Gemm.MR];
        var outRows = stackalloc float*[Gemm.MR];
        for (int mr = 1; mr <= Gemm.MR; mr++)
        {
            var expected = new float[mr * nr];
            for (int r = 0; r < mr; r++)
            {
                for (int j = 0; j < nr; j++)
                {
                    float sum = 0;
                    for (int k0 = 0; k0 < k; k0 += kb)
                    {
                        float block = 0;
                        for (int p = k0; p < Math.Min(k, k0 + kb); p++)
                            block = fused ? MathF.FusedMultiplyAdd(a[r * k + p], b[p * nr + j], block) : block + a[r * k + p] * b[p * nr + j];
                        sum = k0 == 0 ? block : sum + block;
                    }

                    expected[r * nr + j] = sum + init[r * nr + j];
                }
            }

            var actual = new float[Gemm.MR * nr];
            fixed (float* pa = a, pb = b, pi = init, po = actual)
            {
                for (int r = 0; r < Gemm.MR; r++)
                {
                    int row = Math.Min(r, mr - 1); // rows past mr repeat the last one, as the callers do
                    aRows[r] = pa + row * k;
                    initRows[r] = pi + row * nr;
                    outRows[r] = po + r * nr;
                }

                var (rows, panel, inits, outs) = ((nint)aRows, (nint)pb, (nint)initRows, (nint)outRows);
                With(path, 1, () =>
                {
                    Gemm.KernelBlocked(mr, (float**)rows, (float*)panel, k, kb, (float**)inits, (float**)outs);
                    return 0;
                });
            }

            Assert.Equal(expected, actual[..(mr * nr)]);
        }
    }

    /// <summary>
    /// Vector512 gives Vector256's bits: the same fused multiply-adds per output in the same order (two panels at a time in
    /// Gemm.Run, one in the others), and the same activations lane by lane. GEMMs with 1 to 7 and 97 rows,
    /// an odd panel count (pairs plus a single panel), K over one K block, row-invariant or not; the blocked LSTM kernel;
    /// the charlm (LSTM cells) and the tagger's highway biLSTM (gated tanh). On a machine without AVX-512 it only says so.
    /// </summary>
    [ModelFact]
    [Trait("Backend", "Managed")]
    public unsafe void Vector512_GivesVector256sBits()
    {
        if (!Vector512.IsHardwareAccelerated)
        {
            output.WriteLine("No accelerated Vector512 (AVX-512) on this machine: nothing to compare.");
            return;
        }

        static int[] Bits(float[] x) => [.. x.Select(BitConverter.SingleToInt32Bits)];
        const int k = 300, n = 5 * PackedMatrix.NR + 3;
        var w = new PackedMatrix(Random(n * k, 41), n, k);
        var bias = Random(w.PaddedN, 42);
        foreach (int m in new[] { 1, 2, 3, 4, 5, 6, 7, 97 })
        {
            var a = Random(m * k, 43 + m);
            foreach (bool invariant in new[] { false, true })
            {
                float[] Run(KernelPath path) => With(path, 4, () =>
                {
                    var c = new float[m * w.PaddedN];
                    fixed (float* pa = a, pb = bias, pc = c)
                        Gemm.Run(pa, m, k, w, pb, pc, w.PaddedN, rowInvariant: invariant);
                    return c;
                });
                Assert.Equal(Bits(Run(KernelPath.Vector256)), Bits(Run(KernelPath.Vector512)));
            }
        }

        var blockA = Random(Gemm.MR * k, 51);
        var panel = Random(k * PackedMatrix.NR, 52);
        var blockInit = Random(Gemm.MR * PackedMatrix.NR, 53);
        for (int mr = 1; mr <= Gemm.MR; mr++)
        {
            int rows = mr;
            float[] Blocked(KernelPath path) => With(path, 1, () =>
            {
                var o = new float[Gemm.MR * PackedMatrix.NR];
                var aRows = stackalloc float*[Gemm.MR];
                var inits = stackalloc float*[Gemm.MR];
                var outs = stackalloc float*[Gemm.MR];
                fixed (float* pa = blockA, pb = panel, pi = blockInit, po = o)
                {
                    for (int r = 0; r < Gemm.MR; r++)
                    {
                        aRows[r] = pa + Math.Min(r, rows - 1) * k;
                        inits[r] = pi + Math.Min(r, rows - 1) * PackedMatrix.NR;
                        outs[r] = po + r * PackedMatrix.NR;
                    }

                    Gemm.KernelBlocked(rows, aRows, pb, k, 128, inits, outs);
                }

                return o[..(rows * PackedMatrix.NR)];
            });
            Assert.Equal(Bits(Blocked(KernelPath.Vector256)), Bits(Blocked(KernelPath.Vector512)));
        }

        var words = File.ReadAllText(Path.Combine(Repo.Golden, "corpus.txt")).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var sentences = Enumerable.Range(0, 9).Select(i => (IReadOnlyList<string>)words.Skip(i * 13).Take(1 + i * 3).ToList()).ToList();
        float[] Charlm(KernelPath path) => [.. With(path, 4, () => fixture.ManagedForward.BuildCharRepresentation(sentences)).SelectMany(r => r)];
        Assert.Equal(Bits(Charlm(KernelPath.Vector256)), Bits(Charlm(KernelPath.Vector512)));

        var ckpt = Checkpoint.Load(Repo.Model("pos/combined_charlm"));
        var highway = new ManagedHighwayLstm(ckpt, ckpt.Root["model"]!, "taggerlstm", 2248, 200, 2);
        long[] lengths = [7, 30, 1, 12, 12];
        var input = Random((int)lengths.Sum() * 2248, 9);
        Assert.Equal(Bits(With(KernelPath.Vector256, 4, () => highway.Forward(input, lengths))),
            Bits(With(KernelPath.Vector512, 4, () => highway.Forward(input, lengths))));
    }

    /// <summary>A random bidirectional LSTM with its packed input, both as nn.LSTM and as <see cref="PackedLstm"/>.</summary>
    private sealed class RandomLstm
    {
        public readonly PackedLstm Managed;
        public readonly PackedMatrix W;
        public readonly float[] Bias, Input;
        public readonly long[] Lengths;
        public readonly int Rows;
        public readonly float[] Expected;

        public RandomLstm(int input, int hidden, long[] lengths, int seed)
        {
            using var _ = torch.no_grad();
            using var scope = NewDisposeScope();
            Lengths = lengths;
            torch.manual_seed(seed);
            var lstm = nn.LSTM(input, hidden, batchFirst: true, bidirectional: true);
            float[] P(string name) => lstm.get_parameter(name)!.data<float>().ToArray();
            var h0 = Random(2 * hidden, seed + 1);
            var c0 = Random(2 * hidden, seed + 2);
            var x = torch.randn(lengths.Length, lengths.Max(), input);
            var packed = nn.utils.rnn.pack_padded_sequence(x, torch.tensor(lengths), batch_first: true, enforce_sorted: false);
            var state = (torch.tensor(h0, [2, 1, hidden]).expand(2, lengths.Length, hidden).contiguous(),
                torch.tensor(c0, [2, 1, hidden]).expand(2, lengths.Length, hidden).contiguous());
            var (expected, _, _) = lstm.call(packed, state);
            Expected = expected.data.data<float>().ToArray();
            (W, Bias) = PackedLstm.PackInput(hidden, input, [P("weight_ih_l0"), P("weight_ih_l0_reverse")],
                [P("bias_ih_l0"), P("bias_ih_l0_reverse")], [P("bias_hh_l0"), P("bias_hh_l0_reverse")]);
            Managed = new PackedLstm(hidden, [P("weight_hh_l0"), P("weight_hh_l0_reverse")],
                [h0[..hidden], h0[hidden..]], [c0[..hidden], c0[hidden..]]);
            Input = packed.data.data<float>().ToArray();
            Rows = Input.Length / input;
        }

        public float[] Run(CancellationToken ct = default) =>
            Managed.Recur(Gemm.Run(Input, Rows, W, Bias), W.PaddedN, PackedLstm.BatchSizes(Lengths), ct);
    }

    [Theory]
    [MemberData(nameof(Paths))]
    public void PackedBiLstm_MatchesTorchLstm(string path)
    {
        // Unsorted lengths with ties: packing must be pack_padded_sequence's.
        var lstm = new RandomLstm(10, 12, [5, 3, 5, 1, 2, 4], 7);
        TokenizerTests.AssertClose(lstm.Expected, With(path, 4, () => lstm.Run()), 1e-5f, "bilstm");
    }

    /// <summary>An LSTM step's split (4 tasks per thread: 4 to 32 tasks over 32 panels here) never changes a bit.</summary>
    [Theory]
    [MemberData(nameof(Paths))]
    public void LstmStep_EveryThreadCountGivesTheSameBits(string path)
    {
        // Batch sizes 1 to 6: the 1-, 3- and 6-row kernels; 64 units are 16 panels per direction.
        var lstm = new RandomLstm(48, 64, [40, 33, 25, 17, 9, 2], 5);
        var expected = With(path, 1, () => lstm.Run());
        foreach (int threads in new[] { 2, 3, 5, 8 })
            Assert.Equal(expected, With(path, threads, () => lstm.Run()));
    }

    /// <summary>Depparse's arc dot product gives the scalar four-accumulator sum's bits on every path, tails included.</summary>
    [Theory]
    [MemberData(nameof(Paths))]
    [Trait("Backend", "Managed")]
    public void Dot_GivesTheScalarSumsBits(string path)
    {
        foreach (int n in new[] { 0, 1, 2, 3, 4, 5, 7, 8, 9, 400, 401, 403 })
        {
            var a = Random(n + 1, 60 + n).Select(x => x * 100).ToArray(); // one longer, as depparse's T row
            var b = Random(n, 61 + n);
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int q = 0;
            for (; q <= n - 4; q += 4)
            {
                s0 += (double)a[q] * b[q];
                s1 += (double)a[q + 1] * b[q + 1];
                s2 += (double)a[q + 2] * b[q + 2];
                s3 += (double)a[q + 3] * b[q + 3];
            }

            for (; q < n; q++)
                s0 += (double)a[q] * b[q];
            double expected = (s0 + s1) + (s2 + s3);
            Assert.Equal(BitConverter.DoubleToInt64Bits(expected), With(path, 1, () => BitConverter.DoubleToInt64Bits(Act.Dot(a, b))));
        }
    }

    [Fact]
    public void ConcurrentCalls_EqualSequentialOutput()
    {
        // Batches of 1 to 8 sequences hit the 1-, 3- and 6-row kernels; 64 units are 16 panels per direction.
        var lstms = Enumerable.Range(0, 8).Select(i => new RandomLstm(48, 64,
            Enumerable.Range(0, i + 1).Select(j => (long)(5 + (i * 7 + j * 13) % 40)).ToArray(), 100 + i)).ToArray();
        foreach (var path in NativePaths)
        {
            With(path, 4, () =>
            {
                var sequential = lstms.Select(l => l.Run()).ToArray();
                for (int i = 0; i < lstms.Length; i++)
                    TokenizerTests.AssertClose(lstms[i].Expected, sequential[i], 1e-5f, $"{path} lstm {i}");

                // 8 callers start together, each running every LSTM several times from its own offset.
                const int callers = 8, rounds = 5;
                var mismatches = 0;
                using var start = new Barrier(callers);
                var threads = Enumerable.Range(0, callers).Select(c => new Thread(() =>
                {
                    start.SignalAndWait();
                    for (int r = 0; r < rounds * lstms.Length; r++)
                    {
                        int i = (c + r) % lstms.Length;
                        if (!lstms[i].Run().AsSpan().SequenceEqual(sequential[i]))
                            Interlocked.Increment(ref mismatches);
                    }
                })).ToList();
                threads.ForEach(t => t.Start());
                threads.ForEach(t => t.Join());
                Assert.True(mismatches == 0, $"{path}: {mismatches} concurrent results differ from the sequential ones");
                return 0;
            });
        }
    }

    [Fact]
    public void Cancellation_StopsBetweenSteps_AndThePoolStaysUsable()
    {
        var lstm = new RandomLstm(32, 256, [3000, 2500, 2000], 11);
        With(Gemm.Detect(), 4, () =>
        {
            using (var canceled = new CancellationTokenSource())
            {
                canceled.Cancel();
                Assert.ThrowsAny<OperationCanceledException>(() => lstm.Run(canceled.Token));
            }

            // Canceled from inside the run once step 100 of 3000 starts: the check before that step throws, so no later
            // step runs (no timer, so a fast machine can't finish first).
            const int stopAt = 100;
            int last = -1;
            using (var later = new CancellationTokenSource())
            {
                PackedLstm.OnStep = s => { last = s; if (s == stopAt) later.Cancel(); };
                try
                {
                    Assert.ThrowsAny<OperationCanceledException>(() => lstm.Run(later.Token));
                }
                finally
                {
                    PackedLstm.OnStep = null;
                }
            }

            Assert.Equal(stopAt, last);
            TokenizerTests.AssertClose(lstm.Expected, lstm.Run(), 1e-4f, "after cancel");
            return 0;
        });
    }

    [Fact]
    [Trait("Backend", "Managed")]
    public void ParallelFor_RethrowsAWorkersException()
    {
        var error = With(Gemm.Path, 4, () => Assert.Throws<InvalidOperationException>(() =>
            ManagedThreads.For(16, i => { if (i == 9) throw new InvalidOperationException("item 9"); })));
        Assert.Equal("item 9", error.Message);
    }

    /// <summary>
    /// Round 32: when workers hold items far longer than the caller's (a preempted worker, simulated by a sleep), the pool
    /// puts workers to sleep; once regions run without such stalls, they come back. Every item runs either way.
    /// </summary>
    /// <remarks>
    /// The second half asserts that a worker comes back, not that all do: on a machine with fewer free cores than the
    /// region's 4 threads (2 here under taskset, the 3-core macOS runner at times), the pool's own threads keep being
    /// preempted, which is a real stall, so the pool settles at one shed worker or oscillates (1, 2, 1, ...) by design.
    /// Requiring 0 failed there about one run in three after 5 s and took up to 21 s when allowed 30. With enough cores
    /// the first half hands over 1, so "below the peak" is still 0.
    /// </remarks>
    [Fact]
    [Trait("Backend", "Managed")]
    public void ParallelFor_ShedsWorkersWhileJoinsStallAndBringsThemBack()
    {
        With(Gemm.Path, 4, () =>
        {
            int[] runs = new int[8];
            var watch = Stopwatch.StartNew();
            while (ManagedThreads.Shed == 0 && watch.ElapsedMilliseconds < 5000)
            {
                ManagedThreads.For(8, i =>
                {
                    Interlocked.Increment(ref runs[i]);
                    if (Thread.CurrentThread.Name?.StartsWith("managed-kernel") == true)
                        Thread.Sleep(3);
                });
            }

            Assert.True(ManagedThreads.Shed > 0, "no worker was shed");
            Assert.All(runs, r => Assert.Equal(runs[0], r));
            watch.Restart();
            int peak = ManagedThreads.Shed;
            while (ManagedThreads.Shed >= peak && watch.ElapsedMilliseconds < 20_000)
            {
                ManagedThreads.For(8, _ => Thread.SpinWait(100));
                peak = Math.Max(peak, ManagedThreads.Shed);
            }

            Assert.True(ManagedThreads.Shed < peak, $"no worker came back: {ManagedThreads.Shed} shed, {peak} at most");
            return 0;
        });

        // The pool keeps its shed workers until it is replaced, which a region at another thread count does, so the tests
        // after this one start with every worker awake.
        With(Gemm.Path, 3, () =>
        {
            ManagedThreads.For(2, _ => { });
            return 0;
        });
    }

    /// <summary>
    /// <see cref="VectorExp"/> (round 17) is the runtime's VectorN.Exp operation for operation: the same bits for every
    /// width this machine accelerates, over every 61st float bit pattern (70 million; all 2^32 matched on Vector256,
    /// with AVX off and with AVX2 off). Vector512 runs on the Benchmark workflow's avx512 jobs.
    /// </summary>
    [Fact]
    [Trait("Backend", "Managed")]
    public void VectorExp_GivesTheRuntimesBits()
    {
        long mismatches = 0;
        Parallel.For(0, 64, part =>
        {
            Span<uint> u = stackalloc uint[16];
            long bad = 0;
            for (ulong i = (ulong)part * 16 * 61; i < 1UL << 32; i += 64 * 16 * 61)
            {
                for (int j = 0; j < 16; j++)
                    u[j] = (uint)(i + (ulong)j * 61);
                var x = Vector512.Create<uint>(u).AsSingle();
                for (int h = 0; h < 2; h++)
                {
                    var x256 = h == 0 ? x.GetLower() : x.GetUpper();
                    bad += Vector256.EqualsAll(VectorExp.Exp(x256).AsUInt32(), Vector256.Exp(x256).AsUInt32()) ? 0 : 1;
                    foreach (var x128 in new[] { x256.GetLower(), x256.GetUpper() })
                        bad += Vector128.EqualsAll(VectorExp.Exp(x128).AsUInt32(), Vector128.Exp(x128).AsUInt32()) ? 0 : 1;
                }

                bad += Vector512.EqualsAll(VectorExp.Exp(x).AsUInt32(), Vector512.Exp(x).AsUInt32()) ? 0 : 1;
            }

            Interlocked.Add(ref mismatches, bad);
        });
        output.WriteLine($"Vector256 accelerated: {Vector256.IsHardwareAccelerated}, Vector512: {Vector512.IsHardwareAccelerated}");
        Assert.Equal(0, mismatches);
    }

    [ModelTheory]
    [MemberData(nameof(Paths))]
    [Trait("Backend", "Managed")]
    public void CharLanguageModels_MatchGoldenRepresentations(string path)
    {
        var golden = SafeTensorFile.Load(Path.Combine(Repo.Golden, "intermediates.safetensors"));
        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(Repo.Golden, "intermediates.json")))!["sentences"]!.AsArray();
        var sentences = index.Select(e => (IReadOnlyList<string>)e!["words"]!.AsArray().Select(w => w!.GetValue<string>()).ToList()).ToList();
        foreach (var direction in new[] { "forward", "backward" })
        {
            var charlm = direction == "forward" ? fixture.ManagedForward : fixture.ManagedBackward;
            var reps = With(path, Environment.ProcessorCount, () => charlm.BuildCharRepresentation(sentences));
            for (int i = 0; i < sentences.Count; i++)
                TokenizerTests.AssertClose(golden.Read<float>($"s{i}.charlm_{direction}"), reps[i], 1e-4f, $"{path} {direction} s{i}");
        }
    }

    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void HighwayLstm_MatchesTorchSharp(string path)
    {
        using var _ = torch.no_grad();
        using var scope = NewDisposeScope();
        var ckpt = Checkpoint.Load(Repo.Model("pos/combined_charlm"));
        var model = ckpt.Root["model"]!;
        using var reference = new HighwayLstm(ckpt, model, "taggerlstm", 2248, 200, 2);
        var managed = new ManagedHighwayLstm(ckpt, model, "taggerlstm", 2248, 200, 2);

        long[] lengths = [7, 30, 1, 12, 12];
        var input = Random((int)lengths.Sum() * 2248, 9);
        var expected = reference.Forward(Rnn.Pack(torch.tensor(input, [lengths.Sum(), 2248]), lengths)).data.data<float>().ToArray();
        TokenizerTests.AssertClose(expected, With(path, Environment.ProcessorCount, () => managed.Forward(input, lengths)), 1e-4f, $"{path} highway");
    }

    /// <summary>
    /// The seam's LSTM block against nn.LSTM through <see cref="Rnn.RunPacked"/>, on real checkpoints: the tokenizer's
    /// (hidden 64) and MWT's 2-layer encoder (hidden 50, padded to 52 units inside), with ragged lengths and a row at
    /// full width.
    /// </summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void ManagedLstm_MatchesRunPacked(string path)
    {
        using var _ = torch.no_grad();
        using var scope = NewDisposeScope();
        foreach (var (model, prefix, input, hidden, layers) in new[] { ("tokenize/combined_nocharlm", "rnn.", 41, 64, 1), ("mwt/combined", "encoder.", 50, 50, 2) })
        {
            var ckpt = Checkpoint.Load(Repo.Model(model));
            var state = ckpt.Root["model"]!;
            using var reference = nn.LSTM(input, hidden, numLayers: layers, batchFirst: true, bidirectional: true).LoadFrom(ckpt, state, prefix);
            var managed = new ManagedLstm(ckpt, state, prefix, input, hidden, layers, bidirectional: true);
            long[] lengths = [9, 3, 17, 1, 17, 6, 11];
            int width = 17;
            var x = Random(lengths.Length * width * input, 21);
            var expected = Rnn.RunPacked(reference, torch.tensor(x, [lengths.Length, width, input]), lengths).data<float>().ToArray();
            var actual = new float[expected.Length];
            With(path, 4, () => { managed.ForwardPadded(x, lengths.Length, width, lengths, actual); return 0; });
            TokenizerTests.AssertClose(expected, actual, 1e-5f, $"{path} {model}");
        }
    }

    /// <summary>
    /// <see cref="ManagedLstm.ForwardUnpacked"/> (sentiment's biLSTM) gives the bits of <see cref="ManagedLstm.ForwardPacked"/>
    /// on the same time-major rows, in chunks of several steps, of one step, and with n·width % MR == 1. Also with padding
    /// (<c>lengths</c>, every padding row the same input, its projection shared), the last row (the single-row kernel's
    /// when n·width % MR == 1) padding or real; there the filler must be asked for no other padding row.
    /// </summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public unsafe void ManagedLstm_UnpackedGivesThePackedBits(string path)
    {
        var ckpt = Checkpoint.Load(Repo.Model("sentiment/sstplus_charlm"));
        var lstm = new ManagedLstm(ckpt, ckpt.Root["params"]!["model"]!, "bilstm.", 2148, 300, 2, bidirectional: true);
        foreach (var (n, width, chunkRows, lengths) in new (int, int, int, int[]?)[]
        {
            (5, 13, 20, null), (7, 7, 1, null), (3, 9, 2048, null),
            (5, 13, 20, [13, 9, 13, 2, 1]), (7, 7, 1, [7, 6, 5, 5, 3, 1, 1]), (7, 7, 20, [3, 7, 1, 7, 2, 1, 7]), (3, 9, 2048, [9, 4, 4]),
        })
        {
            var x = Random(n * width * 2148, n);
            var padding = Random(2148, 99);
            bool IsPadding(int r) => lengths != null && r / n >= lengths[r % n];
            for (int r = 0; r < n * width; r++)
            {
                if (IsPadding(r))
                    padding.CopyTo(x, r * 2148);
            }

            var packed = new float[n * width * 600];
            var batchSizes = Enumerable.Repeat(n, width).ToArray();
            With(path, 4, () => { lstm.ForwardPacked(x, 2148, batchSizes, packed); return 0; });
            var unpacked = new float[n * width * 600];
            int paddingFilled = 0;
            With(path, 4, () =>
            {
                lstm.ForwardUnpacked(n, width, (r0, r1, dst) =>
                {
                    paddingFilled += Enumerable.Range(r0, r1 - r0).Count(IsPadding);
                    x.AsSpan(r0 * 2148, (r1 - r0) * 2148).CopyTo(new Span<float>(dst, (r1 - r0) * 2148));
                }, unpacked, chunkRows: chunkRows, lengths: lengths);
                return 0;
            });
            Assert.Equal(lengths == null ? 0 : 1, paddingFilled);
            for (int i = 0; i < n; i++)
            {
                for (int t = 0; t < width; t++)
                {
                    Assert.Equal(packed.AsSpan((t * n + i) * 600, 600).ToArray().Select(BitConverter.SingleToInt32Bits),
                        unpacked.AsSpan((i * width + t) * 600, 600).ToArray().Select(BitConverter.SingleToInt32Bits));
                }
            }
        }
    }

    /// <summary>
    /// Sentiment's strided (5, 5) filter (stride (1, 5), 8 channels) gives the scalar loop's bits on every path: the SIMD
    /// paths put the channels in lanes and must keep each channel's order of operations. Also 4 and 3 channels (Vector128
    /// lanes, scalar).
    /// </summary>
    [Theory]
    [MemberData(nameof(Paths))]
    public void SentimentStrided_GivesTheScalarLoopsBits(string path)
    {
        foreach (int channels in new[] { 8, 4, 3 })
        {
            const int height = 5, width = 5, h2 = 600, columns = 120, offset = 7, ld = 2000;
            int n = 3, tokens = 9, windows = tokens - height + 1;
            var z = Random(n * tokens * h2, 31);
            var weights = Random(channels * height * width, 32);
            var bias = Random(channels, 33);
            var conv = new ManagedSentimentNet.Conv(height, width, channels, columns, offset, null, weights, bias);
            var expected = new float[n * ld];
            for (int i = 0; i < n; i++)
            {
                for (int ch = 0; ch < channels; ch++)
                {
                    for (int col = 0; col < columns; col++)
                    {
                        float max = 0;
                        for (int t = 0; t < windows; t++)
                        {
                            float s = bias[ch];
                            for (int a = 0; a < height; a++)
                            {
                                for (int b = 0; b < width; b++)
                                    s += weights[(ch * height + a) * width + b] * z[(i * tokens + t + a) * h2 + col * width + b];
                            }

                            max = Math.Max(max, s);
                        }

                        expected[i * ld + offset + ch * columns + col] = max;
                    }
                }
            }

            var actual = new float[n * ld];
            With(path, 4, () => { ManagedSentimentNet.Strided(conv, z, n, tokens, h2, actual, ld); return 0; });
            Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), actual.Select(BitConverter.SingleToInt32Bits));
        }
    }

    /// <summary>The tokenizer's network, both backends on the same batch (one row at full width, as later windows run).</summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void TokenizerNet_ManagedMatchesTorchSharp(string path)
    {
        var ckpt = Checkpoint.Load(Repo.Model("tokenize/combined_nocharlm"));
        using var reference = new TokenizerNet(ckpt);
        var managed = new ManagedTokenizerNet(ckpt);
        long[] lengths = [40, 12, 1, 25];
        int width = 40, vocab = (int)ckpt.Shape(ckpt.Root["model"]!["embeddings.weight"])[0];
        var rng = new Random(5);
        var ids = Enumerable.Range(0, lengths.Length * width).Select(_ => (long)rng.Next(vocab)).ToArray();
        var feats = Enumerable.Range(0, lengths.Length * width * 9).Select(_ => rng.Next(4) == 0 ? 1f : 0f).ToArray();
        var expected = reference.Forward(ids, feats, null, lengths.Length, width, lengths, default);
        var actual = With(path, 4, () => managed.Forward(ids, feats, null, lengths.Length, width, lengths, default));
        output.WriteLine($"{path}: max |diff| {TokenizerTests.AssertClose(expected, actual, 1e-4f, path):E2}");
    }

    /// <summary>MWT's classifier network, both backends on the same batch of ragged rows.</summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void MwtNet_ManagedMatchesTorchSharp(string path)
    {
        var ckpt = Checkpoint.Load(Repo.Model("mwt/combined"));
        var config = ckpt.Root["config"]!;
        using var reference = new MwtNet(ckpt, config, 0);
        var managed = new ManagedMwtNet(ckpt, config);
        long[] lengths = [14, 3, 9, 14, 6];
        int width = 14, vocab = config["vocab_size"]!.GetValue<int>();
        var rng = new Random(8);
        var ids = Enumerable.Range(0, lengths.Length * width).Select(_ => (long)rng.Next(vocab)).ToArray();
        var expected = reference.Forward(ids, lengths.Length, width, lengths);
        var actual = With(path, 4, () => managed.Forward(ids, lengths.Length, width, lengths));
        output.WriteLine($"{path}: max |diff| {TokenizerTests.AssertClose(expected, actual, 1e-4f, path):E2}");
    }

    /// <summary>
    /// The character model, both variants: NER's (bidirectional, final states) and the tagger's (unidirectional,
    /// attention pooling), with words of 1 to 20 characters including unknown ones.
    /// </summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void CharacterModel_ManagedMatchesTorchSharp(string path)
    {
        using var _ = torch.no_grad();
        using var scope = NewDisposeScope();
        var words = "a The NER-tagger's charmodel reads every character: 𝔘nicode, ü, and supercalifragilistic !".Split(' ');
        foreach (var (name, bidirectional, attention) in new[] { ("ner/ontonotes-ww-multi_nocharlm", true, false), ("pos/combined_nocharlm", false, true) })
        {
            var ckpt = Checkpoint.Load(Repo.Model(name));
            var (model, config, vocab) = (ckpt.Root["model"]!, ckpt.Root["config"]!, ckpt.Root["vocab"]!["char"]!);
            using var reference = new CharacterModel(ckpt, model, config, vocab, "charmodel.", bidirectional, attention);
            var managed = new ManagedCharacterModel(ckpt, model, config, vocab, "charmodel.", bidirectional, attention);
            var expected = reference.ForwardWords([words.Select(reference.CharIds).ToList()]).data<float>().ToArray();
            var actual = With(path, 4, () => managed.Forward(words.Select(managed.CharIds).ToList()));
            output.WriteLine($"{path} {name}: max |diff| {TokenizerTests.AssertClose(expected, actual, 1e-5f, $"{path} {name}"):E2}");
        }
    }

    /// <summary>NER's network, both backends and both checkpoints, on one padded batch of real sentences (one alone at full width).</summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void NerNet_ManagedMatchesTorchSharp(string path)
    {
        var pretrain = fixture.Pretrain;
        var forward = fixture.Forward;
        var backward = fixture.Backward;
        var managedForward = fixture.ManagedForward;
        var managedBackward = fixture.ManagedBackward;
        var text = File.ReadAllText(Path.Combine(Repo.Golden, "corpus.txt")).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var sentences = new[] { 12, 3, 30, 1, 17 }.Select((n, i) => (IReadOnlyList<string>)Enumerable.Range(i * 31, n).Select(k => text[k % text.Length]).ToList()).ToList();
        foreach (var name in new[] { "ner/ontonotes-ww-multi_charlm", "ner/ontonotes-ww-multi_nocharlm" })
        {
            bool charlm = name.EndsWith("_charlm");
            using var reference = Ner.NerTagger.Load(Repo.Model(name), pretrain, charlm ? forward : null, charlm ? backward : null);
            using var managed = Ner.NerTagger.LoadManaged(Repo.Model(name), pretrain, charlm ? managedForward : null, charlm ? managedBackward : null);
            var expectedTags = reference.Predict(sentences, out var expected);
            var actualTags = With(path, 4, () => managed.Predict(sentences, out var e) is var t ? (t, e) : default);
            float diff = 0;
            for (int i = 0; i < sentences.Count; i++)
            {
                diff = Math.Max(diff, TokenizerTests.AssertClose(expected[i], actualTags.e[i], 1e-4f, $"{path} {name} s{i}"));
                Assert.Equal(expectedTags[i], actualTags.t[i]);
            }

            output.WriteLine($"{path} {name}: max |diff| {diff:E2}");
        }
    }

    /// <summary>
    /// German NER (conll03: the old checkpoint format, no delta embedding, fastText's 300-dimensional vectors, so
    /// input_transform sums over 2348 inputs), both backends, on one padded batch of real sentences.
    /// </summary>
    [GermanTheory]
    [MemberData(nameof(Paths))]
    public void NerNet_German_ManagedMatchesTorchSharp(string path)
    {
        using var pretrain = Pretrain.Load(Repo.Model("de", "pretrain/fasttextwiki"));
        using var forward = CharLanguageModel.Load(Repo.Charlm("de", forward: true));
        using var backward = CharLanguageModel.Load(Repo.Charlm("de", forward: false));
        var text = File.ReadAllText(Path.Combine(Repo.GoldenFor("de"), "validation_news.txt")).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var sentences = new[] { 12, 3, 30, 1, 17 }.Select((n, i) => (IReadOnlyList<string>)Enumerable.Range(i * 31, n).Select(k => text[k % text.Length]).ToList()).ToList();
        var model = Repo.Model("de", "ner/conll03");
        using var reference = Ner.NerTagger.Load(model, pretrain, forward, backward);
        using var managed = Ner.NerTagger.LoadManaged(model, pretrain,
            ManagedCharLanguageModel.Load(Repo.Charlm("de", forward: true)), ManagedCharLanguageModel.Load(Repo.Charlm("de", forward: false)));
        var expectedTags = reference.Predict(sentences, out var expected);
        var actualTags = With(path, 4, () => managed.Predict(sentences, out var e) is var t ? (t, e) : default);
        float diff = 0;
        for (int i = 0; i < sentences.Count; i++)
        {
            diff = Math.Max(diff, TokenizerTests.AssertClose(expected[i], actualTags.e[i], 1e-4f, $"{path} s{i}"));
            Assert.Equal(expectedTags[i], actualTags.t[i]);
        }

        output.WriteLine($"{path} conll03: max |diff| {diff:E2}");
    }

    /// <summary>
    /// The tagger's network, both backends and both checkpoints, on one batch of real sentences (one with a word
    /// simplify_punct changes). With the charlms, the managed tagger's cache entries (arrays) match the TorchSharp one's.
    /// </summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void PosNet_ManagedMatchesTorchSharp(string path)
    {
        var pretrain = fixture.Pretrain;
        var forward = fixture.Forward;
        var backward = fixture.Backward;
        var managedForward = fixture.ManagedForward;
        var managedBackward = fixture.ManagedBackward;
        var text = File.ReadAllText(Path.Combine(Repo.Golden, "corpus.txt")).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var sentences = new[] { 12, 3, 30, 1, 17 }.Select((n, i) => (IReadOnlyList<string>)Enumerable.Range(i * 31, n).Select(k => text[k % text.Length]).ToList()).ToList();
        sentences.Add(["Really", "?!"]);
        var keys = sentences.Select(_ => (Sentence?)new Sentence()).ToList();
        foreach (var name in new[] { "pos/combined_charlm", "pos/combined_nocharlm" })
        {
            bool charlm = name.EndsWith("_charlm");
            using var reference = Pos.PosTagger.Load(Repo.Model(name), pretrain, charlm ? forward : null, charlm ? backward : null);
            using var managed = Pos.PosTagger.LoadManaged(Repo.Model(name), pretrain, charlm ? managedForward : null, charlm ? managedBackward : null);
            using var referenceCache = new CharlmCache();
            using var managedCache = new CharlmCache();
            var expectedTags = reference.Predict(sentences, out var expected, referenceCache, keys);
            var actualTags = With(path, 4, () => managed.Predict(sentences, out var e, managedCache, keys) is var t ? (t, e) : default);
            float diff = 0, cacheDiff = 0;
            for (int i = 0; i < sentences.Count; i++)
            {
                diff = Math.Max(diff, TokenizerTests.AssertClose(expected[i], actualTags.e[i], 1e-4f, $"{path} {name} s{i}"));
                Assert.Equal(expectedTags[i], actualTags.t[i]);
                bool kept = referenceCache.TryGetArrays(keys[i]!, out var r);
                Assert.Equal(kept, managedCache.TryGetArrays(keys[i]!, out var m));
                Assert.Equal(charlm && i < sentences.Count - 1, kept); // not the one simplify_punct changed
                if (kept)
                {
                    cacheDiff = Math.Max(cacheDiff, Math.Max(TokenizerTests.AssertClose(r.Forward, m.Forward, 1e-4f, $"{path} s{i} forward"),
                        TokenizerTests.AssertClose(r.Backward, m.Backward, 1e-4f, $"{path} s{i} backward")));
                }
            }

            output.WriteLine($"{path} {name}: UPOS scores max |diff| {diff:E2}, cached charlm max |diff| {cacheDiff:E2}");
        }
    }

    /// <summary>The managed tagger's UPOS logits against Python Stanza's (both packages' golden intermediates) on every path, at TorchSharp's 1e-4.</summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void PosUposLogits_MatchGoldenOnEveryPath(string path)
    {
        var pretrain = fixture.Pretrain;
        var managedForward = fixture.ManagedForward;
        var managedBackward = fixture.ManagedBackward;
        foreach (var (name, golden) in new[] { ("pos/combined_charlm", Repo.Golden), ("pos/combined_nocharlm", Path.Combine(Repo.Golden, "fast")) })
        {
            bool charlm = name.EndsWith("_charlm");
            using var tagger = Pos.PosTagger.LoadManaged(Repo.Model(name), pretrain, charlm ? managedForward : null, charlm ? managedBackward : null);
            var tensors = SafeTensorFile.Load(Path.Combine(golden, "intermediates.safetensors"));
            var index = JsonNode.Parse(File.ReadAllText(Path.Combine(golden, "intermediates.json")))!["sentences"]!.AsArray();
            var sentences = index.Select(e => (IReadOnlyList<string>)e!["words"]!.AsArray().Select(w => w!.GetValue<string>()).ToList()).ToList();
            var (tags, logits) = With(path, 4, () => (tagger.Predict(sentences, out var l), l));
            float diff = 0;
            for (int i = 0; i < sentences.Count; i++)
            {
                diff = Math.Max(diff, TokenizerTests.AssertClose(tensors.Read<float>($"s{i}.pos.upos_logits"), logits[i], 1e-4f, $"{path} {name} s{i}"));
                Assert.Equal(index[i]!["xpos"]!.AsArray().Select(x => x!.GetValue<string>()), tags[i].Select(t => t.Xpos));
            }

            output.WriteLine($"{path} {name}: UPOS logits max |diff| vs Python {diff:E2}");
        }
    }

    /// <summary>
    /// The parser's network, both backends and both checkpoints, on one padded batch of golden sentences (Stanza's tags and
    /// lemmas; lengths 4 to 40, plus one with a word simplify_punct changes): arc log-probs of every real row against
    /// every column (padding included) and label scores of every real pair at 1e-4, identical parses.
    /// </summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void DepparseNet_ManagedMatchesTorchSharp(string path)
    {
        var pretrain = fixture.Pretrain;
        var forward = fixture.Forward;
        var backward = fixture.Backward;
        var managedForward = fixture.ManagedForward;
        var managedBackward = fixture.ManagedBackward;
        var doc = Conllu.Read(File.ReadAllText(Path.Combine(Repo.Golden, "depparse", "corpus.conllu")));
        var batch = doc.Sentences.Select(s => (IReadOnlyList<Word>)s.Words.ToList()).Where(s => s.Count <= 40)
            .DistinctBy(s => s.Count / 4)
            .OrderByDescending(s => s.Count)
            .ToList();
        batch.Add([new Word { Text = "Really", Upos = "ADV", Xpos = "RB", Lemma = "really" }, new Word { Text = "?!", Upos = "PUNCT", Xpos = ".", Lemma = "?!" }]);
        foreach (var name in new[] { "depparse/combined_charlm", "depparse/combined_nocharlm" })
        {
            bool charlm = name.EndsWith("_charlm");
            using var reference = Depparse.DependencyParser.Load(Repo.Model(name), pretrain, charlm ? forward : null, charlm ? backward : null);
            using var managed = Depparse.DependencyParser.LoadManaged(Repo.Model(name), pretrain, charlm ? managedForward : null, charlm ? managedBackward : null);
            var expected = reference.Scores(batch, labelScores: true);
            var (actual, parses) = With(path, 4, () => (managed.Scores(batch, labelScores: true), managed.Parse(batch)));
            int width = expected.Width, relations = expected.Relations;
            Assert.Equal(width, actual.Width);
            float arcs = 0, labels = 0;
            for (int b = 0; b < batch.Count; b++)
            {
                int n = batch[b].Count + 1;
                var rows = Enumerable.Range((b * width) * width, n * width).ToArray();
                Assert.Equal(rows.Select(k => float.IsNegativeInfinity(expected.ArcLogProbs[k])), rows.Select(k => float.IsNegativeInfinity(actual.ArcLogProbs[k])));
                float[] Finite(float[] a) => rows.Select(k => float.IsNegativeInfinity(a[k]) ? 0 : a[k]).ToArray();
                arcs = Math.Max(arcs, TokenizerTests.AssertClose(Finite(expected.ArcLogProbs), Finite(actual.ArcLogProbs), 1e-4f, $"{path} {name} s{b} arcs"));
                var pairs = Enumerable.Range(0, n).SelectMany(i => Enumerable.Range(((b * width + i) * width) * relations, n * relations)).ToArray();
                labels = Math.Max(labels, TokenizerTests.AssertClose(pairs.Select(k => expected.LabelScores![k]).ToArray(),
                    pairs.Select(k => actual.LabelScores![k]).ToArray(), 1e-4f, $"{path} {name} s{b} labels"));
            }

            var expectedParses = reference.Parse(batch);
            for (int b = 0; b < batch.Count; b++)
                Assert.Equal(expectedParses[b], parses[b]);
            output.WriteLine($"{path} {name}: {batch.Count} sentences, width {width}: arc log-probs max |diff| {arcs:E2}, label scores {labels:E2}");
        }
    }

    /// <summary>The managed parser's arc and label log-probs against Python Stanza's (both packages' golden intermediates) on every path, at TorchSharp's 1e-4.</summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void DepparseScores_MatchGoldenOnEveryPath(string path)
    {
        var pretrain = fixture.Pretrain;
        var managedForward = fixture.ManagedForward;
        var managedBackward = fixture.ManagedBackward;
        foreach (var (name, golden, prefix) in new[] { ("depparse/combined_charlm", Path.Combine(Repo.Golden, "depparse"), ""), ("depparse/combined_nocharlm", Path.Combine(Repo.Golden, "fast"), "depparse.") })
        {
            bool charlm = name.EndsWith("_charlm");
            using var parser = Depparse.DependencyParser.LoadManaged(Repo.Model(name), pretrain, charlm ? managedForward : null, charlm ? managedBackward : null);
            var tensors = SafeTensorFile.Load(Path.Combine(golden, "intermediates.safetensors"));
            var doc = Conllu.Read(File.ReadAllText(Path.Combine(golden, "corpus.conllu")));
            float arcs = 0, labels = 0;
            for (int i = 0; i < 3; i++)
            {
                var scores = With(path, 4, () => parser.Scores([doc.Sentences[i].Words.ToList()], labelScores: true));
                var (a, l) = DepparseTests.AssertScoresMatch(scores, tensors.Read<float>($"s{i}.{prefix}unlabeled"), tensors.Read<float>($"s{i}.{prefix}deprel"), $"{path} {name} s{i}");
                (arcs, labels) = (Math.Max(arcs, a), Math.Max(labels, l));
            }

            output.WriteLine($"{path} {name}: arc log-probs max |diff| vs Python {arcs:E2}, label log-probs {labels:E2}");
        }
    }

    /// <summary>
    /// The sentiment classifier's network, both backends, on one padded batch of real words (lengths 1 to 30, so the
    /// LSTM and convolutions run over padding): logits at 1e-4, identical labels. Then the managed one with a cache
    /// holding both entry forms (TorchSharp tensors and managed arrays), against itself without the cache.
    /// </summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void SentimentNet_ManagedMatchesTorchSharp(string path)
    {
        var pretrain = fixture.Pretrain;
        var forward = fixture.Forward;
        var backward = fixture.Backward;
        var managedForward = fixture.ManagedForward;
        var managedBackward = fixture.ManagedBackward;
        var text = File.ReadAllText(Path.Combine(Repo.Golden, "corpus.txt")).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var sentences = new[] { 12, 3, 30, 1, 17, 8 }.Select((n, i) => (IReadOnlyList<string>)Enumerable.Range(i * 31, n).Select(k => text[k % text.Length]).ToList()).ToList();
        using var reference = Sentiment.SentimentClassifier.Load(Repo.Model("sentiment/sstplus_charlm"), pretrain, forward, backward);
        using var managed = Sentiment.SentimentClassifier.LoadManaged(Repo.Model("sentiment/sstplus_charlm"), pretrain, managedForward, managedBackward);
        var expectedLabels = reference.Classify(sentences, out var expected);
        var (labels, logits) = With(path, 4, () => (managed.Classify(sentences, out var l), l));
        Assert.Equal(expectedLabels, labels);
        float diff = 0;
        for (int i = 0; i < sentences.Count; i++)
            diff = Math.Max(diff, TokenizerTests.AssertClose(expected[i], logits[i], 1e-4f, $"{path} s{i}"));

        using var cache = new CharlmCache();
        var keys = sentences.Select(_ => (Sentence?)new Sentence()).ToList();
        var torchReps = (forward.BuildCharRepresentation(sentences), backward.BuildCharRepresentation(sentences));
        var managedReps = (managedForward.BuildCharRepresentation(sentences), managedBackward.BuildCharRepresentation(sentences));
        for (int i = 0; i < sentences.Count; i++)
        {
            Assert.True(i % 2 == 0
                ? cache.TryAdd(keys[i]!, torchReps.Item1[i], torchReps.Item2[i])
                : cache.TryAdd(keys[i]!, managedReps.Item1[i], managedReps.Item2[i], sentences[i].Count));
        }

        var (cachedLabels, cachedLogits) = With(path, 4, () => (managed.Classify(sentences, out var l, cache, keys), l));
        Assert.Equal(labels, cachedLabels);
        float cacheDiff = 0;
        for (int i = 0; i < sentences.Count; i++)
            cacheDiff = Math.Max(cacheDiff, TokenizerTests.AssertClose(logits[i], cachedLogits[i], 1e-4f, $"{path} cached s{i}"));
        output.WriteLine($"{path}: logits max |diff| {diff:E2}; with cached tensors and arrays {cacheDiff:E2}");
    }

    /// <summary>
    /// The lemmatizer's seq2seq network, both backends, on every word the golden lemma files send to the model (612 since the re-upload adopted 2026-12-06, #279; each
    /// file's misses as one Predict call, as the pipeline batches them) plus words.json: the same number of decoder steps,
    /// identical decoding and edits. Reports each step's log-prob drift (all entries, and those within 10 of the row's
    /// maximum) and the smallest top-2 margin of a row still decoding, on either backend: the room the greedy argmax has.
    /// </summary>
    /// <remarks>
    /// The log-probs are reported, not asserted: no tolerance exists for them yet (TorchSharp's lemmatizer is tested on
    /// its discrete output only), and 1e-4 is out of reach for both backends. On words.json, against Stanza run in float64,
    /// Stanza's own float32 is 2.9e-4 off, TorchSharp 2.7e-4 and the managed net 3.8e-4 (near the top: 1.6e-4, 1.4e-4,
    /// 1.3e-4); the decoder recurrence amplifies float noise. Owner's decision (2026-10-08): exact output plus the reported margin.
    /// </remarks>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void LemmaNet_ManagedMatchesTorchSharp(string path)
    {
        using var reference = Lemma.Lemmatizer.Load(Repo.Model("lemma/combined_nocharlm"));
        using var managed = Lemma.Lemmatizer.Load(Repo.Model("lemma/combined_nocharlm"), backend: Backend.Managed);
        var calls = Directory.GetFiles(Path.Combine(Repo.Golden, "lemma"), "*.conllu").Order().Select(file =>
            Conllu.Read(File.ReadAllText(file)).Sentences.SelectMany(s => s.Words)
                .Where(w => reference.Lookup(w.Text, w.Upos) == null)
                .Select(w => new Word { Text = w.Text, Upos = w.Upos })
                .ToList()).ToList();
        calls.Add(JsonNode.Parse(File.ReadAllText(Path.Combine(Repo.Golden, "lemma", "words.json")))!.AsArray()
            .Select(g => new Word { Text = (string)g!["word"]!, Upos = (string)g["upos"]! })
            .ToList());
        Assert.Equal(612, calls.SkipLast(1).Sum(c => c.Count));

        double diff = 0, nearTop = 0, margin = double.PositiveInfinity;
        int steps = 0;
        static double Margin(ReadOnlySpan<float> row)
        {
            float first = float.NegativeInfinity, second = float.NegativeInfinity;
            foreach (var x in row)
            {
                if (x > first)
                    (first, second) = (x, first);
                else if (x > second)
                    second = x;
            }

            return first - second;
        }

        foreach (var words in calls)
        {
            var expectedSteps = new List<(float[] LogProbs, int Columns)>();
            var expected = reference.Predict(words, onStep: (l, c, _) => expectedSteps.Add(((float[])l.Clone(), c)));
            int k = 0;
            var actual = With(path, 4, () => managed.Predict(words, onStep: (l, c, done) =>
            {
                var (e, columns) = expectedSteps[k++];
                Assert.Equal(columns, c);
                for (int r = 0; r < done.Length; r++)
                {
                    var er = e.AsSpan(r * c, c);
                    var ar = l.AsSpan(r * c, c);
                    float top = float.NegativeInfinity;
                    foreach (var x in er)
                        top = Math.Max(top, x);
                    for (int v = 0; v < c; v++)
                    {
                        double d = Math.Abs(er[v] - ar[v]);
                        diff = Math.Max(diff, d);
                        if (er[v] > top - 10)
                            nearTop = Math.Max(nearTop, d);
                    }

                    if (!done[r])
                        margin = Math.Min(margin, Math.Min(Margin(er), Margin(ar)));
                }
            }));
            Assert.Equal(expectedSteps.Count, k);
            steps += k;
            Assert.Equal(expected.Decoded, actual.Decoded);
            Assert.Equal(expected.Edits, actual.Edits);
        }

        output.WriteLine($"{path}: {calls.Sum(c => c.Count)} words, {steps} decoder steps: log-probs max |diff| {diff:E2} "
            + $"(within 10 of the top {nearTop:E2}), smallest top-2 margin {margin:E2}");
    }

    /// <summary>
    /// The constituency parser, both backends: the golden transition scores (Python, 3 sentences) at the parser's 1e-3, then
    /// every pipeline.conllu sentence (Stanza's words and XPOS) with identical trees and step scores at 1e-3. Then the managed
    /// net's per-state arithmetic: a stack push, a composition and a score of 7 states equal, bitwise, those of each state alone.
    /// </summary>
    [ModelTheory]
    [MemberData(nameof(Paths))]
    public void ConstituencyParser_ManagedMatchesTorchSharpAndGolden(string path)
    {
        var pretrain = fixture.Pretrain;
        var forward = fixture.Forward;
        var backward = fixture.Backward;
        var managedForward = fixture.ManagedForward;
        var managedBackward = fixture.ManagedBackward;
        var model = Repo.Model("constituency/ptb3-revised_charlm");
        using var reference = Constituency.ConstituencyParser.Load(model, pretrain, forward, backward);
        using var managed = Constituency.ConstituencyParser.LoadManaged(model, pretrain, managedForward, managedBackward);

        var tensors = SafeTensorFile.Load(Path.Combine(Repo.Golden, "intermediates.safetensors"));
        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(Repo.Golden, "intermediates.json")))!["sentences"]!.AsArray();
        var golden = index.Select(e => (IReadOnlyList<(string, string)>)e!["words"]!.AsArray().Select(w => w!.GetValue<string>())
            .Zip(e["xpos"]!.AsArray().Select(t => t!.GetValue<string>()))
            .ToList()).ToList();
        var goldenScores = new List<List<float[]>>();
        With(path, 4, () => managed.Parse(golden, goldenScores));
        float goldenDiff = 0;
        for (int i = 0; i < golden.Count; i++)
        {
            goldenDiff = Math.Max(goldenDiff, TokenizerTests.AssertClose(tensors.Read<float>($"s{i}.constituency.scores"),
                goldenScores[i].SelectMany(r => r).ToArray(), 1e-3f, $"{path} s{i}"));
        }

        var sentences = Conllu.Read(File.ReadAllText(Path.Combine(Repo.Golden, "pipeline.conllu"))).Sentences
            .Select(s => (IReadOnlyList<(string, string)>)s.Words.Select(w => (w.Text, w.Xpos!)).ToList())
            .ToList();
        var (expectedScores, actualScores) = (new List<List<float[]>>(), new List<List<float[]>>());
        var expected = reference.Parse(sentences, expectedScores);
        var actual = With(path, 4, () => managed.Parse(sentences, actualScores));
        Assert.Equal(expected.Select(t => t?.ToString()), actual.Select(t => t?.ToString()));
        float diff = 0;
        for (int i = 0; i < sentences.Count; i++)
            diff = Math.Max(diff, TokenizerTests.AssertClose(expectedScores[i].SelectMany(r => r).ToArray(), actualScores[i].SelectMany(r => r).ToArray(), 1e-3f, $"{path} s{i}"));
        output.WriteLine($"{path}: transition scores max |diff| vs Python {goldenDiff:E2}; {sentences.Count} sentences, "
            + $"{expectedScores.Sum(s => s.Count)} steps vs TorchSharp {diff:E2}");

        // Per-state arithmetic: 7 states (rows 0..5 a full 6-row block, row 6 alone in the next) against each state alone.
        var net = new Constituency.ManagedConstituencyNet(Checkpoint.Load(model), pretrain, managedForward, managedBackward);
        var words = net.EncodeWords([new([.. sentences[0].Select(x => x.Item1)], [.. sentences[0].Select(_ => 5L)],
            [.. sentences[0].Select(_ => 2L)], [.. sentences[0].Select(_ => 2L)], null)], null, default)[0];
        int rows = sentences[0].Count + 2;
        var inputs = Enumerable.Range(0, 7).Select(i => (object)Random(((float[])net.Word(words, 0)).Length, 40 + i)).ToList();
        var starts = Enumerable.Repeat(net.ConstituentStart, 7).ToList();
        With(path, 4, () =>
        {
            var parents = net.PushConstituents(starts, inputs, default); // 7 different states
            var transitions = net.PushTransitions(Enumerable.Repeat(net.TransitionStart, 7).ToList(), [.. Enumerable.Range(0, 7)], default);
            var together = net.PushConstituents(parents, inputs, default);
            var composed = net.Compose([.. inputs.Select((x, i) => (IReadOnlyList<object>)[x, inputs[(i + 1) % 7]])], default);
            var scores = new float[7 * 29];
            net.Score([.. Enumerable.Range(0, 7).Select(i => (words, i % rows, transitions[i], parents[i]))], scores, default);
            float[] Field(object state, string name) => (float[])state.GetType().GetField(name)!.GetValue(state)!;
            for (int i = 0; i < 7; i++)
            {
                var alone = net.PushConstituents([parents[i]], [inputs[i]], default)[0];
                Assert.Equal(Field(together[i], "H"), Field(alone, "H"));
                Assert.Equal(Field(together[i], "C"), Field(alone, "C"));
                Assert.Equal(Constituency.ManagedConstituencyNet.Vector(composed[i]),
                    Constituency.ManagedConstituencyNet.Vector(net.Compose([[inputs[i], inputs[(i + 1) % 7]]], default)[0]));
                var aloneScores = new float[29];
                net.Score([(words, i % rows, transitions[i], parents[i])], aloneScores, default);
                Assert.Equal(scores.AsSpan(i * 29, 29).ToArray(), aloneScores);
            }

            return 0;
        });
    }

    /// <summary>
    /// Times managed vs TorchSharp for both charlms and the tagger's highway biLSTM on a modest input, on every path
    /// this machine runs natively, so CI logs show each OS and architecture (Arm64 included). Never fails on speed.
    /// </summary>
    [ModelFact]
    public void Speed_IsReported()
    {
        using var _ = torch.no_grad();
        int threads = torch.get_num_threads();

        // 16 pseudo-sentences of 20 words from corpus.txt (no tokenizer needed).
        var words = File.ReadAllText(Path.Combine(Repo.Golden, "corpus.txt")).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var sentences = Enumerable.Range(0, 16)
            .Select(i => (IReadOnlyList<string>)Enumerable.Range(i * 20, 20).Select(j => words[j % words.Length]).ToList())
            .ToList();
        long[] lengths = [.. sentences.Select(s => (long)s.Count)];
        var input = Random((int)lengths.Sum() * 2248, 5);

        var lms = new[] { "forward", "backward" }.Select(d => Repo.Model($"{d}_charlm/1billion"))
            .Select(p => (Torch: CharLanguageModel.Load(p), Managed: ManagedCharLanguageModel.Load(p)))
            .ToArray();
        var ckpt = Checkpoint.Load(Repo.Model("pos/combined_charlm"));
        using var highway = new HighwayLstm(ckpt, ckpt.Root["model"]!, "taggerlstm", 2248, 200, 2);
        var managedHighway = new ManagedHighwayLstm(ckpt, ckpt.Root["model"]!, "taggerlstm", 2248, 200, 2);

        static double Median(Action run)
        {
            run(); // warm-up
            var times = new List<double>();
            for (int i = 0; i < 3; i++)
            {
                var watch = Stopwatch.StartNew();
                run();
                times.Add(watch.Elapsed.TotalMilliseconds);
            }

            return times.Order().ElementAt(1);
        }

        void Report(string line)
        {
            output.WriteLine(line);
            Console.WriteLine(line);
        }

        double torchCharlm = Median(() =>
        {
            foreach (var (lm, _) in lms)
            {
                foreach (var t in lm.BuildCharRepresentation(sentences))
                    t.Dispose();
            }
        });
        double torchHighway = Median(() =>
        {
            using var scope = NewDisposeScope();
            highway.Forward(Rnn.Pack(torch.tensor(input, [lengths.Sum(), 2248]), lengths), disposeInput: true);
        });
        Report($"managed-backend speed: {RuntimeInformation.OSDescription}, {RuntimeInformation.ProcessArchitecture}, "
               + $"{Environment.ProcessorCount} logical CPUs, torch threads {threads}, detected path {Gemm.Detect()}, "
               + $"{sentences.Count} sentences / {lengths.Sum()} words");
        Report($"  TorchSharp: charlm {torchCharlm,8:F1} ms, highway {torchHighway,8:F1} ms");
        foreach (var path in NativePaths)
        {
            var (charlm, hw) = With(path, threads, () => (
                Median(() =>
                {
                    foreach (var (_, lm) in lms)
                        lm.BuildCharRepresentation(sentences);
                }),
                Median(() => managedHighway.Forward(input, lengths))));
            Report($"  {path,-10}: charlm {charlm,8:F1} ms ({charlm / torchCharlm:F2}x), highway {hw,8:F1} ms ({hw / torchHighway:F2}x)");
        }
    }
}

/// <summary>
/// Tests that set <see cref="Gemm.Path"/> or <see cref="ManagedThreads.Count"/> run here, alone (after the parallel
/// collections), so the managed backend's golden tests elsewhere always run on the detected path.
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class ManagedKernelsCollection
{
    public const string Name = "Managed kernels";
}
