#include <cstdio>
#include <vector>
#include <cmath>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <engine/KVCache.hpp>

static inline __hip_bfloat16 f2b(float x) { return __float2bfloat16(x); }
static inline float b2f(__hip_bfloat16 x) { return __bfloat162float(x); }

static void fill_token(std::vector<__hip_bfloat16> &buf,
                       int device_id, int layer, int prompt, int pos,
                       int kv_idx, int H, int D)
{
    const int HD = H * D;
    buf.resize(HD);
    for (int h = 0; h < H; ++h)
    {
        for (int d = 0; d < D; ++d)
        {
            int i = h * D + d;
            float v = 0.001f * (device_id * 10000000 +
                                kv_idx * 1000000 +
                                layer * 100000 +
                                prompt * 10000 +
                                pos * 1000 +
                                h * 100 +
                                d);
            buf[i] = f2b(v);
        }
    }
}

static bool allclose(const std::vector<__hip_bfloat16> &a,
                     const std::vector<__hip_bfloat16> &b,
                     float atol = 0.0f, float rtol = 0.0f)
{
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
    {
        float fa = b2f(a[i]), fb = b2f(b[i]);
        float ad = std::fabs(fa - fb);
        float rd = (std::fabs(fb) > 0.f) ? ad / std::fabs(fb) : (ad > 0.f ? 1.f : 0.f);
        if (!(ad <= atol || rd <= rtol))
            return false;
    }
    return true;
}

int main()
{
    int device_count = 0;
    HIP_CALL(hipGetDeviceCount(&device_count));
    if (device_count < 2)
    {
        std::fprintf(stderr, "need at least 2 HIP devices\n");
        return 1;
    }

    const int L = 2;
    const int batch_size = 4;
    const int H = 3;
    const int D = 8;
    const int T = 5;

    KVCache cache0(T, D, H, L, batch_size);
    KVCache cache1(T, D, H, L, batch_size);

    HIP_CALL(hipSetDevice(0));
    KVCache c0(T, D, H, L, batch_size);
    HIP_CALL(hipSetDevice(1));
    KVCache c1(T, D, H, L, batch_size);

    auto &dev0 = c0;
    auto &dev1 = c1;

    for (int dev = 0; dev <= 1; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        KVCache &cache = (dev == 0) ? dev0 : dev1;

        for (int l = 0; l < L; ++l)
        {
            for (int p = 0; p < batch_size; ++p)
            {
                for (int t = 0; t < T; ++t)
                {
                    std::vector<__hip_bfloat16> k_tok, v_tok;
                    fill_token(k_tok, dev, l, p, t, 0, H, D);
                    fill_token(v_tok, dev, l, p, t, 1, H, D);
                    cache.write_k_token(l, p, t, reinterpret_cast<const bf16 *>(k_tok.data()));
                    cache.write_v_token(l, p, t, reinterpret_cast<const bf16 *>(v_tok.data()));
                }
            }
        }
        HIP_CALL(hipDeviceSynchronize());
    }

    bool ok = true;

    for (int dev = 0; dev <= 1; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        KVCache &cache = (dev == 0) ? dev0 : dev1;

        for (int l = 0; l < L; ++l)
        {
            for (int p = 0; p < batch_size; ++p)
            {
                for (int t = 0; t < T; ++t)
                {
                    std::vector<__hip_bfloat16> ref_k, ref_v;
                    fill_token(ref_k, dev, l, p, t, 0, H, D);
                    fill_token(ref_v, dev, l, p, t, 1, H, D);

                    std::vector<__hip_bfloat16> got_k(H * D), got_v(H * D);
                    cache.read_k_token(l, p, t, reinterpret_cast<bf16 *>(got_k.data()));
                    cache.read_v_token(l, p, t, reinterpret_cast<bf16 *>(got_v.data()));
                    HIP_CALL(hipDeviceSynchronize());

                    if (!allclose(ref_k, got_k))
                    {
                        std::fprintf(stderr, "[dev%d] mismatch K L=%d P=%d T=%d\n", dev, l, p, t);
                        ok = false;
                        break;
                    }
                    if (!allclose(ref_v, got_v))
                    {
                        std::fprintf(stderr, "[dev%d] mismatch V L=%d P=%d T=%d\n", dev, l, p, t);
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                    break;
            }
            if (!ok)
                break;
        }
        if (!ok)
            break;
    }

    if (ok)
        std::printf("OK: KVCache layout [layer][KV][prompt][head][pos][d] verified on devices 0 and 1\n");
    return ok ? 0 : 2;
}