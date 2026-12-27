#include <string>
#include <exception>
#include <iostream>
#include <fstream>
#include <vector>
#include <hip/hip_runtime.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <nlohmann/json.hpp>
#include <utils.hpp>

void print_hip_devices()
{
    int count = 0;
    HIP_CALL(hipGetDeviceCount(&count));
    if (count == 0)
    {
        std::cerr << "[ERROR] 没有可用的 HIP 设备\n";
        exit(1);
    }

    std::cout << "[INFO] 共检测到 " << count << " 张 GPU:\n";
    for (int i = 0; i < count; ++i)
    {
        hipDeviceProp_t prop;
        HIP_CALL(hipGetDeviceProperties(&prop, i));
        std::cout << "  - device[" << i << "]: " << prop.name
                  << ", totalGlobalMem = " << (prop.totalGlobalMem >> 20) << " MiB\n";
    }

    size_t freeB, totalB;
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipMemGetInfo(&freeB, &totalB));
    std::cout << "[DEV0] free=" << (freeB >> 20) << " MiB / " << (totalB >> 20) << " MiB\n";
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipMemGetInfo(&freeB, &totalB));
    std::cout << "[DEV1] free=" << (freeB >> 20) << " MiB / " << (totalB >> 20) << " MiB\n";
}

std::vector<std::string> splite(const std::string &str, const std::string &delimiter)
{
    std::string str_copy = str;
    std::vector<std::string> result;
    size_t start = 0;
    size_t pos = 0;
    while ((pos = str_copy.find(delimiter, start)) != std::string::npos)
    {
        result.emplace_back(str_copy.substr(start, start - pos));
        start = start + delimiter.length();
    }

    return result;
}

void print_json(nlohmann::json j)
{
    std::cout << j.dump(4) << std::endl;
}

size_t get_file_size(const std::string &path)
{
    struct stat st;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
    {
        perror("open failed");
        return 0;
    }
    if (fstat(fd, &st) != 0)
    {
        perror("fstat failed");
        close(fd);
        return 0;
    }
    close(fd);
    return st.st_size;
}

void print_ptr_info(const char *name, const void *ptr, size_t want_bytes)
{
    hipPointerAttribute_t a{};
    auto err = hipPointerGetAttributes(&a, ptr);
    if (err == hipSuccess)
    {
        std::cout << "[PTR] " << name
                  << " ptr=" << ptr
                  << " want=" << want_bytes
                  << " (type=" << a.memoryType
                  << ", device=" << a.device << ")\n";
    }
    else
    {
        std::cout << "[PTR] " << name << " ptr=" << ptr
                  << " (attr fail: " << hipGetErrorString(err) << ")\n";
    }
}
void dev_to_host_bf16(const bf16 *dev_ptr, int elems, int device, std::vector<float> &out)
{
    out.clear();
    out.resize(elems);
    std::vector<bf16> tmp(elems);
    HIP_CALL(hipSetDevice(device));
    HIP_CALL(hipMemcpy(tmp.data(), dev_ptr, sizeof(bf16) * (size_t)elems, hipMemcpyDeviceToHost));
    for (int i = 0; i < elems; ++i)
        out[i] = __bfloat162float(tmp[i]);
}

void dev_to_host_bf16_raw(const bf16 *dev_ptr, int elems, int device, std::vector<bf16> &out)
{
    out.clear();
    out.resize(elems);
    HIP_CALL(hipSetDevice(device));
    HIP_CALL(hipMemcpy(out.data(), dev_ptr, sizeof(bf16) * (size_t)elems, hipMemcpyDeviceToHost));
}

bool file_exists(const std::string &path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

void ensure_dir(const std::string &dir)
{
    if (dir.empty())
        return;
    size_t p = 0;
    std::string cur;
    if (dir[0] == '/')
        p = 1, cur = "/";
    while (p <= dir.size())
    {
        size_t nx = dir.find_first_of('/', p);
        if (nx == std::string::npos)
            nx = dir.size();
        std::string sub = dir.substr(0, nx);
        if (!sub.empty() && !file_exists(sub))
        {
            if (mkdir(sub.c_str(), 0755) != 0 && errno != EEXIST)
            {
                std::cerr << "[ERR] mkdir " << sub << " failed: " << strerror(errno) << std::endl;
                std::exit(EXIT_FAILURE);
            }
        }
        p = nx + 1;
    }
}

void load_ref_bin(const std::string &path, std::vector<float> &out)
{
    out.clear();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs)
        return;
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz <= 0)
        return;
    ifs.seekg(0, std::ios::beg);
    size_t n = (size_t)sz / sizeof(float);
    out.resize(n);
    ifs.read(reinterpret_cast<char *>(out.data()), n * sizeof(float));
    if (!ifs)
    {
        std::cerr << "[ERR] read short from " << path << std::endl;
    }
}

void append_row_from_device_bf16(const bf16 *dev_ptr, int elems, int device, const std::string &path)
{
    std::vector<bf16> tmp(elems);
    HIP_CALL(hipSetDevice(device));
    HIP_CALL(hipMemcpy(tmp.data(), dev_ptr, sizeof(bf16) * (size_t)elems, hipMemcpyDeviceToHost));
    std::ofstream ofs(path, std::ios::binary | std::ios::app);
    if (!ofs)
    {
        std::cerr << "[ERR] open " << path << " for append failed\n";
        return;
    }
    for (int i = 0; i < elems; ++i)
    {
        float v = __bfloat162float(tmp[i]);
        ofs.write(reinterpret_cast<const char *>(&v), sizeof(float));
    }
    ofs.close();
}

void d2d_copy_bf16(bf16 *dst, int dst_dev, const bf16 *src, int src_dev, int elems)
{
    HIP_CALL(hipSetDevice(dst_dev));
    HIP_CALL(hipMemcpyPeer(dst, dst_dev, (void *)src, src_dev, sizeof(bf16) * (size_t)elems));
}

void softmax_host(const std::vector<float> &z, std::vector<float> &p)
{
    p.resize(z.size());
    float m = *std::max_element(z.begin(), z.end());
    long double s = 0;
    for (size_t i = 0; i < z.size(); ++i)
    {
        long double e = std::exp((long double)z[i] - m);
        p[i] = (float)e;
        s += e;
    }
    float inv = (float)(1.0L / (s + 1e-12L));
    for (size_t i = 0; i < z.size(); ++i)
        p[i] *= inv;
}

static float g_rel_floor = []()
{
    const char *v = std::getenv("PIPERLM_REL_FLOOR");
    // 建议把默认值调到 1e-3，更贴近 bf16 的量化级别；仍可用环境变量覆盖
    float x = v ? static_cast<float>(std::atof(v)) : 1e-3f;
    return std::fmaxf(1e-9f, x); // 最低限做大一点，避免 1e-12 太敏感
}();

void print_vec_diff(const char *tag, int layer,
                    const std::vector<float> &got,
                    const std::vector<float> &ref)
{
    const size_t n = std::min(got.size(), ref.size());
    if (n == 0)
    {
        std::fprintf(stderr, "[REF-MISS] %s L%d empty or no ref\n", tag, layer);
        return;
    }

    double mean_abs = 0.0, mean_rel = 0.0;
    float max_abs = 0.0f, max_rel = 0.0f;
    int idx_max_abs = -1, idx_max_rel = -1;

    // 统计：参考值“很小”的点（仅用于报告，不影响计算）
    size_t small_ref_cnt = 0;

    for (size_t i = 0; i < n; ++i)
    {
        const float a = got[i];
        const float b = ref[i];
        const float ae = std::fabs(a - b);

        // 对称相对误差分母：max(|a|, |b|, floor)
        const float denom = std::max(std::max(std::fabs(a), std::fabs(b)), g_rel_floor);
        const float re = ae / denom;

        mean_abs += ae;
        mean_rel += re;

        if (ae > max_abs)
        {
            max_abs = ae;
            idx_max_abs = (int)i;
        }
        if (re > max_rel)
        {
            max_rel = re;
            idx_max_rel = (int)i;
        }

        if (std::fabs(b) < g_rel_floor)
            small_ref_cnt++;
    }
    mean_abs /= (double)n;
    mean_rel /= (double)n;

    std::fprintf(stderr, "[REF] %s L%d first10\n", tag, layer);
    static int tmp_count = 0;
    if (std::string(tag) == "ffn_delta" && tmp_count == 0)
    {
        tmp_count = 1;
        for (int i = 0; i < (int)n; ++i)
        {
            const float a = got[i], b = ref[i];
            const float ae = std::fabs(a - b);
            const float denom = std::max(std::max(std::fabs(a), std::fabs(b)), g_rel_floor);
            const float re = ae / denom;
            std::fprintf(stderr,
                         "  idx=%d got=% .9e ref=% .9e abs=% .3e rel=% .3e\n",
                         i, a, b, ae, re);
        }
    }
    if (std::string(tag) == "ffn_residual")
    {
        for (int i = 0; i < (int)n; ++i)
        {
            const float a = got[i], b = ref[i];
            const float ae = std::fabs(a - b);
            const float denom = std::max(std::max(std::fabs(a), std::fabs(b)), g_rel_floor);
            const float re = ae / denom;
            std::fprintf(stderr,
                         "  idx=%d got=% .9e ref=% .9e abs=% .3e rel=% .3e\n",
                         i, a, b, ae, re);
        }
    }
    for (int i = 0; i < 10 && i < (int)n; ++i)
    {
        const float a = got[i], b = ref[i];
        const float ae = std::fabs(a - b);
        const float denom = std::max(std::max(std::fabs(a), std::fabs(b)), g_rel_floor);
        const float re = ae / denom;
        std::fprintf(stderr,
                     "  idx=%d got=% .9e ref=% .9e abs=% .3e rel=% .3e\n",
                     i, a, b, ae, re);
    }

    std::fprintf(stderr,
                 "[REF] %s L%d max_abs idx=%d abs=% .3e | max_rel idx=%d rel=% .3e\n",
                 tag, layer, idx_max_abs, max_abs, idx_max_rel, max_rel);
    std::fprintf(stderr,
                 "[REF] %s L%d mean_abs_diff=% .9e mean_rel_diff=% .9e (|ref|<floor: %zu/%zu)\n",
                 tag, layer, (float)mean_abs, (float)mean_rel,
                 small_ref_cnt, n);
}