#include "ggml.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using i64 = int64_t;
struct Mapping {
    const uint8_t *ptr{};
    size_t length{};
    explicit Mapping(const char *path) {
        int fd = open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st))
            throw std::runtime_error(path);
        length = st.st_size;
        ptr = static_cast<const uint8_t *>(mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0));
        close(fd);
        if (ptr == MAP_FAILED)
            throw std::runtime_error("mmap");
    }
    const uint8_t *span(i64 off, i64 bytes) const {
        if (off < 0 || bytes < 0 || (uint64_t)off + bytes > length)
            throw std::runtime_error("input bounds");
        return ptr + off;
    }
    ~Mapping() { munmap((void *)ptr, length); }
};
static void write_all(int fd, const void *data, i64 bytes, i64 off) {
    auto p = static_cast<const uint8_t *>(data);
    while (bytes > 0) {
        ssize_t n = pwrite(fd, p, std::min<i64>(bytes, 16 * 1024 * 1024), off);
        if (n <= 0)
            throw std::runtime_error("pwrite");
        p += n;
        off += n;
        bytes -= n;
    }
}
static float get(const void *p, i64 i, bool bf) {
    if (!bf)
        return static_cast<const float *>(p)[i];
    uint32_t v = uint32_t(static_cast<const uint16_t *>(p)[i]) << 16;
    float out;
    std::memcpy(&out, &v, 4);
    return out;
}
static void decode(const void *input, bool bf, bool transpose, float *out, i64 row, i64 rows,
                   i64 nc, i64 nr) {
    if (!transpose) {
        if (!bf) {
            std::memcpy(out, static_cast<const float *>(input) + row * nc, rows * nc * 4);
            return;
        }
        for (i64 i = 0; i < rows * nc; i++)
            out[i] = get(input, row * nc + i, true);
        return;
    }
    for (i64 col0 = 0; col0 < nc; col0 += 32)
        for (i64 row0 = 0; row0 < rows; row0 += 32) {
            for (i64 c = col0; c < std::min(nc, col0 + 32); c++)
                for (i64 r = row0; r < std::min(rows, row0 + 32); r++)
                    out[r * nc + c] = get(input, c * nr + row + r, bf);
        }
}
int main(int argc, char **argv) try {
    if (argc != 15)
        throw std::runtime_error("src src_offset src_dtype transpose cols rows experts dst "
                                 "dst_offset ggtype imatrix sums counts threads");
    Mapping src(argv[1]), imat(argv[11]);
    const i64 soff = std::stoll(argv[2]), nc = std::stoll(argv[5]), nr = std::stoll(argv[6]),
              ne = std::stoll(argv[7]);
    std::string dtype = argv[3];
    bool bf = dtype == "BF16", trans = std::stoi(argv[4]) == 1;
    const i64 doff = std::stoll(argv[9]), sumoff = std::stoll(argv[12]),
              countoff = std::stoll(argv[13]);
    const auto type = ggml_type(std::stoi(argv[10]));
    const int threads = std::stoi(argv[14]);
    if ((!bf && dtype != "F32") || nc <= 0 || nr <= 0 || ne <= 0 || threads < 1 || threads > 32 ||
        (type != GGML_TYPE_F32 && type != GGML_TYPE_IQ1_S && type != GGML_TYPE_Q5_K &&
         type != GGML_TYPE_Q4_K) ||
        (type == GGML_TYPE_IQ1_S && (sumoff < 0 || countoff < 0)))
        throw std::runtime_error("invalid arguments");
    int fd = open(argv[8], O_RDWR);
    i64 rowbytes = ggml_row_size(type, nc);
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) || doff < 0 || doff + rowbytes * nr * ne > st.st_size)
        throw std::runtime_error("output bounds");
    ggml_quantize_init(type);
    i64 maxrows = std::min<i64>(nr, std::max<i64>(1, (4LL << 20) / nc));
    std::vector<float> slab(maxrows * nc), weights(nc);
    std::vector<uint8_t> encoded(type == GGML_TYPE_F32 ? 0 : maxrows * rowbytes);
    unsigned missing = 0;
    for (i64 e = 0; e < ne; e++) {
        const auto raw = src.span(soff + e * nc * nr * (bf ? 2 : 4), nc * nr * (bf ? 2 : 4));
        float *iw = nullptr;
        if (sumoff >= 0) {
            if (countoff < 0)
                throw std::runtime_error("missing counts");
            auto vals = reinterpret_cast<const float *>(imat.span(sumoff + e * nc * 4, nc * 4));
            const float count = *reinterpret_cast<const float *>(imat.span(countoff + 4 * e, 4));
            if (!std::isfinite(count) || count < 0)
                throw std::runtime_error("invalid calibration count");
            if (count == 0)
                missing++;
            for (i64 j = 0; j < nc; j++) {
                weights[j] = count > 0 ? vals[j] / count : 1.0f;
                if (!std::isfinite(weights[j]) || weights[j] < 0)
                    throw std::runtime_error("invalid calibration weight");
            }
            iw = weights.data();
        }
        for (i64 r = 0; r < nr; r += maxrows) {
            i64 rows = std::min(maxrows, nr - r);
            decode(raw, bf, trans, slab.data(), r, rows, nc, nr);
            const i64 outputat = doff + (e * nr + r) * rowbytes;
            if (type == GGML_TYPE_F32) {
                if (!ggml_validate_row_data(type, slab.data(), rows * nc * 4))
                    throw std::runtime_error("invalid F32");
                write_all(fd, slab.data(), rows * nc * 4, outputat);
                continue;
            }
            const i64 grain = std::max<i64>(1, 16384 / nc);
            std::atomic<i64> next{0};
            std::atomic<bool> ok{true};
            std::vector<std::thread> pool;
            for (int t = 0; t < std::min<i64>(threads, (rows + grain - 1) / grain); t++)
                pool.emplace_back([&] {
                    for (i64 j = next.fetch_add(grain); j < rows; j = next.fetch_add(grain)) {
                        const i64 batch = std::min(grain, rows - j);
                        size_t bytes =
                            ggml_quantize_chunk(type, slab.data() + j * nc,
                                                encoded.data() + j * rowbytes, 0, batch, nc, iw);
                        if (bytes != size_t(batch * rowbytes))
                            ok.store(false);
                    }
                });
            for (auto &thread : pool)
                thread.join();
            if (!ok || !ggml_validate_row_data(type, encoded.data(), rows * rowbytes))
                throw std::runtime_error("invalid quant");
            write_all(fd, encoded.data(), rows * rowbytes, outputat);
        }
    }
    close(fd);
    if (missing)
        std::fprintf(stderr, "zero-count calibration columns in %u experts (stock fallback)\n",
                     missing);
    return 0;
} catch (const std::exception &exc) {
    std::fprintf(stderr, "native: %s\n", exc.what());
    return 1;
}
