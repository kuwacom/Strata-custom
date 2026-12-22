// Research-only readout intervention. The KV cache and the trunk's final-hidden buffer stay untouched.
constexpr int ENGRAM_STEPS = 256;
constexpr int ENGRAM_TOKENS = ENGRAM_STEPS + 1;
constexpr int ENGRAM_REDUCE = 256;

static int engram_error(const std::string& message) {
    std::fprintf(stderr, "[engram] %s\n", message.c_str());
    return 1;
}

// Read the two-dimensional, little-endian, C-order arrays written by numpy.save.
static bool engram_open_npy(std::ifstream& in, const std::string& path, const char* dtype,
                            size_t item_bytes, size_t cols, size_t& rows) {
    in.open(path, std::ios::binary);
    unsigned char prefix[8];
    if (!in.read(reinterpret_cast<char*>(prefix), sizeof prefix) ||
        std::memcmp(prefix, "\x93NUMPY", 6) != 0 || prefix[6] < 1 || prefix[6] > 3 || prefix[7] != 0) return false;
    unsigned char length[4] = {};
    if (!in.read(reinterpret_cast<char*>(length), prefix[6] == 1 ? 2 : 4)) return false;
    const size_t header_size = size_t(length[0]) | (size_t(length[1]) << 8) |
                               (size_t(length[2]) << 16) | (size_t(length[3]) << 24);
    if (header_size == 0 || header_size > 4096) return false;
    std::string header(header_size, '\0');
    if (!in.read(header.data(), header.size())) return false;
    const std::string expected = std::string("{'descr': '") + dtype + "', 'fortran_order': False, 'shape': (";
    if (header.compare(0, expected.size(), expected) != 0 ||
        header[expected.size()] < '0' || header[expected.size()] > '9') return false;
    size_t found_cols = 0;
    int consumed = 0;
    if (std::sscanf(header.c_str() + expected.size(), "%zu, %zu), }%n", &rows, &found_cols, &consumed) != 2 ||
        consumed == 0 || found_cols != cols || header.back() != '\n' ||
        header.find_first_not_of(' ', expected.size() + consumed) != header.size() - 1) return false;
    const auto start = in.tellg();
    in.seekg(0, std::ios::end);
    const auto bytes = in.tellg() - start;
    const size_t row_bytes = cols * item_bytes;
    if (bytes < 0 || size_t(bytes) % row_bytes != 0 || rows != size_t(bytes) / row_bytes) return false;
    return bool(in.seekg(start));
}

static bool engram_write_npy(std::ofstream& out, const std::string& path, const char* dtype, size_t rows, size_t cols) {
    out.open(path, std::ios::binary);
    std::string header = std::string("{'descr': '") + dtype + "', 'fortran_order': False, 'shape': (" +
                         std::to_string(rows) + "," + (cols ? " " + std::to_string(cols) : "") + "), }";
    header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
    header += '\n';
    const unsigned char prefix[] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                                    static_cast<unsigned char>(header.size() & 255),
                                    static_cast<unsigned char>(header.size() >> 8)};
    out.write(reinterpret_cast<const char*>(prefix), sizeof prefix);
    return bool(out.write(header.data(), header.size()));
}

template<class T> struct EngramDevice {
    T* ptr = nullptr;
    explicit EngramDevice(size_t count) { if (count) CK(cudaMalloc(&ptr, count * sizeof(T))); }
    ~EngramDevice() { if (ptr) CK(cudaFree(ptr)); }
    EngramDevice(const EngramDevice&) = delete;
    EngramDevice& operator=(const EngramDevice&) = delete;
};

static bool engram_read_article(std::ifstream& tokens, int32_t (&ids)[ENGRAM_TOKENS]) {
    return bool(tokens.read(reinterpret_cast<char*>(ids), sizeof ids)) &&
           std::all_of(ids, ids + ENGRAM_TOKENS, [](int32_t id) { return id >= 0 && id < VOCAB; });
}

static int engram_dump(Engine& e, const std::string& tokens_path, const std::string& output_path) {
    size_t articles = 0;
    std::ifstream tokens;
    if (!engram_open_npy(tokens, tokens_path, "<i4", sizeof(int32_t), ENGRAM_TOKENS, articles) || !articles)
        return engram_error("expected int32 tokens [articles,257]: " + tokens_path);
    if (e.max_ctx < ENGRAM_STEPS) return engram_error("--ctx must be at least 256");
    const auto parent = std::filesystem::path(output_path).parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
        if (ec) return engram_error("cannot create " + parent.string() + ": " + ec.message());
    }
    std::ofstream out;
    if (!engram_write_npy(out, output_path, "<u2", articles * ENGRAM_STEPS, H))
        return engram_error("cannot write " + output_path);
    std::vector<uint16_t> hidden(size_t(ENGRAM_STEPS) * H);
    for (size_t a = 0; a < articles; ++a) {
        int32_t ids[ENGRAM_TOKENS];
        if (!engram_read_article(tokens, ids)) return engram_error("invalid token row " + std::to_string(a));
        e.reset();
        const int chunk = e.pp_begin(ENGRAM_STEPS, e.Tmax);
        for (int t = 0; t < ENGRAM_STEPS; t += chunk) {
            const int n = std::min(chunk, ENGRAM_STEPS - t);
            e.forward(ids + t, n);
            CK(cudaMemcpyAsync(hidden.data() + size_t(t) * H, e.d_final_h,
                               size_t(n) * H * sizeof(bf16), cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
        }
        if (!out.write(reinterpret_cast<const char*>(hidden.data()), hidden.size() * sizeof(uint16_t)))
            return engram_error("cannot write " + output_path);
    }
    e.pp_end();
    out.close();
    return out ? 0 : engram_error("cannot finish " + output_path);
}

static int engram_export(Engine& e, const std::string& output_path) {
    const QLin& w = e.lm_head;
    constexpr int tile = 2048;
    EngramDevice<bf16> scratch(w.bf ? 0 : size_t(tile) * w.K);
    std::vector<uint16_t> host(size_t(tile) * w.K);
    std::ofstream out;
    if (!engram_write_npy(out, output_path, "<u2", w.N, w.K)) return engram_error("cannot write " + output_path);
    for (int n0 = 0; n0 < w.N; n0 += tile) {
        const int n = std::min(tile, w.N - n0);
        const size_t offset = size_t(n0) * w.K;
        const bf16* rows = scratch.ptr;
        if (w.bf) {
            rows = w.bf + offset;
        } else if (w.is_qsub()) {
            const uint8_t* q = w.raw + offset / (w.code == ncx::C_S3_K ? 4 : 2);
            const uint8_t* hi = w.hi ? w.hi + offset / (w.code == ncx::C_S3_K ? 8 : 32) : nullptr;
            ncx::launch_dequant_qsub(w.code, q, hi, w.sd ? w.sd + offset / 256 : nullptr,
                                    w.su ? w.su + offset / 256 : nullptr, n, w.K, w.fwht, scratch.ptr, e.st);
        } else {
            ncx::launch_dequant_q8(w.q + offset, w.sc + offset / 64, n, w.K, w.fwht, scratch.ptr, e.st);
        }
        const size_t bytes = size_t(n) * w.K * sizeof(uint16_t);
        CK(cudaMemcpyAsync(host.data(), rows, bytes, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        if (!out.write(reinterpret_cast<const char*>(host.data()), bytes)) return engram_error("cannot write " + output_path);
    }
    out.close();
    return out ? 0 : engram_error("cannot finish " + output_path);
}

static bool engram_read_delta(std::ifstream& in, float* dst, size_t count) {
    return bool(in.read(reinterpret_cast<char*>(dst), count * sizeof(float))) &&
           std::all_of(dst, dst + count, [](float x) { return std::isfinite(x); });
}

static __global__ void engram_add(const bf16* h, const float* delta, bf16* adjusted, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) adjusted[i] = delta[i] == 0.0f ? h[i] : __float2bfloat16_rn(__bfloat162float(h[i]) + delta[i]);
}

static __global__ void engram_nll(const float* logits, const int32_t* targets, float* scores) {
    const int tid = threadIdx.x;
    const float* row = logits + size_t(blockIdx.x) * VOCAB;
    __shared__ float values[ENGRAM_REDUCE];
    float peak = -INFINITY;
    for (int i = tid; i < VOCAB; i += blockDim.x) peak = fmaxf(peak, row[i]);
    values[tid] = peak;
    for (int s = ENGRAM_REDUCE / 2; s; s /= 2) {
        __syncthreads();
        if (tid < s) values[tid] = fmaxf(values[tid], values[tid + s]);
    }
    __syncthreads();
    peak = values[0];
    float sum = 0.0f;
    for (int i = tid; i < VOCAB; i += blockDim.x) sum += expf(row[i] - peak);
    __syncthreads();
    values[tid] = sum;
    for (int s = ENGRAM_REDUCE / 2; s; s /= 2) {
        __syncthreads();
        if (tid < s) values[tid] += values[tid + s];
    }
    if (tid == 0) scores[blockIdx.x] = logf(values[0]) + (peak - row[targets[blockIdx.x]]);
}

static int engram_score(Engine& e, const std::string& tokens_path, const std::string& h_path,
                        const std::string& delta_path, const std::string& output_path, bool compare) {
    size_t articles = 0, rows = 0;
    std::ifstream tokens, hidden, delta;
    if (!engram_open_npy(tokens, tokens_path, "<i4", sizeof(int32_t), ENGRAM_TOKENS, articles) || !articles)
        return engram_error("expected int32 tokens [articles,257]: " + tokens_path);
    const size_t steps = articles * ENGRAM_STEPS;
    if (!engram_open_npy(hidden, h_path, "<u2", sizeof(uint16_t), H, rows) || rows != steps)
        return engram_error("expected uint16 hidden [articles*256,3072]: " + h_path);
    if (!delta_path.empty() && (!engram_open_npy(delta, delta_path, "<f4", sizeof(float), H, rows) || rows != steps))
        return engram_error("expected float32 delta [articles*256,3072]: " + delta_path);
    std::ofstream out;
    if (!engram_write_npy(out, output_path, "<f4", steps, 0)) return engram_error("cannot write " + output_path);

    const int batch = e.logit_rows;
    const size_t elems = size_t(batch) * H;
    std::vector<uint16_t> h(elems);
    std::vector<float> change(delta.is_open() ? elems : 0);
    std::vector<float> scores(batch);
    // Keep comparison buffers on the host so the diagnostic cannot change qlin_f32's VRAM-based dispatch.
    std::vector<uint32_t> base(compare ? size_t(batch) * VOCAB : 0), adjusted(base.size());
    EngramDevice<bf16> d_h(elems), d_adjusted(change.size());
    EngramDevice<float> d_change(change.size()), d_scores(batch);
    EngramDevice<int32_t> d_targets(batch);
    double total = 0.0;
    uint64_t changed = 0;
    for (size_t a = 0; a < articles; ++a) {
        int32_t ids[ENGRAM_TOKENS];
        if (!engram_read_article(tokens, ids)) return engram_error("invalid token row " + std::to_string(a));
        for (int t = 0; t < ENGRAM_STEPS; t += batch) {
            const int n = std::min(batch, ENGRAM_STEPS - t);
            const int count = n * H;
            if (!hidden.read(reinterpret_cast<char*>(h.data()), size_t(count) * sizeof(uint16_t)))
                return engram_error("cannot read " + h_path);
            CK(cudaMemcpyAsync(d_h.ptr, h.data(), size_t(count) * sizeof(bf16), cudaMemcpyHostToDevice, e.st));
            const bf16* input = d_h.ptr;
            if (delta.is_open()) {
                if (!engram_read_delta(delta, change.data(), count)) return engram_error("invalid delta: " + delta_path);
                CK(cudaMemcpyAsync(d_change.ptr, change.data(), size_t(count) * sizeof(float), cudaMemcpyHostToDevice, e.st));
                engram_add<<<(count + 255) / 256, 256, 0, e.st>>>(d_h.ptr, d_change.ptr, d_adjusted.ptr, count);
                input = d_adjusted.ptr;
            }
            const size_t logits = size_t(n) * VOCAB;
            if (compare) {
                e.logits(0, n, d_h.ptr);
                CK(cudaMemcpyAsync(base.data(), e.d_logits, logits * sizeof(float), cudaMemcpyDeviceToHost, e.st));
            }
            e.logits(0, n, input);
            if (compare) CK(cudaMemcpyAsync(adjusted.data(), e.d_logits, logits * sizeof(float), cudaMemcpyDeviceToHost, e.st));
            CK(cudaMemcpyAsync(d_targets.ptr, ids + t + 1, size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice, e.st));
            engram_nll<<<n, ENGRAM_REDUCE, 0, e.st>>>(e.d_logits, d_targets.ptr, d_scores.ptr);
            CK(cudaMemcpyAsync(scores.data(), d_scores.ptr, size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            if (compare) {
                for (size_t i = 0; i < logits; ++i) changed += base[i] != adjusted[i];
            }
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(scores[i])) return engram_error("non-finite NLL at row " + std::to_string(a * ENGRAM_STEPS + t + i));
                total += scores[i];
            }
            if (!out.write(reinterpret_cast<const char*>(scores.data()), size_t(n) * sizeof(float)))
                return engram_error("cannot write " + output_path);
        }
    }
    out.close();
    if (!out) return engram_error("cannot finish " + output_path);
    std::fprintf(stderr, "[engram] %zu rows: mean NLL %.9f nat/token\n", steps, total / steps);
    if (compare) std::fprintf(stderr, "[engram] changed logits: %llu/%llu\n", (unsigned long long)changed,
                              (unsigned long long)steps * VOCAB);
    return 0;
}

static int engram_generate(Engine& e) {
    std::vector<float> change(H);
    EngramDevice<float> d_change(H);
    EngramDevice<bf16> d_adjusted(H);
    int row = 0, pending = -1;
    std::string line;
    std::cout << "READY" << std::endl;
    while (std::getline(std::cin, line)) {
        if (line == "quit") return 0;
        const bool forced = line.compare(0, 5, "step ") == 0;
        if (line.compare(0, 8, "prefill ") == 0) {
            std::istringstream in(line.substr(8));
            std::vector<int> ids;
            while (in >> std::ws && !in.eof()) {
                int id;
                if (!(in >> id) || id < 0 || id >= VOCAB || ids.size() >= size_t(e.max_ctx))
                    return engram_error("invalid prefill token IDs or context limit exceeded");
                ids.push_back(id);
            }
            if (ids.empty()) return engram_error("prefill requires token IDs");
            e.reset();
            pending = -1;
            const int n = int(ids.size()), chunk = e.pp_begin(n, e.Tmax);
            for (int t = 0; t < n; t += chunk) {
                const int m = std::min(chunk, n - t);
                e.forward(ids.data() + t, m);
                row = m - 1;
            }
            CK(cudaStreamSynchronize(e.st));
            std::cout << "OK" << std::endl;
        } else if (forced || line == "next" || line.compare(0, 5, "next ") == 0) {
            int advance = pending;
            std::string path;
            if (forced) {
                std::istringstream in(line.substr(5));
                if (!(in >> advance) || advance < 0 || advance >= VOCAB)
                    return engram_error("step requires a valid token ID");
                std::getline(in, path);
                if (!path.empty() && path[0] != ' ') return engram_error("expected step ID [delta path]");
                if (!path.empty()) path.erase(0, 1);
            } else if (line != "next") {
                path = line.substr(5);
                if (path.empty()) return engram_error("next requires a nonempty delta path after the space");
            }
            if (e.pos == 0 || (!forced && pending == 2) || (advance >= 0 && e.pos >= e.max_ctx))
                return engram_error("next and step require a live prefix with context remaining");
            if (advance >= 0) {
                e.pp_end();
                e.forward(&advance, 1);
                row = 0;
            }
            const bf16* adjusted = nullptr;
            if (!path.empty()) {
                std::ifstream delta;
                size_t rows = 0;
                if (!engram_open_npy(delta, path, "<f4", sizeof(float), H, rows) || rows != 1 ||
                    !engram_read_delta(delta, change.data(), H)) return engram_error("expected finite float32 delta [1,3072]: " + path);
                CK(cudaMemcpyAsync(d_change.ptr, change.data(), H * sizeof(float), cudaMemcpyHostToDevice, e.st));
                engram_add<<<(H + 255) / 256, 256, 0, e.st>>>(e.d_final_h + size_t(row) * H, d_change.ptr, d_adjusted.ptr, H);
                adjusted = d_adjusted.ptr;
            }
            e.logits(row, 1, adjusted);
            pending = e.argmax_row0();
            e.pp_end();
            std::cout << "TOKEN " << pending << std::endl;
        } else {
            return engram_error("expected prefill, next, step or quit");
        }
    }
    return 0;
}
