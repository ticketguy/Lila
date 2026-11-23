#include "native_bench.h"
// The existing C ABI header uses C11 assertions. Keep this compatibility
// translation local to the bridge instead of changing the working ASI build.
#define _Static_assert static_assert
#include "lila_asi.h"
#undef _Static_assert
#include "llama.h"
#include "speculative.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sstream>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <utility>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void upstream_log(enum ggml_log_level level, const char *text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
    }
}

void init_upstream() {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_log_set(upstream_log, nullptr);
        llama_backend_init();
    });
}

std::string required_string(const json &value, const char *key) {
    if (!value.contains(key) || !value.at(key).is_string()) {
        throw std::invalid_argument(std::string("Expected string field: ") + key);
    }
    auto result = value.at(key).get<std::string>();
    if (result.empty() || result.find('\0') != std::string::npos) {
        throw std::invalid_argument(std::string("Invalid empty/NUL-containing field: ") + key);
    }
    return result;
}

int positive_int(const json &value, const char *key, int maximum) {
    if (!value.contains(key) || !value.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string("Expected integer field: ") + key);
    }
    auto result = value.at(key).get<int64_t>();
    if (result < 1 || result > maximum) {
        throw std::invalid_argument(std::string("Out-of-range field: ") + key);
    }
    return static_cast<int>(result);
}

std::vector<int32_t> token_ids(const json &tokens, const char *key) {
    if (!tokens.contains(key) || !tokens.at(key).is_array() || tokens.at(key).empty()) {
        throw std::invalid_argument(std::string("Expected nonempty token array: ") + key);
    }
    std::vector<int32_t> result;
    result.reserve(tokens.at(key).size());
    for (const auto &value : tokens.at(key)) {
        if (!value.is_number_integer()) {
            throw std::invalid_argument(std::string("Noninteger token in ") + key);
        }
        int64_t id = value.get<int64_t>();
        if (id < 0 || id > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument(std::string("Out-of-range token in ") + key);
        }
        result.push_back(static_cast<int32_t>(id));
    }
    return result;
}

double populate_file(const std::string &path) {
    auto start = Clock::now();
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Unable to open model for page population: " + path);
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        throw std::runtime_error("Unable to stat nonempty model: " + path);
    }
    const auto size = static_cast<size_t>(st.st_size);
    void *mapping = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED) throw std::runtime_error("Unable to mmap model for page population");
    (void)madvise(mapping, size, MADV_WILLNEED);
    const volatile unsigned char *bytes = static_cast<const volatile unsigned char *>(mapping);
    unsigned char checksum = 0;
    for (size_t offset = 0; offset < size; offset += 4096) checksum ^= bytes[offset];
    (void)checksum;
    if (munmap(mapping, size) != 0) throw std::runtime_error("Unable to unmap population view");
    return elapsed(start);
}

json memory_and_usage() {
    double rss = 0.0, hwm = 0.0;
    std::ifstream status("/proc/self/status");
    if (!status) throw std::runtime_error("This benchmark requires Linux /proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.compare(0, 6, "VmRSS:") == 0) rss = std::stod(line.substr(6)) / 1024.0;
        if (line.compare(0, 6, "VmHWM:") == 0) hwm = std::stod(line.substr(6)) / 1024.0;
    }
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
    return {{"rss_mb", rss}, {"vm_hwm_mb", hwm},
            {"ru_minflt", usage.ru_minflt}, {"ru_majflt", usage.ru_majflt},
            {"ru_nvcsw", usage.ru_nvcsw}, {"ru_nivcsw", usage.ru_nivcsw}};
}

struct LookupSettings {
    std::string type = "none";
    std::string rollback = "snapshots";
    int n_max = 3;
    int ngram_n = 4;
    int min_hits = 1;
    int n_min = 1;
    int ngram_mod_n = 4;
    bool enabled() const { return type != "none"; }
};

std::vector<std::string> lookup_types(const std::string &type) {
    const std::vector<std::string> permitted = {"none", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache"};
    std::vector<std::string> result;
    std::stringstream stream(type);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (std::find(permitted.begin(), permitted.end(), item) == permitted.end() ||
            std::find(result.begin(), result.end(), item) != result.end())
            throw std::invalid_argument("Unsupported training-free llama_lookup type");
        result.push_back(item);
    }
    if (result.empty() || type.back() == ',' ||
        (result.size() > 1 && std::find(result.begin(), result.end(), "none") != result.end()))
        throw std::invalid_argument("Unsupported training-free llama_lookup type combination");
    return result;
}

LookupSettings lookup_settings(const json &request) {
    LookupSettings result;
    if (!request.contains("llama_lookup")) return result;
    const auto &value = request.at("llama_lookup");
    if (!value.is_object()) throw std::invalid_argument("llama_lookup must be an object");
    result.type = value.value("type", std::string("none"));
    lookup_types(result.type);
    result.rollback = value.value("rollback", std::string("snapshots"));
    if (result.rollback != "snapshots" && result.rollback != "checkpoint")
        throw std::invalid_argument("llama_lookup rollback must be snapshots or checkpoint");
    auto checked = [&](const char *name, int default_value, int maximum) {
        if (!value.contains(name)) return default_value;
        return positive_int(value, name, maximum);
    };
    result.n_max = checked("n_max", 3, 64);
    result.ngram_n = checked("ngram_n", 4, 64);
    result.ngram_mod_n = checked("ngram_mod_n", result.ngram_n, 64);
    result.min_hits = checked("min_hits", 1, 65535);
    result.n_min = checked("n_min", 1, 64);
    if (result.n_min > result.n_max) throw std::invalid_argument("llama_lookup n_min exceeds n_max");
    return result;
}

struct Settings {
    int n_ctx;
    int n_threads;
    int n_batch;
    int n_gen;
    bool prepopulate;
    std::string flash_attn;
    int n_threads_batch = 0;
    int n_ubatch = 0;
    bool backend_sampling = false;
    LookupSettings lookup;
    int cpu_poll = -1;
    std::vector<int> cpu_ids;
    std::string trace_file;
    std::vector<int32_t> forced_ids;
    bool cpu_repack = true;
    std::string tensor_file;
    int tensor_position = -1;
};

class Engine {
public:
    double load_open_s = 0.0;
    virtual ~Engine() = default;
    virtual void reset() = 0;
    virtual void eval(const int32_t *ids, size_t count, bool decode = false) = 0;
    virtual int32_t sample() = 0;
    virtual int64_t position() const = 0;
    virtual int vocab_size() const = 0;
    virtual void decode_steps(int32_t &token, int count, std::vector<int32_t> &generated) {
        for (int i = 0; i < count; ++i) {
            eval(&token, 1, true);
            token = sample();
            generated.push_back(token);
        }
    }
    virtual json diagnostics() const { return json::object(); }
};

class LlamaEngine final : public Engine {
    llama_model *model_ = nullptr;
    llama_context *context_ = nullptr;
    llama_sampler *sampler_ = nullptr;
    llama_batch_ext *batch_ = nullptr;
    int n_batch_;
    int64_t pos_ = 0;
    Settings settings_;
    llama_sampler_seq_config backend_config_ {};
    common_params_speculative spec_params_;
    common_speculative_ptr spec_;
    std::unique_ptr<common_threadpools> threadpools_;
    std::unique_ptr<common_batch> spec_batch_;
    llama_tokens history_;
    std::vector<uint8_t> checkpoint_;
    bool begin_needed_ = true;
    uint64_t draft_calls_ = 0, draft_batches_ = 0, drafted_ = 0, accepted_ = 0;
    uint64_t rollback_calls_ = 0, checkpoint_replays_ = 0, backend_sample_calls_ = 0;
    std::ofstream trace_stream_;
    json trace_rows_ = json::array();
    size_t sample_index_ = 0;
    std::ofstream tensor_stream_;
    json tensor_rows_ = json::array();
    int active_batch_tokens_ = 0;
    bool tensor_write_failed_ = false;

    static bool tensor_callback(ggml_tensor *tensor, bool ask, void *user_data) {
        auto &self = *static_cast<LlamaEngine *>(user_data);
        const std::string name = tensor->name;
        const auto suffix = name.find_last_of('-');
        const std::string layer = suffix == std::string::npos ? "" : name.substr(suffix + 1);
        const bool selected_layer = !layer.empty() && layer.size() <= 2 &&
            std::all_of(layer.begin(), layer.end(), [](char c) { return c >= '0' && c <= '9'; }) &&
            std::stoi(layer) <= 23;
        const bool selected = tensor->type == GGML_TYPE_F32 &&
            (selected_layer || name == "inp_embd") && self.active_batch_tokens_ > 0 &&
            self.pos_ <= self.settings_.tensor_position &&
            self.pos_ + self.active_batch_tokens_ > self.settings_.tensor_position;
        if (ask) return selected;
        if (!selected) return true;
        const size_t bytes = ggml_nbytes(tensor);
        std::vector<uint8_t> data(bytes);
        ggml_backend_tensor_get(tensor, data.data(), 0, bytes);
        const auto offset = self.tensor_stream_.tellp();
        self.tensor_stream_.write(reinterpret_cast<const char *>(data.data()), bytes);
        self.tensor_write_failed_ |= !self.tensor_stream_;
        self.tensor_rows_.push_back({{"name", name}, {"op", ggml_op_desc(tensor)},
            {"shape", {tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]}},
            {"strides", {tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3]}},
            {"input_position", self.pos_}, {"batch_tokens", self.active_batch_tokens_},
            {"offset_bytes", static_cast<int64_t>(offset)}, {"nbytes", bytes}});
        return true;
    }

    int32_t sample_at(int index) {
        if (settings_.backend_sampling && llama_get_sampled_token_ith(context_, index) != LLAMA_TOKEN_NULL)
            ++backend_sample_calls_;
        int32_t token = llama_sampler_sample(sampler_, context_, index);
        if (token < 0 || token >= vocab_size()) throw std::runtime_error("Upstream sampler returned invalid token");
        if (trace_stream_.is_open()) {
            const float *logits = llama_get_logits_ith(context_, index);
            if (!logits) throw std::runtime_error("Validation trace requires host logits; disable backend sampling");
            int first = 0, second = -1;
            for (int i = 1; i < vocab_size(); ++i) {
                if (logits[i] > logits[first]) { second = first; first = i; }
                else if (second < 0 || logits[i] > logits[second]) second = i;
            }
            // Checkpoint replay may resample uncommitted outputs. Overwrite
            // those diagnostic rows rather than reporting them as committed.
            trace_stream_.seekp(static_cast<std::streamoff>(sample_index_) * vocab_size() * sizeof(float));
            trace_stream_.write(reinterpret_cast<const char *>(logits), static_cast<std::streamsize>(vocab_size()) * sizeof(float));
            if (!trace_stream_) throw std::runtime_error("Unable to write full-logit validation trace");
            trace_rows_.push_back({{"sample_index", sample_index_}, {"input_position", index < 0 ? pos_ - 1 : pos_ + index},
                {"sampled_id", token}, {"top1_id", first}, {"top2_id", second}, {"top1_score", logits[first]},
                {"top2_score", logits[second]}, {"margin", logits[first] - logits[second]}});
        }
        if (!settings_.forced_ids.empty()) {
            if (sample_index_ >= settings_.forced_ids.size()) throw std::runtime_error("Validation consumed too many teacher-forced outputs");
            token = settings_.forced_ids[sample_index_];
        }
        ++sample_index_;
        return token;
    }

    void check_position() {
        const auto actual = static_cast<int64_t>(llama_memory_seq_pos_max(llama_get_memory(context_), 0)) + 1;
        if (actual != pos_) throw std::runtime_error("Upstream cache position differs from evaluated-token count");
    }

    void init_lookup() {
        if (!settings_.lookup.enabled()) return;
        const auto &lookup = settings_.lookup;
        spec_params_.types.clear();
        for (const auto &type : lookup_types(lookup.type)) spec_params_.types.push_back(common_speculative_type_from_name(type));
        spec_params_.draft.ctx_tgt = context_;
        spec_params_.draft.n_max = lookup.n_max;
        for (auto *config : {&spec_params_.ngram_simple, &spec_params_.ngram_map_k, &spec_params_.ngram_map_k4v}) {
            config->size_n = static_cast<uint16_t>(lookup.ngram_n);
            config->size_m = static_cast<uint16_t>(lookup.n_max);
            config->min_hits = static_cast<uint16_t>(lookup.min_hits);
        }
        spec_params_.ngram_mod.n_match = lookup.ngram_mod_n;
        spec_params_.ngram_mod.n_min = lookup.n_min;
        spec_params_.ngram_mod.n_max = lookup.n_max;
        spec_.reset(common_speculative_init(spec_params_, 1));
        if (!spec_) throw std::runtime_error("Unable to initialize upstream lookup decoder");
        spec_batch_ = std::make_unique<common_batch>(context_);
        if (lookup.rollback == "snapshots" && common_context_can_seq_rm(context_) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL)
            throw std::runtime_error("Target lacks requested partial rollback; use checkpoint lookup control");
    }

    void cleanup() noexcept {
        spec_batch_.reset();
        spec_.reset();
        if (batch_) { llama_batch_ext_free(batch_); batch_ = nullptr; }
        if (threadpools_) {
            if (context_) llama_detach_threadpool(context_);
            threadpools_.reset();
        }
        if (context_) { llama_free(context_); context_ = nullptr; }
        if (sampler_) { llama_sampler_free(sampler_); sampler_ = nullptr; }
        if (model_) { llama_model_free(model_); model_ = nullptr; }
    }
public:
    LlamaEngine(const std::string &path, const Settings &settings) : n_batch_(settings.n_batch), settings_(settings) {
        init_upstream();
        try {
            auto start = Clock::now();
            auto mp = llama_model_default_params();
            mp.n_gpu_layers = 0;
            mp.load_mode = LLAMA_LOAD_MODE_MMAP;
            mp.use_extra_bufts = settings.cpu_repack;
            model_ = llama_model_load_from_file(path.c_str(), mp);
            if (!model_) throw std::runtime_error("Upstream llama.cpp could not load GGUF (see stderr)");
            for (int32_t id : settings.forced_ids)
                if (id < 0 || id >= vocab_size()) throw std::invalid_argument("Invalid teacher-forced output token");
            if (!settings.trace_file.empty()) {
                trace_stream_.open(settings.trace_file, std::ios::binary | std::ios::trunc);
                if (!trace_stream_) throw std::runtime_error("Unable to open validation trace file");
            }
            if (!settings.tensor_file.empty()) {
                tensor_stream_.open(settings.tensor_file, std::ios::binary | std::ios::trunc);
                if (!tensor_stream_) throw std::runtime_error("Unable to open validation tensor file");
            }
            auto cp = llama_context_default_params();
            cp.n_ctx = static_cast<uint32_t>(settings.n_ctx);
            cp.n_batch = static_cast<uint32_t>(settings.n_batch);
            cp.n_ubatch = static_cast<uint32_t>(settings.n_ubatch);
            cp.n_threads = settings.n_threads;
            cp.n_threads_batch = settings.n_threads_batch;
            cp.n_seq_max = 1;
            cp.n_rs_seq = settings.lookup.enabled() && settings.lookup.rollback == "snapshots" ? settings.lookup.n_max : 0;
            cp.n_outputs_max = settings.lookup.enabled() ? settings.lookup.n_max + 1 : 1;
            cp.n_outputs_max_per_seq = cp.n_outputs_max;
            cp.no_perf = true;
            if (tensor_stream_.is_open()) {
                cp.cb_eval = tensor_callback;
                cp.cb_eval_user_data = this;
            }
            cp.flash_attn_type = settings.flash_attn == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED :
                                 settings.flash_attn == "auto" ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
            auto sp = llama_sampler_chain_default_params();
            sp.no_perf = true;
            sampler_ = llama_sampler_chain_init(sp);
            if (!sampler_) throw std::runtime_error("Unable to create upstream sampler chain");
            auto *greedy = llama_sampler_init_greedy();
            if (!greedy) throw std::runtime_error("Unable to create upstream greedy sampler");
            // Upstream's chain retains the vocabulary candidate buffer across
            // tokens; a standalone sampler would allocate it on every call.
            llama_sampler_chain_add(sampler_, greedy);
            if (settings.backend_sampling) {
                backend_config_ = {0, sampler_};
                cp.samplers = &backend_config_;
                cp.n_samplers = 1;
            }
            context_ = llama_init_from_model(model_, cp);
            if (!context_) throw std::runtime_error("Upstream llama.cpp could not create context (see stderr)");
            if (settings.cpu_poll >= 0 || !settings.cpu_ids.empty()) {
                common_params pool_params;
                pool_params.cpuparams.n_threads = settings.n_threads;
                pool_params.cpuparams_batch.n_threads = settings.n_threads_batch;
                if (settings.cpu_poll >= 0) {
                    pool_params.cpuparams.poll = settings.cpu_poll;
                    pool_params.cpuparams_batch.poll = settings.cpu_poll;
                }
                for (int id : settings.cpu_ids) {
                    pool_params.cpuparams.cpumask[id] = true;
                    pool_params.cpuparams_batch.cpumask[id] = true;
                }
                pool_params.cpuparams.mask_valid = !settings.cpu_ids.empty();
                pool_params.cpuparams_batch.mask_valid = !settings.cpu_ids.empty();
                pool_params.cpuparams.strict_cpu = !settings.cpu_ids.empty();
                pool_params.cpuparams_batch.strict_cpu = !settings.cpu_ids.empty();
                threadpools_ = std::make_unique<common_threadpools>();
                threadpools_->init(context_, pool_params);
            }
            init_lookup();
            load_open_s = elapsed(start);
            batch_ = llama_batch_ext_init(context_);
            if (!batch_) throw std::bad_alloc();
        } catch (...) { cleanup(); throw; }
    }
    ~LlamaEngine() override { cleanup(); }
    void reset() override {
        llama_memory_clear(llama_get_memory(context_), true);
        llama_sampler_reset(sampler_);
        pos_ = 0;
        history_.clear();
        begin_needed_ = true;
    }
    void eval(const int32_t *ids, size_t count, bool /* decode */ = false) override {
        for (size_t offset = 0; offset < count; offset += static_cast<size_t>(n_batch_)) {
            int chunk = static_cast<int>(std::min(count - offset, static_cast<size_t>(n_batch_)));
            llama_batch_ext_clear(batch_);
            for (int i = 0; i < chunk; ++i) {
                int index = llama_batch_ext_add_token(batch_, 0, ids[offset + static_cast<size_t>(i)]);
                const llama_pos positions[] = {static_cast<llama_pos>(pos_ + i), 0, 0, 0};
                if (index < 0 || !llama_batch_ext_set_pos(batch_, index, positions) ||
                    !llama_batch_ext_set_output_logits(batch_, index, i == chunk - 1)) {
                    throw std::runtime_error("Unable to construct upstream token batch");
                }
            }
            active_batch_tokens_ = chunk;
            if (llama_process(context_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
                throw std::runtime_error("Upstream llama_process decode failed");
            }
            if (tensor_stream_.is_open()) llama_synchronize(context_);
            if (tensor_write_failed_) throw std::runtime_error("Validation tensor write failed");
            active_batch_tokens_ = 0;
            pos_ += chunk;
            if (spec_) history_.insert(history_.end(), ids + offset, ids + offset + chunk);
            check_position();
        }
        // Include completed work in every timing window, including long
        // prefill where no sampling call would otherwise force completion.
        llama_synchronize(context_);
        begin_needed_ = true;
    }
    int32_t sample() override {
        return sample_at(-1);
    }
    void decode_steps(int32_t &token, int count, std::vector<int32_t> &generated) override {
        if (!spec_) { Engine::decode_steps(token, count, generated); return; }
        if (begin_needed_) {
            common_speculative_begin(spec_.get(), 0, history_);
            begin_needed_ = false;
        }
        int done = 0;
        llama_tokens replay_draft;
        while (done < count) {
            const bool replaying = !replay_draft.empty();
            llama_tokens draft = std::move(replay_draft);
            const int maximum = std::min({settings_.lookup.n_max, count - done - 1,
                                         n_batch_ - 1, settings_.n_ctx - static_cast<int>(pos_) - 1});
            if (!replaying && maximum > 0) {
                auto &dp = common_speculative_get_draft_params(spec_.get(), 0);
                dp = {};
                dp.drafting = true; dp.n_max = maximum; dp.pos0 = pos_; dp.id_last = token;
                dp.prompt = &history_; dp.result = &draft;
                common_speculative_draft(spec_.get()); ++draft_calls_;
                if (draft.size() > static_cast<size_t>(maximum)) draft.resize(maximum);
            }
            if (!draft.empty()) { ++draft_batches_; drafted_ += draft.size(); }
            const auto before = pos_;
            if (!replaying && !draft.empty() && settings_.lookup.rollback == "checkpoint") {
                const size_t size = llama_state_seq_get_size_ext(context_, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                checkpoint_.resize(size);
                if (llama_state_seq_get_data_ext(context_, checkpoint_.data(), size, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != size)
                    throw std::runtime_error("Upstream partial checkpoint save failed");
            }
            spec_batch_->clear();
            spec_batch_->add(token, before, 0, true);
            for (size_t i = 0; i < draft.size(); ++i) spec_batch_->add(draft[i], before + 1 + i, 0, true);
            active_batch_tokens_ = static_cast<int>(draft.size() + 1);
            if (llama_process(context_, LLAMA_PROCESS_TYPE_DECODE, spec_batch_->get()) != 0 ||
                !common_speculative_process(spec_.get(), *spec_batch_))
                throw std::runtime_error("Upstream lookup verification failed");
            llama_synchronize(context_);
            if (tensor_write_failed_) throw std::runtime_error("Validation tensor write failed");
            active_batch_tokens_ = 0;
            const size_t generated_before = generated.size();
            const size_t sample_before = sample_index_;
            size_t accepted = 0;
            for (size_t i = 0; i <= draft.size(); ++i) {
                const int32_t next = sample_at(static_cast<int>(i));
                generated.push_back(next);
                if (i < draft.size() && next == draft[i]) { ++accepted; continue; }
                break;
            }
            if (accepted < draft.size() && settings_.lookup.rollback == "checkpoint") {
                if (llama_state_seq_set_data_ext(context_, checkpoint_.data(), checkpoint_.size(), 0,
                                                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != checkpoint_.size())
                    throw std::runtime_error("Upstream partial checkpoint restore failed");
                if (!llama_memory_seq_rm(llama_get_memory(context_), 0, before, -1))
                    throw std::runtime_error("Upstream checkpoint tail removal failed");
                // Follow upstream speculative-simple/server semantics: restore
                // the checkpoint, then verify the accepted prefix plus the
                // correction again before committing any sampled output.
                replay_draft.assign(generated.begin() + generated_before, generated.end());
                generated.resize(generated_before);
                sample_index_ = sample_before;
                if (trace_stream_.is_open()) {
                    trace_rows_.erase(trace_rows_.begin() + sample_before, trace_rows_.end());
                }
                ++checkpoint_replays_;
                continue;
            } else if (accepted < draft.size()) {
                if (!llama_memory_seq_rm(llama_get_memory(context_), 0, before + 1 + accepted, -1))
                    throw std::runtime_error("Upstream recurrent snapshot rollback failed");
                ++rollback_calls_;
            }
            llama_synchronize(context_);
            if (tensor_write_failed_) throw std::runtime_error("Validation tensor write failed");
            active_batch_tokens_ = 0;
            common_speculative_accept(spec_.get(), 0, accepted);
            accepted_ += accepted;
            history_.push_back(token);
            history_.insert(history_.end(), draft.begin(), draft.begin() + accepted);
            pos_ += 1 + accepted; done += 1 + accepted;
            token = generated.back();
            check_position();
        }
    }
    json diagnostics() const override {
        return {{"lookup", {{"type", settings_.lookup.type}, {"n_max", settings_.lookup.n_max},
                    {"ngram_n", settings_.lookup.ngram_n}, {"min_hits", settings_.lookup.min_hits},
                    {"ngram_mod_n", settings_.lookup.ngram_mod_n},
                    {"n_min", settings_.lookup.n_min}, {"rollback", settings_.lookup.rollback},
                    {"draft_calls", draft_calls_}, {"draft_batches", draft_batches_},
                    {"drafted_tokens", drafted_}, {"accepted_tokens", accepted_},
                    {"counts_include_checkpoint_replay_batches", true},
                    {"snapshot_rollbacks", rollback_calls_}, {"checkpoint_replays", checkpoint_replays_}}},
                {"backend_sampling_requested", settings_.backend_sampling},
                {"backend_sample_calls", backend_sample_calls_},
                {"cpu_repack_requested", settings_.cpu_repack},
                {"cpu_poll", settings_.cpu_poll}, {"cpu_ids", settings_.cpu_ids},
                {"actual_n_rs_seq", llama_n_rs_seq(context_)}};
    }
    json validation_trace() {
        if (trace_stream_.is_open()) trace_stream_.flush();
        if (tensor_stream_.is_open()) tensor_stream_.flush();
        return {{"file", settings_.trace_file}, {"dtype", "float32-native-endian"}, {"vocab_size", vocab_size()},
                {"teacher_forced", !settings_.forced_ids.empty()}, {"rows", trace_rows_},
                {"tensor_file", settings_.tensor_file}, {"tensor_rows", tensor_rows_}};
    }
    int64_t position() const override { return pos_; }
    int vocab_size() const override { return llama_vocab_n_tokens(llama_model_get_vocab(model_)); }
};

template<typename Fn> Fn symbol(void *handle, const char *name) {
    dlerror();
    void *address = dlsym(handle, name);
    const char *error = dlerror();
    if (error || !address) throw std::runtime_error(std::string("Missing ASI C ABI symbol: ") + name);
    static_assert(sizeof(Fn) == sizeof(address), "POSIX function pointer size");
    Fn result;
    std::memcpy(&result, &address, sizeof(result));
    return result;
}

class AsiEngine final : public Engine {
    void *library_ = nullptr;
    LilaAsiModel *model_ = nullptr;
    LilaAsiSession *session_ = nullptr;
    decltype(&lila_asi_open) open_ = nullptr;
    decltype(&lila_asi_close) close_ = nullptr;
    decltype(&lila_asi_model_info) info_ = nullptr;
    decltype(&lila_asi_session_create) create_ = nullptr;
    decltype(&lila_asi_session_free) free_ = nullptr;
    decltype(&lila_asi_session_reset) reset_ = nullptr;
    decltype(&lila_asi_eval_token) token_ = nullptr;
    decltype(&lila_asi_eval_batch) batch_ = nullptr;
    decltype(&lila_asi_sample) sample_ = nullptr;
    AsiV2ModelConfig config_ {};
    std::vector<float> logits_;
    uint64_t rng_ = 42;
    uint32_t pos_ = 0;
    int n_batch_;

    void cleanup() noexcept {
        if (session_ && free_) { free_(session_); session_ = nullptr; }
        if (model_ && close_) { close_(model_); model_ = nullptr; }
        if (library_) { dlclose(library_); library_ = nullptr; }
    }
public:
    AsiEngine(const std::string &path, const std::string &library_path, const Settings &settings) : n_batch_(settings.n_batch) {
        try {
            std::unique_ptr<char, decltype(&std::free)> resolved_path(realpath(library_path.c_str(), nullptr), std::free);
            if (!resolved_path) throw std::runtime_error("Unable to resolve ASI library: " + library_path);
            // A basename must refer to this filesystem file, rather than a
            // different library found through the dynamic loader search path.
            library_ = dlopen(resolved_path.get(), RTLD_NOW | RTLD_LOCAL);
            if (!library_) throw std::runtime_error(std::string("Unable to load ASI library: ") + dlerror());
            open_ = symbol<decltype(open_)>(library_, "lila_asi_open");
            close_ = symbol<decltype(close_)>(library_, "lila_asi_close");
            info_ = symbol<decltype(info_)>(library_, "lila_asi_model_info");
            create_ = symbol<decltype(create_)>(library_, "lila_asi_session_create");
            free_ = symbol<decltype(free_)>(library_, "lila_asi_session_free");
            reset_ = symbol<decltype(reset_)>(library_, "lila_asi_session_reset");
            token_ = symbol<decltype(token_)>(library_, "lila_asi_eval_token");
            batch_ = symbol<decltype(batch_)>(library_, "lila_asi_eval_batch");
            sample_ = symbol<decltype(sample_)>(library_, "lila_asi_sample");
            char error[512] = {};
            auto start = Clock::now();
            model_ = open_(path.c_str(), error, sizeof(error));
            if (!model_) throw std::runtime_error(std::string("lila_asi_open failed: ") + error);
            if (info_(model_, &config_) != 0 || config_.vocab_size == 0) throw std::runtime_error("ASI model_info failed");
            session_ = create_(model_, settings.n_ctx, settings.n_threads, error, sizeof(error));
            if (!session_) throw std::runtime_error(std::string("ASI session_create failed: ") + error);
            load_open_s = elapsed(start);
            logits_.resize(config_.vocab_size);
        } catch (...) { cleanup(); throw; }
    }
    ~AsiEngine() override { cleanup(); }
    void reset() override { reset_(session_); pos_ = 0; rng_ = 42; }
    void eval(const int32_t *ids, size_t count, bool decode = false) override {
        if (decode) {
            if (count != 1) throw std::invalid_argument("ASI decode requires exactly one token");
            if (token_(session_, ids[0], pos_, logits_.data()) != 0) throw std::runtime_error("ASI eval_token failed");
            ++pos_;
            return;
        }
        for (size_t offset = 0; offset < count; offset += static_cast<size_t>(n_batch_)) {
            auto chunk = static_cast<uint32_t>(std::min(count - offset, static_cast<size_t>(n_batch_)));
            if (batch_(session_, ids + offset, chunk, pos_, logits_.data()) != 0) throw std::runtime_error("ASI eval_batch failed");
            pos_ += chunk;
        }
    }
    int32_t sample() override {
        int32_t token = sample_(logits_.data(), config_.vocab_size, 0.0f, 1, 1.0f, &rng_);
        if (token < 0 || token >= vocab_size()) throw std::runtime_error("ASI sampler returned invalid token");
        return token;
    }
    int64_t position() const override { return pos_; }
    int vocab_size() const override { return static_cast<int>(config_.vocab_size); }
};

void validate_vocab(const std::vector<int32_t> &ids, int vocab_size) {
    if (std::any_of(ids.begin(), ids.end(), [vocab_size](int32_t id) { return id >= vocab_size; })) {
        throw std::invalid_argument("Token ID exceeds model vocabulary");
    }
}

json run_trial(const json &request) {
    std::string name = required_string(request, "engine");
    if (name != "asi" && name != "llama") throw std::invalid_argument("engine must be asi or llama");
    Settings settings {positive_int(request, "n_ctx", 1048576), positive_int(request, "n_threads", 1024),
                       positive_int(request, "n_batch", 1048576), positive_int(request, "n_gen", 1048576),
                       request.value("prepopulate", true), request.value("flash_attn", std::string("off")),
                       0, 0, false, LookupSettings{}, -1, {}, "", {}, true, "", -1};
    settings.n_threads_batch = request.contains("n_threads_batch") ? positive_int(request, "n_threads_batch", 1024) : settings.n_threads;
    settings.n_ubatch = request.contains("n_ubatch") ? positive_int(request, "n_ubatch", 1048576) : settings.n_batch;
    settings.backend_sampling = request.value("backend_sampling", false);
    settings.cpu_repack = request.value("cpu_repack", true);
    settings.lookup = lookup_settings(request);
    const bool diagnostic = request.value("op", std::string("trial")) == "diagnose";
    if (diagnostic && name != "llama") throw std::invalid_argument("Lookup diagnostics require the native C++ target");
    if (diagnostic && request.contains("validation")) {
        const auto &validation = request.at("validation");
        if (!validation.is_object()) throw std::invalid_argument("validation must be an object");
        if (validation.contains("trace_file")) settings.trace_file = required_string(validation, "trace_file");
        if (validation.contains("tensor_file")) {
            settings.tensor_file = required_string(validation, "tensor_file");
            if (!validation.contains("tensor_position") || !validation.at("tensor_position").is_number_integer())
                throw std::invalid_argument("tensor_position must be an integer");
            settings.tensor_position = validation.at("tensor_position").get<int>();
            if (settings.tensor_position < 0 || settings.tensor_position >= settings.n_ctx)
                throw std::invalid_argument("tensor_position is outside the context");
        }
        if (validation.contains("forced_ids")) {
            settings.forced_ids = token_ids(validation, "forced_ids");
            if (settings.forced_ids.size() != 2 * static_cast<size_t>(settings.n_gen + 1))
                throw std::invalid_argument("Teacher-forced IDs must cover both fixed-length turns");
        }
    }
    if (request.contains("cpu_poll")) {
        if (!request.at("cpu_poll").is_number_integer()) throw std::invalid_argument("cpu_poll must be an integer");
        settings.cpu_poll = request.at("cpu_poll").get<int>();
        if (settings.cpu_poll < 0 || settings.cpu_poll > 100) throw std::invalid_argument("cpu_poll must be 0..100");
    }
    if (request.contains("cpu_ids")) {
        const auto &value = request.at("cpu_ids");
        if (!value.is_array() || value.empty()) throw std::invalid_argument("cpu_ids must be a nonempty array");
        for (const auto &id : value) {
            if (!id.is_number_integer() || id.get<int64_t>() < 0 || id.get<int64_t>() >= GGML_MAX_N_THREADS)
                throw std::invalid_argument("cpu_ids contains an invalid CPU index");
            settings.cpu_ids.push_back(id.get<int>());
        }
    }
    if (settings.flash_attn != "off" && settings.flash_attn != "on" && settings.flash_attn != "auto") {
        throw std::invalid_argument("flash_attn must be off, on or auto");
    }
    if (settings.n_batch > settings.n_ctx) throw std::invalid_argument("n_batch must not exceed n_ctx");
    if (settings.n_ubatch > settings.n_batch) throw std::invalid_argument("n_ubatch must not exceed n_batch");
    if (settings.lookup.enabled() && settings.lookup.n_max + 1 > settings.n_ubatch)
        throw std::invalid_argument("Lookup verification must fit one physical batch");
    const auto &tokens = request.at("tokens");
    auto t1 = token_ids(tokens, "t1");
    auto t2 = token_ids(tokens, "t2");
    auto long_ids = token_ids(tokens, "long");
    if (t1.size() + t2.size() + 2 * static_cast<size_t>(settings.n_gen) > static_cast<size_t>(settings.n_ctx) ||
        long_ids.size() > static_cast<size_t>(settings.n_ctx)) {
        throw std::invalid_argument("Workload exceeds n_ctx; use a larger matched context for both engines");
    }
    const auto path = required_string(request, name == "asi" ? "asi_path" : "gguf_path");
    std::unique_ptr<Engine> engine;
    if (name == "asi") engine = std::make_unique<AsiEngine>(path, required_string(request, "asi_lib_path"), settings);
    else engine = std::make_unique<LlamaEngine>(path, settings);
    validate_vocab(t1, engine->vocab_size());
    validate_vocab(t2, engine->vocab_size());
    validate_vocab(long_ids, engine->vocab_size());
    const double populate_s = settings.prepopulate ? populate_file(path) : 0.0;
    json result {{"engine", name}, {"native", true}, {"load_open_s", engine->load_open_s},
                 {"populate_s", populate_s}, {"load_s", engine->load_open_s + populate_s},
                 {"sampler", "greedy"}, {"decode_steps_per_turn", settings.n_gen},
                 {"eos_policy", "fixed_steps"}, {"flash_attn", name == "llama" ? settings.flash_attn : "off"},
                 {"load_mode", "mmap"}, {"upstream_repack", name == "llama" && settings.cpu_repack}, {"validation_only", diagnostic}};
    if (name == "llama") {
        result["context_policy"] = {{"n_seq_max", 1},
            {"n_rs_seq", settings.lookup.enabled() && settings.lookup.rollback == "snapshots" ? settings.lookup.n_max : 0},
            {"n_outputs_max", settings.lookup.enabled() ? settings.lookup.n_max + 1 : 1},
            {"n_outputs_max_per_seq", settings.lookup.enabled() ? settings.lookup.n_max + 1 : 1},
            {"no_perf", true}, {"n_ubatch", settings.n_ubatch}, {"n_threads", settings.n_threads},
            {"n_threads_batch", settings.n_threads_batch}, {"type_k", "f16"}, {"type_v", "f16"}};
    }
    engine->reset();
    auto start = Clock::now();
    engine->eval(t1.data(), t1.size());
    int32_t token = engine->sample();
    result["t1_ttft"] = elapsed(start);
    std::vector<int32_t> generated {token};
    generated.reserve(static_cast<size_t>(settings.n_gen) + 1);
    start = Clock::now();
    engine->decode_steps(token, settings.n_gen, generated);
    result["t1_dec_s"] = elapsed(start);
    result["t1_dec"] = settings.n_gen / result.at("t1_dec_s").get<double>();
    result["t1_first_tok"] = generated.front();
    result["t1_generated_ids"] = generated;
    const auto before_t2 = engine->position();
    if (before_t2 != static_cast<int64_t>(t1.size()) + settings.n_gen) throw std::runtime_error("Turn-1 cache position mismatch");
    start = Clock::now();
    engine->eval(t2.data(), t2.size());
    token = engine->sample();
    result["t2_ttft"] = elapsed(start);
    const auto evaluated_t2 = engine->position() - before_t2;
    if (evaluated_t2 != static_cast<int64_t>(t2.size())) throw std::runtime_error("Turn-2 reuse evaluated the wrong token count");
    result["t2_eval_tokens"] = evaluated_t2;
    result["t2_pos_before"] = before_t2;
    generated.clear();
    generated.push_back(token);
    start = Clock::now();
    engine->decode_steps(token, settings.n_gen, generated);
    result["t2_dec_s"] = elapsed(start);
    result["t2_dec"] = settings.n_gen / result.at("t2_dec_s").get<double>();
    result["t2_first_tok"] = generated.front();
    result["t2_generated_ids"] = generated;
    engine->reset();
    start = Clock::now();
    engine->eval(long_ids.data(), long_ids.size());
    const double long_seconds = elapsed(start);
    result["long_prefill_s"] = long_seconds;
    result["long_prefill_tps"] = long_ids.size() / long_seconds;
    result.update(memory_and_usage());
    result["native_options"] = engine->diagnostics();
    if (diagnostic) result["validation_trace"] = dynamic_cast<LlamaEngine *>(engine.get())->validation_trace();
    return result;
}

json tokenize(const json &request) {
    init_upstream();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    const auto path = required_string(request, "model_path");
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    if (!model) throw std::runtime_error("Upstream vocab-only GGUF load failed (see stderr)");
    const auto *vocab = llama_model_get_vocab(model.get());
    const auto &prompts = request.at("prompts");
    if (!prompts.is_object() || prompts.empty()) throw std::invalid_argument("prompts must be a nonempty object");
    json result = json::object();
    for (auto it = prompts.begin(); it != prompts.end(); ++it) {
        if (!it.value().is_string()) throw std::invalid_argument("Each prompt must be a string");
        const auto text = it.value().get<std::string>();
        if (text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) throw std::invalid_argument("Prompt too large");
        int count = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, false, true);
        if (count > 0 || count == std::numeric_limits<int32_t>::min()) throw std::runtime_error("Unexpected tokenizer capacity response");
        std::vector<llama_token> ids(static_cast<size_t>(-count));
        int written = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), ids.data(), static_cast<int32_t>(ids.size()), false, true);
        if (written < 0 || static_cast<size_t>(written) != ids.size()) throw std::runtime_error("Upstream tokenizer failed");
        result[it.key()] = ids;
    }
    return result;
}

json build_info() {
    init_upstream();
    json libraries = json::array();
    std::vector<std::pair<const char *, const char *>> symbols = {
        {"native_bench", "lila_bench_execute"}, {"llama", "llama_model_load_from_file"},
        {"ggml_base", "ggml_mul_mat"}, {"ggml_backend", "ggml_backend_dev_count"},
        {"ggml_cpu", "ggml_backend_cpu_init"},
    };
    if (std::string(LILA_GGML_BLAS) == "1") {
        symbols.emplace_back("ggml_blas", "ggml_backend_blas_init");
        symbols.emplace_back("blas_vendor", "cblas_sgemm");
    }
    for (const auto &entry : symbols) {
        void *address = dlsym(RTLD_DEFAULT, entry.second);
        Dl_info location {};
        if (address && dladdr(address, &location) && location.dli_fname) {
            char *path = realpath(location.dli_fname, nullptr);
            if (!path) throw std::runtime_error("Unable to resolve an actual native library path");
            libraries.push_back({{"component", entry.first}, {"path", path}});
            std::free(path);
        }
    }
    return {{"native", true}, {"abi_version", lila_bench_abi_version()},
            {"baseline_kind", "llama.cpp-cpp"}, {"upstream_repository", "https://github.com/ggml-org/llama.cpp"},
            {"upstream_commit", LILA_LLAMA_CPP_COMMIT}, {"compiler", __VERSION__},
            {"build_type", LILA_NATIVE_BUILD_TYPE}, {"ggml_native", std::string(LILA_GGML_NATIVE) == "1"},
            {"ggml_cpu_repack", std::string(LILA_GGML_REPACK) == "1"}, {"gpu_offload", false},
            {"ggml_blas", std::string(LILA_GGML_BLAS) == "1"},
            {"system_info", llama_print_system_info()}, {"trial_loops", "native C++ for both engines"},
            {"lookup_implementations", {"none", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache"}},
            {"library_paths", libraries}};
}
}

extern "C" uint32_t lila_bench_abi_version(void) { return 1; }

extern "C" int lila_bench_execute(const char *request_json, char **response_json, char *error, size_t error_capacity) {
    if (response_json) *response_json = nullptr;
    if (error && error_capacity) error[0] = '\0';
    try {
        if (!request_json || !response_json) throw std::invalid_argument("Null request/output pointer");
        if (std::strlen(request_json) > 16 * 1024 * 1024) throw std::invalid_argument("Request exceeds 16 MiB");
        const auto request = json::parse(request_json);
        if (!request.is_object()) throw std::invalid_argument("Request must be a JSON object");
        const auto operation = required_string(request, "op");
        json response;
        if (operation == "info") response = build_info();
        else if (operation == "tokenize") response = tokenize(request);
        else if (operation == "trial" || operation == "diagnose") response = run_trial(request);
        else throw std::invalid_argument("Unknown operation: " + operation);
        const auto text = response.dump();
        auto *allocated = static_cast<char *>(std::malloc(text.size() + 1));
        if (!allocated) throw std::bad_alloc();
        std::memcpy(allocated, text.c_str(), text.size() + 1);
        *response_json = allocated;
        return 0;
    } catch (const std::exception &exception) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "%s", exception.what());
    } catch (...) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "Unknown native exception");
    }
    return -1;
}

extern "C" void lila_bench_free_string(char *response_json) { std::free(response_json); }
