#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <iostream>
#include <cstring>

struct trace_state {
    std::filesystem::path out;
    int step = 0;
};
static bool capture(ggml_tensor * t, bool ask, void * opaque) {
    const std::string name(t->name);
    if (name.rfind("l_out-", 0) != 0 && name.rfind("loop_mixed-", 0) != 0) {
        return false;
    }
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        throw std::runtime_error("unexpected trace tensor layout: " + name);
    }
    auto & state = *static_cast<trace_state *>(opaque);
    std::vector<float> values(ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, values.size() * sizeof(float));
    std::ofstream f(state.out / (std::to_string(state.step) + "-" + name + ".bin"), std::ios::binary);
    f.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    return bool(f);
}
int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr << "Usage: trace MODEL.gguf LORA.gguf OUTPUT_DIR\n";
        return 2;
    }
    llama_backend_init();
    trace_state state{argv[3]};
    std::filesystem::create_directories(state.out);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto * adapter = llama_adapter_lora_init(model, argv[2]);
    if (!adapter) return 4;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 32;
    cp.n_ubatch = 32;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &state;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 5;
    float scale = 1.0f;
    if (llama_set_adapters_lora(ctx, &adapter, 1, &scale)) return 6;
    llama_token tokens[] = {1, 2, 3, 4};
    for (int i = 0; i < 2; i++) {
        state.step = i;
        auto batch = llama_batch_init(4, 0, 1);
        batch.n_tokens = i == 0 ? 3 : 1;
        for (int j = 0; j < batch.n_tokens; j++) {
            batch.token[j] = tokens[i == 0 ? j : 3];
            batch.pos[j] = i == 0 ? j : 3;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = 1;
        }
        if (llama_decode(ctx, batch) != 0) return 7;
        llama_synchronize(ctx);
        llama_batch_free(batch);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
