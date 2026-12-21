// llama.cpp b12973. Score one independent text or capture routing and squared ReLU.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct trace {
    std::ofstream raw;
    bool error=false;
    bool routes_only=false;
};

static bool observe(ggml_tensor *t, bool ask, void *user) {
    auto &s=*static_cast<trace*>(user);
    int layer=-1;
    if (t->op==GGML_OP_MUL_MAT_ID && t->src[0] &&
        std::sscanf(t->src[0]->name,"blk.%d.",&layer)==1 &&
        std::strstr(t->src[0]->name,".ffn_up_exps.weight")) {
        if (ask) return true;
        auto x=t->src[1];
        int n=ggml_nelements(x)/2688;
        if(x->type!=GGML_TYPE_F32 || x->ne[0]!=2688 || !ggml_is_contiguous(x) ||
           n<2 || n>256 || ggml_nelements(x)!=2688*n) {s.error=true;return false;}
        std::vector<float> data(2688*n);
        ggml_backend_tensor_get(x,data.data(),0,data.size()*4);
        std::printf("up %d %d %lld\n",layer,n,(long long)s.raw.tellp());
        s.raw.write(reinterpret_cast<char*>(data.data()),data.size()*4);
        return s.raw.good();
    }
    const bool ids=std::sscanf(t->name,"ffn_moe_topk-%d",&layer)==1;
    const bool act=std::sscanf(t->name,"ffn_moe_relu_sqr-%d",&layer)==1;
    if (ask) return ids || (act && !s.routes_only);
    const int rows=ids ? 1 : 6;
    const int width=ids ? 6 : 1856;
    const int tokens=t->ne[ids ? 1 : 2];
    if (ids==act || t->type!=(ids ? GGML_TYPE_I32 : GGML_TYPE_F32) ||
            t->ne[0]!=width || (act && t->ne[1]!=6) || tokens<1 || tokens>256 ||
            ggml_nelements(t)!=int64_t(width)*rows*tokens || t->nb[0]!=4) {
        std::fprintf(stderr,"unexpected tensor %s [%ld,%ld,%ld]\n",t->name,
                     long(t->ne[0]),long(t->ne[1]),long(t->ne[2]));
        s.error=true;
        return false;
    }
    std::printf("%s %d %d %lld\n",ids ? "ids" : "act",layer,tokens,(long long)s.raw.tellp());
    std::vector<char> buf(width*4);
    for (int j=0;j<tokens;j++) for (int k=0;k<rows;k++) {
        ggml_backend_tensor_get(t,buf.data(),j*t->nb[ids ? 1 : 2]+k*t->nb[1],buf.size());
        s.raw.write(buf.data(),buf.size());
    }
    s.error |= !s.raw.good();
    return !s.error;
}

int main(int argc,char **argv) {
    const bool routes_only=argc==5 && std::strcmp(argv[4],"--routes-only")==0;
    if (argc!=3 && argc!=4 && !routes_only) return 2;
    std::ifstream file(argv[2]);
    std::string input((std::istreambuf_iterator<char>(file)),{});
    if (input.empty() || input.size()>4096) return 3;
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],mp);
    if (!model) return 4;
    auto vocab=llama_model_get_vocab(model);
    llama_token tokens[256];
    int n=llama_tokenize(vocab,input.data(),input.size(),tokens,256,true,false);
    if (n<2 || n>256) return 5;
    auto c=llama_context_default_params();
    c.n_ctx=512;
    c.n_batch=c.n_ubatch=256;
    c.n_threads=c.n_threads_batch=routes_only ? 4 : 2;
    c.offload_kqv=c.op_offload=false;
    trace s;
    s.routes_only=routes_only;
    if (argc>=4) {
        s.raw.open(argv[3],std::ios::binary);
        if (!s.raw) return 6;
        c.cb_eval=observe;
        c.cb_eval_user_data=&s;
    }
    auto ctx=llama_init_from_model(model,c);
    if (!ctx) return 7;
    auto b=llama_batch_ext_init(ctx);
    if (!b) return 8;
    for (llama_pos i=0;i<n;i++) {
        auto j=llama_batch_ext_add_token(b,0,tokens[i]);
        if (j<0 || !llama_batch_ext_set_pos(b,j,&i) || !llama_batch_ext_set_output_logits(b,j,true)) return 9;
    }
    if (llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b) || s.error) return 10;
    const int width=llama_vocab_n_tokens(vocab);
    double loss=0;
    for (int j=0;j<n-1;j++) {
        auto row=llama_get_logits_ith(ctx,j);
        if (!row) return 11;
        auto top=std::max_element(row,row+width);
        double z=0;
        for (int k=0;k<width;k++) z+=std::exp(double(row[k])-*top);
        loss+=std::log(z)+*top-row[tokens[j+1]];
        std::printf("pair %d %d %ld\n",tokens[j],tokens[j+1],long(top-row));
    }
    if (!std::isfinite(loss)) return 12;
    if (argc>=4) {
        s.raw.close();
        if (!s.raw.good()) return 13;
    }
    std::printf("loss %d %.12g\n",n-1,loss/(n-1));
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
