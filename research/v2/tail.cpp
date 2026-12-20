// Read selected V1 _logits_ chunks and emit per-position KL without logging tokens.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int width=131072, length=512, chunks=40, first=256, rows=255;
static void check(bool ok) { if (!ok) throw std::runtime_error("invalid tail probe"); }
template<class T>
static void read(std::ifstream &f,T *p,int n) {
    f.read(reinterpret_cast<char*>(p),sizeof(T)*n);
    check(f.good());
}

int main(int argc,char **argv) {
    check(argc>=4);
    std::ifstream f(argv[2],std::ios::binary);
    char magic[8];
    read(f,magic,8);
    int32_t h[3];
    read(f,h,3);
    check(std::string(magic,8)=="_logits_" && h[0]==length && h[1]==width && h[2]==chunks);
    std::vector<llama_token> tokens(chunks*length);
    read(f,tokens.data(),tokens.size());
    for (auto id:tokens) check(id>=0 && id<width);
    auto pos=f.tellg();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.use_extra_bufts=false;
    mp.n_gpu_layers=0;
    auto model=llama_model_load_from_file(argv[1],mp);
    check(model);
    auto vocab=llama_model_get_vocab(model);
    check(llama_vocab_n_tokens(vocab)==width && !llama_vocab_get_add_eos(vocab));
    auto p=llama_context_default_params();
    p.n_ctx=p.n_batch=p.n_ubatch=length;
    p.n_threads=p.n_threads_batch=4;
    p.op_offload=p.offload_kqv=false;
    auto ctx=llama_init_from_model(model,p);
    check(ctx);
    auto batch=llama_batch_ext_init(ctx);
    check(batch);
    std::vector<uint16_t> packed(width);
    std::puts("chunk,position,kl,same_top,reference_top_p,candidate_p_at_reference_top,loss_delta");
    for (int a=3;a<argc;a++) {
        const int ci=std::stoi(argv[a])-1;
        check(ci>=0 && ci<chunks);
        f.seekg(pos+std::streamoff(ci)*rows*(width+4)*2);
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(batch);
        auto ids=tokens.data()+length*ci;
        for (llama_pos i=0;i<length;i++) {
            auto token=i==0 && llama_vocab_get_add_bos(vocab) ? llama_vocab_bos(vocab) : ids[i];
            auto j=llama_batch_ext_add_token(batch,0,token);
            check(j>=0 && llama_batch_ext_set_pos(batch,j,&i) && llama_batch_ext_set_output_logits(batch,j,i>=first));
        }
        check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch));
        for (int j=first;j<length-1;j++) {
            float header[2];
            read(f,header,2);
            read(f,packed.data(),width);
            auto x=llama_get_logits_ith(ctx,j);
            check(x);
            int top=std::max_element(x,x+width)-x;
            int ref=std::max_element(packed.begin(),packed.end())-packed.begin();
            double z=0;
            for (int k=0;k<width;k++) z+=std::exp(x[k]-x[top]);
            float logz=x[top]+float(std::log(z));
            auto base=[&](int k){return header[0]*packed[k]+header[1];};
            double kl=0;
            for (int k=0;k<width;k++) {
                float q=base(k);
                if (q>-16.f) kl+=std::exp(q)*(q-x[k]+logz);
            }
            check(std::isfinite(kl));
            std::printf("%d,%d,%.9g,%d,%.9g,%.9g,%.9g\n",ci+1,j,kl,top==ref,
                std::exp(base(ref)),std::exp(x[ref]-logz),logz-x[ids[j+1]]+base(ids[j+1]));
        }
        std::fflush(stdout);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
