// CPU-only, b12973. One model per process and independent, cold contexts.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/resource.h>
#include <vector>
static void check(bool b){ if(!b) std::abort(); }
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char **argv){
    check(argc==2);
    const char *path = std::getenv("CASCADE_TOKEN_FILE");
    FILE *capture = path ? std::fopen(path, "wx") : nullptr;
    check(!path || capture);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],mp);
    check(model);
    auto v=llama_model_get_vocab(model);
    int width=llama_vocab_n_tokens(v);
    auto c=llama_context_default_params();
    c.n_ctx=512; c.n_threads=c.n_threads_batch=2;
    c.n_batch=c.n_ubatch=256; c.offload_kqv=c.op_offload=false;
    auto ctx=llama_init_from_model(model,c); check(ctx);
    auto b=llama_batch_ext_init(ctx); check(b);
    const char *questions[]={"How many minutes are in three hours?","What is 18 plus 27?",
        "How many sides does a hexagon have?","What is 12 times 7?"};
    for(int i=0;i<8;i++){
        std::string input;
        if(i<4){
            std::ifstream f("results/v3/"+std::to_string(i+4)+".txt");
            check(f.good()); input.assign(std::istreambuf_iterator<char>(f),{});
        } else input=std::string("Q: How many days are in a week?\nA: 7\nQ: ")+questions[i-4]+"\nA:";
        llama_token ids[256];
        int n=llama_tokenize(v,input.data(),input.size(),ids,256,true,false);
        check(n>=2 && n<=256);
        if(capture){
            std::fprintf(capture,"input %d %d",i,n);
            for(int j=0;j<n;j++) std::fprintf(capture," %d",ids[j]);
            std::fputc('\n',capture);
        }
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(b);
        for(llama_pos j=0;j<n;j++){
            auto k=llama_batch_ext_add_token(b,0,ids[j]);
            check(k>=0 && llama_batch_ext_set_pos(b,k,&j) && llama_batch_ext_set_output_logits(b,k,true));
        }
        check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b));
        if(i<4){
            double loss=0;
            for(int j=0;j<n-1;j++){
                auto p=llama_get_logits_ith(ctx,j); check(p);
                double best=*std::max_element(p,p+width),sum=0;
                for(int k=0;k<width;k++) sum+=std::exp(p[k]-best);
                loss+=std::log(sum)+best-p[ids[j+1]];
            }
            check(std::isfinite(loss));
            printf("nll %d %d %.12g\n",i+4,n-1,loss);
        } else {
            auto p=llama_get_logits_ith(ctx,n-1); check(p);
            std::vector<llama_token> tokens;
            llama_token eog = -1;
            double start=now();
            for(llama_pos j=n;j<n+16;j++){
                auto t=llama_token(std::max_element(p,p+width)-p);
                if(llama_vocab_is_eog(v,t)){ eog=t; break; }
                tokens.push_back(t); llama_batch_ext_clear(b);
                auto k=llama_batch_ext_add_token(b,0,t);
                check(k>=0 && llama_batch_ext_set_pos(b,k,&j) && llama_batch_ext_set_output_logits(b,k,true));
                check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b));
                p=llama_get_logits_ith(ctx,0); check(p);
            }
            double elapsed=now()-start;
            if(capture){
                std::fprintf(capture,"generated %d %zu %d",i-4,tokens.size(),eog);
                for(auto t:tokens) std::fprintf(capture," %d",t);
                std::fputc('\n',capture);
            }
            char text[4096]={};
            check(!tokens.empty() && llama_detokenize(v,tokens.data(),tokens.size(),text,sizeof(text)-1,true,false)>=0);
            printf("answer %d %zu %.6f %s\n",i-4,tokens.size(),elapsed,std::string(text).substr(0,std::string(text).find('\n')).c_str());
        }
        fflush(stdout);
    }
    if(capture){
        check(!std::ferror(capture));
        check(std::fclose(capture)==0);
    }
    rusage stats{}; check(!getrusage(RUSAGE_SELF,&stats));
    printf("rss %ld faults %ld\n",stats.ru_maxrss,stats.ru_majflt);
    llama_batch_ext_free(b); llama_free(ctx); llama_model_free(model); llama_backend_free();
}
