#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <regex>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Options {
    std::string model, prompts, out, tag;
    int predict=128, ngl=99, ctx=4096, ubatch=128, threads=8, limit=0;
    bool chat=false, baseline=false;
};
static Options parse(int argc, char **argv) {
    Options o;
    for (int i=1; i<argc; ++i) {
        std::string k=argv[i];
        if(k=="--chat") {o.chat=true; continue;}
        if(k=="--baseline") {o.baseline=true; continue;}
        if(i+1>=argc) throw std::runtime_error("missing value for "+k);
        std::string v=argv[++i];
        if(k=="-m"||k=="--model") o.model=v;
        else if(k=="--prompt-dir") o.prompts=v;
        else if(k=="--out") o.out=v;
        else if(k=="--tag") o.tag=v;
        else if(k=="--n-predict") o.predict=std::stoi(v);
        else if(k=="-ngl"||k=="--n-gpu-layers") o.ngl=std::stoi(v);
        else if(k=="-c"||k=="--ctx-size") o.ctx=std::stoi(v);
        else if(k=="--ubatch") o.ubatch=std::stoi(v);
        else if(k=="-t"||k=="--threads") o.threads=std::stoi(v);
        else if(k=="--limit") o.limit=std::stoi(v);
        else throw std::runtime_error("unknown flag: "+k);
    }
    if(o.model.empty()||o.prompts.empty()||o.out.empty()||o.tag.empty()||o.predict<1||o.ctx<2||o.ubatch<1||o.threads<1||o.limit<0) {
        throw std::runtime_error("Usage: llama-logit-lens -m model.gguf --prompt-dir sharegpt50_short --out ranks.csv --tag MODEL [-ngl 99] [-c 4096] [--n-predict 128] [--limit 0 (all)] [--chat] [--baseline]");
    }
    return o;
}
struct Prompt {std::string id, group, text;};
static std::vector<Prompt> read_prompts(const std::string &path) {
    namespace fs = std::filesystem;
    std::map<int,std::vector<Prompt>> buckets;
    const std::regex name_re(R"(^prompt_([0-9]+)_([0-9]+)\.txt$)");
    for (const auto &entry : fs::directory_iterator(path)) {
        if (!entry.is_regular_file()) continue;
        auto name=entry.path().filename().string();
        std::smatch m;
        if (!std::regex_match(name,m,name_re)) continue;
        std::ifstream in(entry.path(), std::ios::binary);
        if (!in) throw std::runtime_error("cannot open "+entry.path().string());
        std::ostringstream contents; contents << in.rdbuf();
        auto text=contents.str();
        if (text.empty()) throw std::runtime_error("empty prompt "+name);
        if (text.size() >= 3 && text.compare(0,3,"\xef\xbb\xbf")==0) text.erase(0,3);
        buckets[std::stoi(m[1])].push_back({entry.path().stem().string(),m[1],std::move(text)});
    }
    for (auto &b : buckets) {
        std::sort(b.second.begin(),b.second.end(),[](const Prompt&a,const Prompt&b){return a.id<b.id;});
    }
    // Round-robin across the original length buckets so a smoke limit is balanced.
    std::vector<Prompt> result;
    for (size_t i=0;;++i) {
        bool any=false;
        for (auto &b : buckets) if (i<b.second.size()) {result.push_back(std::move(b.second[i])); any=true;}
        if (!any) break;
    }
    if(result.empty()) throw std::runtime_error("no prompt_N_NN.txt files in "+path);
    return result;
}
static std::string quote(const std::string &s) {
    std::string out="\""; for(char c:s) {if(c=='\"') out+='\"'; out+=c;} return out+'\"';
}
static std::vector<int> depths(const Options &o,int L) {
    if(o.baseline) return {L};
    std::vector<int> d;
    for(int i=(L+1)/2;i<L;i+=4) d.push_back(i);
    d.push_back(L); return d;
}
struct Capture {
    int vocab=0, columns=0;
    bool active=false;
    std::vector<float> logits;
    std::string error;
};
static bool callback(ggml_tensor *t,bool ask,void *user) {
    auto &c=*static_cast<Capture*>(user);
    const char *name=ggml_get_name(t);
    if(!c.active||!name||std::strcmp(name,"logit_lens-batch")!=0) return ask?false:true;
    if(ask) return true;
    if(t->type!=GGML_TYPE_F32 || t->ne[0]!=c.vocab || t->ne[1]!=c.columns || t->ne[2]!=1 || t->ne[3]!=1 || !ggml_is_contiguous(t)) {
        c.error="unexpected batched projection tensor shape/type"; return false;
    }
    if(!c.logits.empty()) {c.error="duplicate projection"; return false;}
    c.logits.resize(size_t(c.vocab)*c.columns);
    ggml_backend_tensor_get(t,c.logits.data(),0,c.logits.size()*sizeof(float));
    return true;
}
static std::string format_prompt(const llama_model *model,const Prompt&p,bool chat) {
    if(!chat) return p.text;
    const char *tmpl=llama_model_chat_template(model,nullptr);
    if(!tmpl) throw std::runtime_error("model has no chat template; use raw prompts");
    llama_chat_message msg={"user",p.text.c_str()};
    std::vector<char> buf(std::max<size_t>(1024,p.text.size()*4+256));
    int n=llama_chat_apply_template(tmpl,&msg,1,true,buf.data(),int(buf.size()));
    if(n<0) throw std::runtime_error("chat template unsupported; use raw prompts");
    if(n>(int)buf.size()) {buf.resize(n+1); n=llama_chat_apply_template(tmpl,&msg,1,true,buf.data(),int(buf.size()));}
    if(n<0||n>(int)buf.size()) throw std::runtime_error("chat template format failed");
    return std::string(buf.data(),n);
}
static std::vector<llama_token> tokenize(const llama_vocab*v,const std::string&s) {
    int n=-llama_tokenize(v,s.data(),int(s.size()),nullptr,0,true,true);
    if(n<=0) throw std::runtime_error("prompt tokenization failed");
    std::vector<llama_token> t(n);
    n=llama_tokenize(v,s.data(),int(s.size()),t.data(),int(t.size()),true,true);
    if(n<=0) throw std::runtime_error("prompt tokenization failed");
    t.resize(n); return t;
}
static void decode(llama_context *ctx,llama_token *tokens,int n,Capture&cap,bool active) {
    cap.active=active; cap.logits.clear(); cap.error.clear();
    int rc=llama_decode(ctx,llama_batch_get_one(tokens,n));
    llama_synchronize(ctx);
    if(rc!=0||!cap.error.empty()) throw std::runtime_error("decode failed: "+std::to_string(rc)+" "+cap.error);
}
static int argmax(const float *x,int n) {
    for(int i=0;i<n;++i) if(!std::isfinite(x[i])) throw std::runtime_error("nonfinite logits");
    return int(std::max_element(x,x+n)-x);
}
// Deterministic tie-breaking: lower token ID first, same as argmax above.
static int rank_of(const float*x,int n,int target) {
    int rank=1;
    for(int i=0;i<n;++i) {
        if(!std::isfinite(x[i])) throw std::runtime_error("nonfinite lens logits");
        if(x[i]>x[target]||(x[i]==x[target]&&i<target)) ++rank;
    }
    return rank;
}
int main(int argc,char **argv) {
    try {
        auto o=parse(argc,argv); auto prompts=read_prompts(o.prompts);
        if(o.limit&&int(prompts.size())>o.limit) prompts.resize(o.limit);
        ggml_backend_load_all(); llama_backend_init();
        auto mp=llama_model_default_params(); mp.n_gpu_layers=o.ngl;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(o.model.c_str(),mp),llama_model_free);
        if(!model) throw std::runtime_error("model load failed");
        char arch[128]={}; llama_model_meta_val_str(model.get(),"general.architecture",arch,sizeof(arch));
        if(std::string(arch)!="qwen3"&&std::string(arch)!="llama"&&std::string(arch)!="qwen3moe") throw std::runtime_error("unsupported graph architecture: "+std::string(arch));
        const auto *vocab=llama_model_get_vocab(model.get());
        int L=llama_model_n_layer(model.get()); int V=llama_vocab_n_tokens(vocab);
        auto ds=depths(o,L);
#ifdef _WIN32
        if(_putenv_s("LLAMA_LOGIT_LENS",o.baseline?"0":"1")!=0) throw std::runtime_error("cannot set probe mode");
#else
        if(setenv("LLAMA_LOGIT_LENS",o.baseline?"0":"1",1)!=0) throw std::runtime_error("cannot set probe mode");
#endif
        Capture cap; cap.vocab=V; cap.columns=int(ds.size());
        std::cerr<<"[LENS] prompts="<<prompts.size()<<" layers="<<L<<" vocab="<<V<<" depths=";
        for(auto d:ds) std::cerr<<d<<",";
        std::cerr<<" baseline="<<o.baseline<<" chat="<<o.chat<<"\n";
        auto cp=llama_context_default_params(); cp.n_ctx=o.ctx; cp.n_batch=cp.n_ubatch=std::min(o.ctx,o.ubatch); cp.n_threads=cp.n_threads_batch=o.threads; cp.n_seq_max=1;
        if(!o.baseline) {cp.cb_eval=callback; cp.cb_eval_user_data=&cap;}
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        if(!ctx) throw std::runtime_error("context init failed");
        std::ifstream exists(o.out); if(exists.good()) throw std::runtime_error("output exists; choose new --out: "+o.out);
        std::ofstream csv(o.out); if(!csv) throw std::runtime_error("cannot write output");
        csv<<"model,prompt_id,category,step,prompt_tokens,context_tokens,depth,total_layers,prefill_token_id,target_id,lens_top1,rank,is_eog,final_check_max_abs\n";
        size_t count=0; double max_delta=0; size_t control_mismatch=0;
        for(const auto &p:prompts) {
            auto tokens=tokenize(vocab,format_prompt(model.get(),p,o.chat));
            if(tokens.size()+size_t(o.predict)>llama_n_ctx(ctx.get())) throw std::runtime_error("context too short for "+p.id);
            cap.active=false; llama_memory_clear(llama_get_memory(ctx.get()),false);
            for(size_t off=0;off<tokens.size();) {
                int n=int(std::min<size_t>(cp.n_ubatch,tokens.size()-off));
                decode(ctx.get(),tokens.data()+off,n,cap,false); off+=n;
            }
            // The prefill prediction is not a decode sample. Feed it into a true one-token decode.
            const float *prefill=llama_get_logits_ith(ctx.get(),-1);
            if(!prefill) throw std::runtime_error("missing prefill logits");
            const int first=argmax(prefill,V);
            llama_token next=first;
            int completed=0;
            while(completed<o.predict && !llama_vocab_is_eog(vocab,next)) {
                const int step=completed;
                decode(ctx.get(),&next,1,cap,!o.baseline);
                const float *final=llama_get_logits_ith(ctx.get(),-1);
                if(!final) throw std::runtime_error("missing final logits");
                const int token=argmax(final,V); const bool eog=llama_vocab_is_eog(vocab,token);
                if(!o.baseline && cap.logits.size()!=size_t(V)*ds.size()) throw std::runtime_error("missing batched projection; check graph callback and build");
                double delta=0;
                if(!o.baseline) {
                    const float *last=cap.logits.data()+(ds.size()-1)*size_t(V);
                    for(int i=0;i<V;++i) delta=std::max(delta,std::abs(double(last[i])-final[i]));
                    max_delta=std::max(delta,max_delta);
                    if(argmax(last,V)!=token) ++control_mismatch;
                }
                for(size_t j=0;j<ds.size();++j) {
                    const float *z=o.baseline?final:cap.logits.data()+j*size_t(V);
                    csv<<quote(o.tag)<<','<<quote(p.id)<<','<<quote(p.group)<<','<<step<<','<<tokens.size()<<','<<tokens.size()+step+1<<','<<ds[j]<<','<<L<<','<<first<<','<<token<<','<<argmax(z,V)<<','<<rank_of(z,V,token)<<','<<int(eog)<<','<<delta<<'\n';
                }
                ++count; ++completed;
                next=token;
            }
            csv.flush();
            std::cerr<<"[LENS] prompt="<<p.id<<" prompt_tokens="<<tokens.size()<<" prefill_token="<<first
                     <<" positions="<<completed<<" positions_total="<<count<<" final_control_mismatch="<<control_mismatch<<"\n";
        }
        std::cerr<<"[LENS] complete positions="<<count<<" max_final_delta="<<max_delta<<" final_control_mismatch="<<control_mismatch<<"\n";
        if(control_mismatch) throw std::runtime_error("final-depth projection sanity check failed; do not interpret this run");
        if(!count) throw std::runtime_error("no decode positions; all prompts ended during prefill");
        ctx.reset(); model.reset(); llama_backend_free(); return 0;
    } catch(const std::exception &e) {std::cerr<<"[LENS] ERROR: "<<e.what()<<'\n'; return 1;}
}
