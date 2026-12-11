// Isolated dense Qwen3 prefix benchmark: real GGUF layer weights, one CUDA
// execution backend, synthetic hidden states and F16 history, no embedding/LM head.
// The layer graph mirrors src/models/qwen3.cpp's attention + SwiGLU path.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

template<class T, void (*F)(T *)> using ptr = std::unique_ptr<T, decltype(F)>;
using clock_type = std::chrono::steady_clock;
using tensor = ggml_tensor;
static double ms(clock_type::time_point t) {
    return std::chrono::duration<double, std::milli>(clock_type::now()-t).count();
}
static void require(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error(why);
}
struct options {
    std::string model;
    int layers = 4, batch = 1, kv = 512, warmups = 3, repeats = 20;
    bool trace = false;
};
static options parse(int argc, char **argv) {
    options o;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--help" || k == "-h") {
            std::cout << "llama-gpu-stage-bench --model FILE [--layers N] [--batch N] [--kv TOTAL] [--warmups N] [--repeats N] [--trace]\n";
            std::exit(0);
        }
        if (k == "--trace") { o.trace = true; continue; }
        require(i+1 < argc, "missing value: "+k);
        std::string v = argv[++i];
        if (k == "--model") o.model = v;
        else {
            size_t nread = 0;
            int n = std::stoi(v, &nread);
            require(nread == v.size(), "invalid integer: "+v);
            if (k == "--layers") o.layers = n;
            else if (k == "--batch") o.batch = n;
            else if (k == "--kv") o.kv = n;
            else if (k == "--warmups") o.warmups = n;
            else if (k == "--repeats") o.repeats = n;
            else throw std::runtime_error("unknown flag: "+k);
        }
    }
    require(!o.model.empty() && o.layers>0 && o.layers<=64 && o.batch>0 &&
            o.kv>=o.batch && o.kv<=32768 && o.kv%256==0 &&
            o.warmups>=1 && o.repeats>0, "invalid options (KV total must be a multiple of 256)");
    return o;
}
static uint32_t u32(const gguf_context * g, const char * key, uint32_t fallback=0) {
    auto id=gguf_find_key(g,key);
    if (id<0) { require(fallback>0, std::string("missing key: ")+key); return fallback; }
    require(gguf_get_kv_type(g,id)==GGUF_TYPE_UINT32, std::string("invalid key: ")+key);
    return gguf_get_val_u32(g,id);
}
static float f32(const gguf_context *g,const char *key,float fallback=0) {
    auto id=gguf_find_key(g,key);
    if (id<0) { require(fallback>0, std::string("missing key: ")+key); return fallback; }
    require(gguf_get_kv_type(g,id)==GGUF_TYPE_FLOAT32, std::string("invalid key: ")+key);
    return gguf_get_val_f32(g,id);
}
struct weight {
    tensor * t;
    uint64_t offset;
};
struct layer {
    tensor * an, *qn, *kn, *q, *k, *v, *o, *fn, *gate, *up, *down;
    tensor * ck, *cv;
};
static double quantile(std::vector<double> v, double p) {
    std::sort(v.begin(),v.end());
    if (p==0.5 && v.size()%2==0) return (v[v.size()/2-1]+v[v.size()/2])/2;
    return v[std::max<size_t>(1, size_t(std::ceil(p*v.size())))-1];
}
static int run(options a) {
    ggml_backend_load_all();
    auto dev=ggml_backend_dev_by_name("CUDA0");
    require(dev && ggml_backend_dev_type(dev)==GGML_BACKEND_DEVICE_TYPE_GPU, "CUDA0 unavailable; no CPU fallback");
    ptr<ggml_backend,ggml_backend_free> backend(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    require(bool(backend),"CUDA initialization failed");
    auto bn=backend.get();
    ggml_context * raw=nullptr;
    ptr<gguf_context,gguf_free> gguf(gguf_init_from_file(a.model.c_str(),{true,&raw}),gguf_free);
    ptr<ggml_context,ggml_free> meta(raw,ggml_free);
    require(bool(gguf)&&bool(meta),"cannot read GGUF metadata");
    auto g=gguf.get();
    auto arch=gguf_find_key(g,"general.architecture");
    require(arch>=0 && std::strcmp(gguf_get_val_str(g,arch),"qwen3")==0,"dense Qwen3 only");
    auto scaling=gguf_find_key(g,"qwen3.rope.scaling.type");
    require(scaling<0 || std::strcmp(gguf_get_val_str(g,scaling),"none")==0,"unsupported RoPE scaling");
    int64_t d=u32(g,"qwen3.embedding_length"), nh=u32(g,"qwen3.attention.head_count");
    require(nh>0,"invalid head count");
    int64_t nk=u32(g,"qwen3.attention.head_count_kv",nh);
    int64_t hd=u32(g,"qwen3.attention.key_length",d/nh);
    int64_t hq=nh*hd, hk=nk*hd;
    require(nh>0 && nk>0 && nh%nk==0 && hd>0 &&
            u32(g,"qwen3.attention.value_length",hd)==hd &&
            u32(g,"qwen3.rope.dimension_count",hd)==hd &&
            a.layers<=int(u32(g,"qwen3.block_count")),"unsupported Qwen3 shape");
    int ctx_orig=u32(g,"qwen3.context_length");
    float eps=f32(g,"qwen3.attention.layer_norm_rms_epsilon"), rope=f32(g,"qwen3.rope.freq_base",10000.f);
    ptr<ggml_context,ggml_free> weights(ggml_init({ggml_tensor_overhead()*(32*a.layers+32),nullptr,true}),ggml_free);
    ptr<ggml_context,ggml_free> kv(ggml_init({ggml_tensor_overhead()*(4*a.layers+16),nullptr,true}),ggml_free);
    require(bool(weights)&&bool(kv),"metadata allocation failed");
    std::vector<weight> uploads;
    std::vector<layer> ls;
    for(int i=0;i<a.layers;++i) {
        auto get=[&](const char * suffix) {
            std::string name="blk."+std::to_string(i)+"."+suffix+".weight";
            auto id=gguf_find_tensor(g,name.c_str());
            auto * s=ggml_get_tensor(meta.get(),name.c_str());
            require(id>=0 && s,"missing weight: "+name);
            auto * t=ggml_new_tensor(weights.get(),s->type,GGML_MAX_DIMS,s->ne);
            require(ggml_nbytes(t)==gguf_get_tensor_size(g,id),"weight size mismatch: "+name);
            ggml_set_name(t,name.c_str());
            uploads.push_back({t,gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id)});
            return t;
        };
        layer w {get("attn_norm"),get("attn_q_norm"),get("attn_k_norm"),
                 get("attn_q"),get("attn_k"),get("attn_v"),get("attn_output"),
                 get("ffn_norm"),get("ffn_gate"),get("ffn_up"),get("ffn_down"),
                 ggml_new_tensor_2d(kv.get(),GGML_TYPE_F16,hk,a.kv),
                 ggml_new_tensor_2d(kv.get(),GGML_TYPE_F16,hk,a.kv)};
        require(w.q->ne[0]==d && w.q->ne[1]==hq && w.k->ne[1]==hk &&
                w.v->ne[1]==hk && w.o->ne[0]==hq && w.o->ne[1]==d,"attention weight shape mismatch");
        ls.push_back(w);
    }
    std::cerr << "[GPU_STAGE] allocate/load weights layers=" << a.layers << " batch=" << a.batch << " kv=" << a.kv << std::endl;
    ptr<ggml_backend_buffer,ggml_backend_buffer_free> wb(ggml_backend_alloc_ctx_tensors(weights.get(),bn),ggml_backend_buffer_free);
    require(bool(wb),"GPU weight allocation failed; reduce --layers");
    ggml_backend_buffer_set_usage(wb.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream f(a.model,std::ios::binary);
    require(bool(f),"cannot open weights");
    double read_ms=0,upload_ms=0;
    std::vector<char> staging;
    for(auto w:uploads) {
        staging.resize(ggml_nbytes(w.t));
        auto t=clock_type::now();
        f.seekg(std::streamoff(w.offset));
        f.read(staging.data(),std::streamsize(staging.size()));
        require(bool(f),"GGUF weight read failed");
        read_ms+=ms(t);
        t=clock_type::now();
        ggml_backend_tensor_set(w.t,staging.data(),0,staging.size());
        ggml_backend_synchronize(bn);
        upload_ms+=ms(t);
    }
    std::vector<char>().swap(staging);
    std::cerr << "[GPU_STAGE] initialize KV" << std::endl;
    ptr<ggml_backend_buffer,ggml_backend_buffer_free> kb(ggml_backend_alloc_ctx_tensors(kv.get(),bn),ggml_backend_buffer_free);
    require(bool(kb),"GPU KV allocation failed");
    ggml_backend_buffer_clear(kb.get(),0);
    const int64_t h=a.kv-a.batch, b=a.batch;
    std::vector<ggml_fp16_t> hist(h*hk);
    for(size_t i=0;i<hist.size();++i) hist[i]=ggml_fp32_to_fp16(.015f*std::sin(float(i%97)));
    for(auto w:ls) for(auto * t:{w.ck,w.cv})
        if(!hist.empty()) ggml_backend_tensor_set(t,hist.data(),0,hist.size()*sizeof(hist[0]));
    ggml_backend_synchronize(bn);
    const size_t nodes=512*a.layers+512;
    ptr<ggml_context,ggml_free> gc(ggml_init({ggml_tensor_overhead()*(nodes*2)+ggml_graph_overhead_custom(nodes,false)+65536,nullptr,true}),ggml_free);
    require(bool(gc),"graph metadata allocation failed");
    auto * c=gc.get();
    auto * graph=ggml_new_graph_custom(c,nodes,false);
    auto * input=ggml_new_tensor_2d(c,GGML_TYPE_F32,d,b);
    auto * pos=ggml_new_tensor_1d(c,GGML_TYPE_I32,b);
    auto * ids=ggml_new_tensor_1d(c,GGML_TYPE_I64,b);
    auto * mask=ggml_new_tensor_2d(c,GGML_TYPE_F16,a.kv,b);
    ggml_set_name(input,"stage_input");
    ggml_set_name(pos,"stage_positions");
    ggml_set_name(ids,"stage_kv_indices");
    ggml_set_name(mask,"stage_mask");
    // These addresses and contents must survive every replay of the graph.
    for(auto * t:{input,pos,ids,mask}) { ggml_set_input(t); ggml_set_output(t); }
    auto * x=input;
    for(auto w:ls) {
        auto * norm=ggml_mul(c,ggml_rms_norm(c,x,eps),w.an);
        auto * q=ggml_reshape_3d(c,ggml_mul_mat(c,w.q,norm),hd,nh,b);
        auto * k=ggml_reshape_3d(c,ggml_mul_mat(c,w.k,norm),hd,nk,b);
        auto * v=ggml_reshape_3d(c,ggml_mul_mat(c,w.v,norm),hd,nk,b);
        q=ggml_mul(c,ggml_rms_norm(c,q,eps),w.qn);
        k=ggml_mul(c,ggml_rms_norm(c,k,eps),w.kn);
        auto ro=[&](tensor * t){return ggml_rope_ext(c,t,pos,nullptr,int(hd),GGML_ROPE_TYPE_NEOX,ctx_orig,rope,1.f,-1.f,1.f,32.f,1.f);};
        q=ro(q); k=ro(k);
        ggml_build_forward_expand(graph,q);
        ggml_build_forward_expand(graph,v);
        ggml_build_forward_expand(graph,k);
        ggml_build_forward_expand(graph,ggml_set_rows(c,w.ck,ggml_view_2d(c,k,hk,b,k->nb[2],0),ids));
        ggml_build_forward_expand(graph,ggml_set_rows(c,w.cv,ggml_view_2d(c,v,hk,b,v->nb[2],0),ids));
        auto * q4=ggml_view_4d(c,q,hd,nh,b,1,q->nb[1],q->nb[2],q->nb[3],0);
        auto cache_view=[&](tensor * t){return ggml_view_4d(c,t,hd,nk,a.kv,1,ggml_row_size(t->type,hd),ggml_row_size(t->type,hk),ggml_row_size(t->type,hk*a.kv),0);};
        auto * attn=ggml_flash_attn_ext(c,ggml_permute(c,q4,0,2,1,3),
            ggml_permute(c,cache_view(w.ck),0,2,1,3),ggml_permute(c,cache_view(w.cv),0,2,1,3),mask,1.f/std::sqrt(float(hd)),0.f,0.f);
        ggml_prec_set_acc(attn,GGML_PREC_F32);
        // Qwen3-32B has 8192 attention features but 5120 residual features.
        x=ggml_add(c,x,ggml_mul_mat(c,w.o,ggml_reshape_2d(c,attn,hq,b)));
        norm=ggml_mul(c,ggml_rms_norm(c,x,eps),w.fn);
        auto * gate=ggml_mul_mat(c,w.gate,norm);
        auto * up=ggml_mul_mat(c,w.up,norm);
        x=ggml_add(c,x,ggml_mul_mat(c,w.down,ggml_swiglu_split(c,gate,up)));
    }
    ggml_set_output(x);
    ggml_build_forward_expand(graph,x);
    // Use the real scheduler's backend graph_optimize pass before allocating.
    // CUDA fusion registers extra allocation lifetimes (e.g. gate/up/GLU).
    // A raw gallocr allocation skips those dependencies and is not safe here.
    // The API requires CPU as the last backend; we explicitly place every
    // node/input on CUDA and reject any split or node that would use CPU.
    std::cerr << "[GPU_STAGE] allocate CUDA graph" << std::endl;
    auto cpu_dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    require(cpu_dev!=nullptr,"scheduler requires CPU backend registration");
    ptr<ggml_backend,ggml_backend_free> cpu(ggml_backend_dev_init(cpu_dev,nullptr),ggml_backend_free);
    require(bool(cpu),"scheduler CPU registration failed");
    ggml_backend_t backends[]={bn,cpu.get()};
    ptr<ggml_backend_sched,ggml_backend_sched_free> sched(
        ggml_backend_sched_new(backends,nullptr,2,nodes*2,false,false),ggml_backend_sched_free);
    require(bool(sched),"GPU scheduler allocation failed");
    for(auto * t:{input,pos,ids,mask}) ggml_backend_sched_set_tensor_backend(sched.get(),t,bn);
    for(int i=0;i<ggml_graph_n_nodes(graph);++i) {
        auto * t=ggml_graph_node(graph,i);
        require(ggml_backend_supports_op(bn,t),std::string("CUDA unsupported operation: ")+ggml_op_name(t->op));
        ggml_backend_sched_set_tensor_backend(sched.get(),t,bn);
    }
    require(ggml_backend_sched_alloc_graph(sched.get(),graph),"GPU graph allocation failed");
    require(ggml_backend_sched_get_n_splits(sched.get())==1,"expected exactly one CUDA split");
    for(int i=0;i<ggml_graph_n_nodes(graph);++i)
        require(ggml_backend_sched_get_tensor_backend(sched.get(),ggml_graph_node(graph,i))==bn,"CPU graph node rejected");
    for(auto * t:{input,pos,ids,mask})
        require(ggml_backend_sched_get_tensor_backend(sched.get(),t)==bn,"CPU graph input rejected");
    std::cerr << "[GPU_STAGE] CUDA-only graph verified; nodes=" << ggml_graph_n_nodes(graph) << std::endl;
    std::vector<float> in(d*b),out(d*b);
    for(size_t i=0;i<in.size();++i) in[i]=.02f*std::sin(float(i%101));
    std::vector<int32_t> positions(b);
    std::vector<int64_t> indices(b);
    std::vector<ggml_fp16_t> masks(a.kv*b);
    for(int j=0;j<b;++j) {
        positions[j]=h+j; indices[j]=h+j;
        for(int i=0;i<a.kv;++i) masks[j*a.kv+i]=ggml_fp32_to_fp16(i<=h+j?0.f:-INFINITY);
    }
    auto prepare=[&](){
        ggml_backend_tensor_set(input,in.data(),0,in.size()*sizeof(float));
        ggml_backend_tensor_set(pos,positions.data(),0,positions.size()*sizeof(int32_t));
        ggml_backend_tensor_set(ids,indices.data(),0,indices.size()*sizeof(int64_t));
        ggml_backend_tensor_set(mask,masks.data(),0,masks.size()*sizeof(ggml_fp16_t));
        ggml_backend_synchronize(bn);
    };
    if(a.trace) {
        // Diagnostic per-op synchronization, not valid performance samples.
        ggml_backend_sched_set_eval_callback(sched.get(),[](ggml_tensor * t,bool ask,void *) {
            if(ask) std::cerr << "[GPU_STAGE_TRACE] begin " << ggml_op_name(t->op)
                             << " name=" << t->name << " shape=" << t->ne[0] << 'x' << t->ne[1] << 'x' << t->ne[2] << std::endl;
            else std::cerr << "[GPU_STAGE_TRACE] done " << ggml_op_name(t->op) << std::endl;
            return true;
        },nullptr);
        prepare();
        require(ggml_backend_sched_graph_compute_async(sched.get(),graph)==GGML_STATUS_SUCCESS,"CUDA trace failed");
        ggml_backend_synchronize(bn);
        std::cerr << "[GPU_STAGE_TRACE] PASS (no performance samples)" << std::endl;
        return 0;
    }
    std::vector<double> times;
    for(int r=-a.warmups;r<a.repeats;++r) {
        if(r<=0) std::cerr << "[GPU_STAGE] " << (r<0?"warmup":"measure") << " repeat=" << r << std::endl;
        // Refresh all synthetic inputs outside the measured interval.
        prepare();
        auto t=clock_type::now();
        auto status=ggml_backend_sched_graph_compute_async(sched.get(),graph);
        ggml_backend_synchronize(bn);
        require(status==GGML_STATUS_SUCCESS,"CUDA forward failed (no fallback)");
        if(r>=0) times.push_back(ms(t));
    }
    ggml_backend_tensor_get(x,out.data(),0,out.size()*sizeof(float));
    for(float v:out) require(std::isfinite(v),"non-finite output");
    std::cout<<"layers,batch,kv_total,history_tokens,repeats,median_ms,p90_ms,min_ms,max_ms,weight_bytes,kv_bytes,workspace_bytes,file_read_ms,weight_upload_ms\n"
             <<a.layers<<','<<b<<','<<a.kv<<','<<h<<','<<a.repeats<<','<<quantile(times,.5)<<','<<quantile(times,.9)<<','<<*std::min_element(times.begin(),times.end())<<','<<*std::max_element(times.begin(),times.end())<<','<<ggml_backend_buffer_get_size(wb.get())<<','<<ggml_backend_buffer_get_size(kb.get())<<','<<ggml_backend_sched_get_buffer_size(sched.get(),bn)<<','<<read_ms<<','<<upload_ms<<'\n';
    return 0;
}
int main(int argc,char **argv) {
    try { return run(parse(argc,argv)); }
    catch(const std::exception & e) { std::cerr<<"gpu-stage-bench: "<<e.what()<<'\n'; return 1; }
}
