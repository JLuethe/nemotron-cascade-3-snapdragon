// Single model, one scheduler, one cache bank per projection. Not a ggml ABI.
struct expert_bank {
    const void *base;
    unsigned char *data;
    size_t stride;
    float scores[128];
    int slots[16];
    int map[128];
    unsigned hits, loads;
};
static struct expert_bank banks[2];
static void cache_report(void) {
    for(int j=0;j<2;j++) {
        struct expert_bank *b=&banks[j];
        fprintf(stderr,"resident %d %u %u %zu\n",j,b->hits,b->loads,b->stride);
        free(b->data);
    }
}
static struct expert_bank *bank_for(const struct ggml_tensor *t,const struct ggml_tensor *ids) {
    if (ids->ne[1]!=1 || ids->ne[0]!=6 || t->ne[2]!=128 || !getenv("CASCADE_BANK")) return NULL;
    if (!strcmp(t->name,"blk.47.ffn_up_exps.weight")) return &banks[0];
    if (!strcmp(t->name,"blk.47.ffn_down_exps.weight")) return &banks[1];
    return NULL;
}
static void prepare_bank(struct expert_bank *b, const struct ggml_tensor *t, const int64_t *rows) {
    if (!b->data) {
        GGML_ASSERT(ggml_is_contiguous(t) && t->nb[2] <= 4*1024*1024);
        b->stride=t->nb[2];
        b->base=t->data;
        b->data=aligned_alloc(64,b->stride*16);
        GGML_ASSERT(b->data);
        for(int j=0;j<16;j++) b->slots[j]=-1;
        for(int j=0;j<128;j++) b->map[j]=-1;
        if (b==banks) atexit(cache_report);
    }
    GGML_ASSERT(t->data==b->base && t->nb[2]==b->stride);
    for(int e=0;e<128;e++) b->scores[e]=0.85f*b->scores[e]+(rows[e]>0);
    for(int e=0;e<128;e++) if(rows[e]) {
        if (b->map[e]>=0) { ++b->hits; continue; }
        int choice=-1;
        for(int j=0;j<16;j++) {
            int k=b->slots[j];
            if (k<0) { choice=j; break; }
            if (!rows[k] && (choice<0 || b->scores[k]<b->scores[b->slots[choice]])) choice=j;
        }
        GGML_ASSERT(choice>=0);
        if(b->slots[choice]>=0) b->map[b->slots[choice]]=-1;
        memcpy(b->data+choice*b->stride,(const char*)t->data+e*b->stride,b->stride);
        b->slots[choice]=e;
        b->map[e]=choice;
        ++b->loads;
    }
}
