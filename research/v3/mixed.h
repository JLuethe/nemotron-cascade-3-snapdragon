// Private b12973 probe. Route only original V2b IQ4_NL tensors in a single model.
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "routes.h"
static char *mixed_data;
static unsigned long routed, native;
static void __attribute__((constructor)) mixed_open(void) {
    if (!getenv("CASCADE_MIXED")) return;
    int fd=open("results/v3/mixed/weights.bin",O_RDONLY);
    struct stat sb;
    GGML_ASSERT(fd>=0 && fstat(fd,&sb)==0 && sb.st_size==459604992);
    mixed_data=mmap(NULL,sb.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    GGML_ASSERT(mixed_data!=MAP_FAILED);
    close(fd);
}
static void __attribute__((destructor)) mixed_close(void) {
    if (mixed_data) {
        fprintf(stderr,"mixed routed %lu native %lu\n",routed,native);
        munmap((void *)mixed_data,459604992);
    }
}
static const int *route_for(const struct ggml_tensor *src) {
    if(!mixed_data || src->type!=GGML_TYPE_IQ4_NL || src->ne[2]!=128) return NULL;
    for(size_t i=0;i<sizeof(routes)/sizeof(routes[0]);i++){
        if(!strcmp(routes[i].name,src->name)){
            GGML_ASSERT(src->ne[0]==routes[i].width && src->ne[0]*src->ne[1]==2688*1856);
            GGML_ASSERT(ggml_is_contiguous(src) && type_traits_cpu[GGML_TYPE_Q5_0].vec_dot_type==GGML_TYPE_Q8_0);
            return routes[i].slots;
        }
    }
    return NULL;
}
