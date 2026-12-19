// AArch64 little-endian Q5_0 x Q8_0 trial for llama.cpp 59b7165.
// Build with -O3 -fPIC -shared -march=armv8.6-a+dotprod.
#include <arm_neon.h>
#include <assert.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>

static inline float32x4_t block(float32x4_t sum, const uint8_t *x, const uint8_t *y) {
    const uint8x16_t idx = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
    const uint8x16_t bits = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    // Four sign bytes followed by 16 packed nibble pairs.
    uint8x16_t h=vld1q_u8(x+2), q=vld1q_u8(x+6);
    uint8x16_t a=vtstq_u8(vqtbl1q_u8(h,idx),bits);
    uint8x16_t b=vtstq_u8(vqtbl1q_u8(h,vaddq_u8(idx,vdupq_n_u8(2))),bits);
    uint8x16_t lo=vorrq_u8(vandq_u8(q,vdupq_n_u8(15)),vbicq_u8(vdupq_n_u8(240),a));
    uint8x16_t hi=vorrq_u8(vshrq_n_u8(q,4),vbicq_u8(vdupq_n_u8(240),b));
    int32x4_t dot=vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u8(lo),vld1q_s8((const int8_t*)y+2));
    dot=vdotq_s32(dot,vreinterpretq_s8_u8(hi),vld1q_s8((const int8_t*)y+18));
    __fp16 dx,dy;
    memcpy(&dx,x,2); memcpy(&dy,y,2);
    return vfmaq_n_f32(sum,vcvtq_f32_s32(dot),(float)dx*(float)dy);
}

void ggml_vec_dot_q5_0_q8_0(int n,float *s,size_t bs,const void *vx,size_t bx,const void *vy,size_t by,int nrc){
    assert(nrc==1 && n%32==0);
    const uint8_t *x=vx,*y=vy;
    float32x4_t a=vdupq_n_f32(0),b=a;
    for (;n>=64;n-=64,x+=44,y+=68){
        a=block(a,x,y);
        b=block(b,x+22,y+34);
    }
    if(n) a=block(a,x,y);
    *s=vaddvq_f32(vaddq_f32(a,b));
}
