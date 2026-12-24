#pragma once
#include <cstdint>
#include <cstddef>
constexpr int NR=8,MT=48,WIDTH=131072;
struct alignas(128) Word { unsigned long long v; unsigned long long pad[15]; };
struct alignas(4096) Region {
    Word enter[MT][NR], exit[MT], fault[NR];
    alignas(4096) unsigned char inputs[NR][WIDTH];
    alignas(4096) unsigned char output[WIDTH];
};
struct Plan {
 int nr;
 int nw;
 int send;     // >0 sender CTAs, 0 uses the stream DMA.
 int recv;     // receiver CTAs or zero for a pure-GPU operation
 int threads;
 int algorithm;
 int tuning;
};
extern "C" void* wave_open(void *base,Plan plan,int aff);
extern "C" void wave_close(void *p);
