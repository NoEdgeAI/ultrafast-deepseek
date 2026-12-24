#pragma once
#include <stdint.h>
#include <stddef.h>
struct alignas(128) Cell { uint64_t value; uint64_t pad[15]; };
constexpr int NRANK=8, MAX_NT=32, HDR=16384;
struct Flags {
    Cell ready[NRANK], done[MAX_NT], fence[2][NRANK], error;
};
static_assert(sizeof(Flags)<=HDR);
extern "C" void* cpu_start(void* h,int stride,int n,int affinity,int policy);
extern "C" void cpu_release(void* h);
