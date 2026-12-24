#pragma once
#if defined(__CUDACC__)
# define INLINE469 __host__ __device__ __forceinline__
#else
# define INLINE469 inline
#endif
namespace opt469 {
// Counts are positions in the already-predicted, 16-entry, bounded hint
// array. The first five remain owned by the attention output kernel.
struct Plan{int up_end,down_end,total,method,small,front,scale;};
INLINE469 Plan plan(int id){
    switch(id){
        case 1:return {8,9,10,1,1,1,0};
        case 2:return {11,5,12,1,1,0,0};
        case 3:return {8,8,10,1,1,1,0};
        case 4:return {8,8,10,1,1,0,0};
        case 5:return {8,8,10,1,1,1,1};
        case 6:return {8,8,10,2,1,1,0};
        case 7:return {9,6,10,1,1,1,0};
        case 8:return {9,6,10,2,1,0,0};
        case 9:return {10,5,10,1,1,0,1};
        case 10:return {8,5,10,1,1,1,0};
        case 11:return {10,10,12,1,1,1,0};
        case 12:return {10,10,12,1,1,0,0};
        case 13:return {10,10,12,1,1,1,1};
        case 14:return {10,10,12,2,1,1,0};
        case 15:return {11,6,12,1,1,1,0};
        case 16:return {11,6,12,2,1,0,0};
        case 17:return {12,5,12,1,1,0,1};
        case 18:return {10,5,12,1,1,1,0};
        case 19:return {11,11,14,1,1,1,0};
        case 20:return {11,11,14,1,1,0,0};
        case 21:return {11,11,14,1,1,1,1};
        case 22:return {11,11,14,2,1,1,0};
        case 23:return {13,6,14,1,1,1,0};
        case 24:return {13,6,14,2,1,0,0};
        case 25:return {14,5,14,1,1,0,1};
        case 26:return {11,5,14,1,1,1,0};
        case 27:return {13,13,16,1,1,1,0};
        case 28:return {13,13,16,1,1,0,0};
        case 29:return {13,13,16,1,1,1,1};
        case 30:return {13,13,16,2,1,1,0};
        case 31:return {15,6,16,1,1,1,0};
        case 32:return {15,6,16,2,1,0,0};
        case 33:return {16,5,16,1,1,0,1};
        case 34:return {13,5,16,1,1,1,0};
        case 35:return {8,8,9,1,1,1,0};
        case 36:return {7,7,8,1,1,1,0};
        default:return {10,10,12,1,1,1,0};
    }
}
struct Band{int start,end,span,stride;};
INLINE469 Band get(Plan p,int late,int group){
    if(group==2){
        bool down=late==p.scale;
        return down?Band{0,p.total,25600,25600}:Band{0,p.total,51200,51200};
    }
    int edge=group?p.down_end:p.up_end;
    return {late?edge:5,late?p.total:edge,group?737280:(p.small?1474560:1638400),group?819200:1638400};
}
INLINE469 int position(Plan p,int group,int offset){
    return group==0&&p.small?offset+(offset/4608)*512:offset;
}
}
#undef INLINE469
