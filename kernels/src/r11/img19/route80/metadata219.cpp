// Batch the immutable metadata comparison for a fixed-layout graph.
// This module only reads Tensor metadata. No operator dispatch, data read,
// memory write, pointer dereference, or CUDA API call.
#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#include <ATen/core/Tensor.h>
#include <array>
#include <cstdint>
#include <exception>
namespace {
constexpr int COUNT=192, DIM=8;
static_assert(sizeof(uint64_t)==sizeof(void*));
template<bool Detail> static PyObject* signature(PyObject*,PyObject* const* args,Py_ssize_t count){
    if(count<=0||count>COUNT)Py_RETURN_NONE;
    std::array<uint64_t,1+COUNT*(5+2*DIM)> buffer;
    uint64_t* z=buffer.data();
    *z++=static_cast<uint64_t>(count);
    try{
        for(Py_ssize_t i=0;i<count;i++){
            PyObject* item=args[i];
            if(!THPVariable_CheckExact(item))Py_RETURN_NONE;
            const at::Tensor& t=THPVariable_Unpack(item);
            if(!t.defined()||t.layout()!=at::kStrided||t.is_conj()||t.is_neg()||t.is_nested()||
               t.dim()<0||t.dim()>DIM||!(t.device().is_cpu()||t.device().is_cuda())||
               !t.has_storage()||!t.numel())Py_RETURN_NONE;
            auto address=reinterpret_cast<uintptr_t>(t.const_data_ptr());
            if(!address)Py_RETURN_NONE;
            *z++=address;
            if constexpr(Detail){
                *z++=static_cast<uint64_t>(t.scalar_type());
                *z++=static_cast<uint64_t>(t.device().type());
                *z++=static_cast<uint64_t>(int(t.device().index())+1);
                *z++=static_cast<uint64_t>(t.dim());
                for(auto d:t.sizes())*z++=static_cast<uint64_t>(d);
                for(auto d:t.strides())*z++=static_cast<uint64_t>(d);
            }
        }
    }catch(const std::exception&){Py_RETURN_NONE;}
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(buffer.data()),
         static_cast<Py_ssize_t>((z-buffer.data())*sizeof(uint64_t)));
}
PyMethodDef ops[]={
 {"layout",_PyCFunction_CAST(signature<true>),METH_FASTCALL,"Exact device, dtype, shape, stride, address."},
 {"addresses",_PyCFunction_CAST(signature<false>),METH_FASTCALL,"Ordered storage addresses."},
 {nullptr,nullptr,0,nullptr}
};
PyModuleDef definition={PyModuleDef_HEAD_INIT,"_p102_layout219",nullptr,-1,ops};
}
PyMODINIT_FUNC PyInit__p102_layout219(void){return PyModule_Create(&definition);}
