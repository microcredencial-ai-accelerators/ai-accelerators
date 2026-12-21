#include <sycl/sycl.hpp>
#include <sycl/ext/intel/fpga_extensions.hpp>
#include <iostream>
using namespace sycl;
class PA; class PB; class PC; class Add;
using A = ext::intel::experimental::pipe<PA,int,4>;
using B = ext::intel::experimental::pipe<PB,int,4>;
using C = ext::intel::experimental::pipe<PC,int,4>;
struct K { void operator()() const { C::write(A::read()*3 + B::read()); } };
int main(){
#if FPGA_SIMULATOR
  auto s = ext::intel::fpga_simulator_selector_v;
#elif FPGA_HARDWARE
  auto s = ext::intel::fpga_selector_v;
#else
  auto s = ext::intel::fpga_emulator_selector_v;
#endif
  queue q(s); A::write(q,5); B::write(q,7); q.single_task<Add>(K{});
  int r=C::read(q); std::cout<<"result "<<r<<(r==22?" OK":" BAD")<<std::endl; return r!=22; }
