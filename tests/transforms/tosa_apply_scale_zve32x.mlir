// End-to-end TOSA rescale (32-bit/16-bit per-channel, signed and unsigned)
// preserves tosa.apply_scale through TOSA input conversion so both local
// llvm-cpu and coralnpu RISC-V Zve32x targets lower to 32-bit mulh/vmulh
// without 64-bit vector scalarization.
//
// RUN: rm -rf %t.llvmcpu %t.coralnpu && mkdir -p %t.llvmcpu %t.coralnpu
// RUN: iree-compile --mlir-disable-threading --iree-input-type=tosa \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-triple=riscv32-unknown-unknown-ilp32 \
// RUN:   --iree-llvmcpu-target-cpu=generic-rv32 \
// RUN:   --iree-llvmcpu-target-cpu-features=+m,+f,+zve32x,+zvl128b,+zbb \
// RUN:   --iree-llvmcpu-vscale-range=2,2 \
// RUN:   --iree-llvmcpu-disable-vector-peeling=true \
// RUN:   --iree-llvmcpu-number-of-threads=1 \
// RUN:   --iree-llvmcpu-link-static \
// RUN:   --iree-llvmcpu-link-embedded=false \
// RUN:   --iree-llvmcpu-static-library-output-path=%t.llvmcpu/out.o \
// RUN:   --iree-hal-dump-executable-intermediates-to=%t.llvmcpu \
// RUN:   %s -o %t.llvmcpu/out.vmfb
// RUN: FileCheck %s --check-prefix=CHECK-LLVMCPU < %t.llvmcpu/module_tosa_apply_scale_zve32x_linked_static.s
//
// RUN: iree-compile --mlir-disable-threading --iree-input-type=tosa \
// RUN:   --iree-hal-target-device=coralnpu \
// RUN:   --coralnpu-target-cpu-features=+m,+f,+zve32x,+zvl128b,+zbb \
// RUN:   --iree-hal-dump-executable-intermediates-to=%t.coralnpu \
// RUN:   %s -o %t.coralnpu/out.vmfb
// RUN: FileCheck %s --check-prefix=CHECK-CORALNPU-DW \
// RUN:   --implicit-check-not='csrr' --implicit-check-not=vslide \
// RUN:   --implicit-check-not='{{^[[:space:]]+mulh}}' \
// RUN:   < %t.coralnpu/module_dw_per_channel_dispatch_0_embedded_elf_riscv_32.s
// RUN: FileCheck %s --check-prefix=CHECK-CORALNPU-FC \
// RUN:   --implicit-check-not='csrr' --implicit-check-not=vslide \
// RUN:   < %t.coralnpu/module_fc_per_channel_dispatch_0_embedded_elf_riscv_32.s
// RUN: FileCheck %s --check-prefix=CHECK-CORALNPU-S16 \
// RUN:   --implicit-check-not='csrr' --implicit-check-not=vslide \
// RUN:   --implicit-check-not='{{^[[:space:]]+mulh}}' \
// RUN:   < %t.coralnpu/module_dw_scale16_dispatch_0_embedded_elf_riscv_32.s
// RUN: FileCheck %s --check-prefix=CHECK-CORALNPU-U8 \
// RUN:   --implicit-check-not='csrr' --implicit-check-not='{{^[[:space:]]+mulh}}' \
// RUN:   < %t.coralnpu/module_u8_rescale_dispatch_0_embedded_elf_riscv_32.s
// RUN: FileCheck %s --check-prefix=CHECK-CORALNPU-U8S16 \
// RUN:   --implicit-check-not='csrr' --implicit-check-not='{{^[[:space:]]+mulh}}' \
// RUN:   < %t.coralnpu/module_u8_scale16_zp0_dispatch_0_embedded_elf_riscv_32.s

// CHECK-LLVMCPU-LABEL: dw_per_channel_dispatch_0
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: vslide
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU: vmulh.vv
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: vslide
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU-LABEL: fc_per_channel_dispatch_0
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU: vmulh.vv
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU-LABEL: dw_scale16_dispatch_0
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: vslide
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU: vmulh.vv
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: vslide
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU-LABEL: u8_rescale_dispatch_0
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: vslide
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU: vmulh.vv
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: vslide
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU-LABEL: u8_scale16_zp0_dispatch_0
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: vslide
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU: vmulh.vv
// CHECK-LLVMCPU-NOT: csrr {{.*}}, vlenb
// CHECK-LLVMCPU-NOT: vslide
// CHECK-LLVMCPU-NOT: {{^[[:space:]]+mulh}}
// CHECK-LLVMCPU: .size u8_scale16_zp0_dispatch_0

// CHECK-CORALNPU-DW-LABEL: dw_per_channel_dispatch_0
// CHECK-CORALNPU-DW: vmulh.vv
// On coralnpu, the 1-row matvec tiles its output channel rescale to
// vector<1xi32>, lowering to a single 32-bit scalar mulh without scalarization.
// CHECK-CORALNPU-FC-LABEL: fc_per_channel_dispatch_0
// CHECK-CORALNPU-FC: mulh
// CHECK-CORALNPU-S16-LABEL: dw_scale16_dispatch_0
// CHECK-CORALNPU-S16: vmulh.vv
// CHECK-CORALNPU-U8-LABEL: u8_rescale_dispatch_0
// CHECK-CORALNPU-U8: vmulh.vv
// CHECK-CORALNPU-U8S16-LABEL: u8_scale16_zp0_dispatch_0
// CHECK-CORALNPU-U8S16: vmulh.vv

func.func @dw_per_channel(
    %input: tensor<1x1x17x48xi8>,
    %weight: tensor<1x2x48x1xi8>,
    %bias: tensor<48xi32>,
    %mult: tensor<48xi32>,
    %shift: tensor<48xi8>) -> tensor<1x1x16x48xi8> {
  %in_zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %w_zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %out_zp = "tosa.const"() <{values = dense<-128> : tensor<1xi8>}> : () -> tensor<1xi8>
  %conv = tosa.depthwise_conv2d %input, %weight, %bias, %in_zp, %w_zp
      pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32)
      : (tensor<1x1x17x48xi8>, tensor<1x2x48x1xi8>, tensor<48xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x16x48xi32>
  %in32_zp = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
  %res = tosa.rescale %conv, %mult, %shift, %in32_zp, %out_zp
      scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(true) input_unsigned(false) output_unsigned(false)
      : (tensor<1x1x16x48xi32>, tensor<48xi32>, tensor<48xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x16x48xi8>
  return %res : tensor<1x1x16x48xi8>
}

func.func @fc_per_channel(
    %input: tensor<1x1x1x96xi8>,
    %weight: tensor<48x1x1x96xi8>,
    %bias: tensor<48xi32>,
    %mult: tensor<48xi32>,
    %shift: tensor<48xi8>) -> tensor<1x1x1x48xi8> {
  %zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %mm = tosa.conv2d %input, %weight, %bias, %zp, %zp
      pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32)
      : (tensor<1x1x1x96xi8>, tensor<48x1x1x96xi8>, tensor<48xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x1x48xi32>
  %in32_zp = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
  %res = tosa.rescale %mm, %mult, %shift, %in32_zp, %zp
      scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(true) input_unsigned(false) output_unsigned(false)
      : (tensor<1x1x1x48xi32>, tensor<48xi32>, tensor<48xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x1x48xi8>
  return %res : tensor<1x1x1x48xi8>
}

func.func @dw_scale16(
    %input: tensor<1x1x17x48xi8>,
    %weight: tensor<1x2x48x1xi8>,
    %bias: tensor<48xi32>,
    %mult: tensor<48xi16>,
    %shift: tensor<48xi8>) -> tensor<1x1x16x48xi8> {
  %zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %conv = tosa.depthwise_conv2d %input, %weight, %bias, %zp, %zp
      pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32)
      : (tensor<1x1x17x48xi8>, tensor<1x2x48x1xi8>, tensor<48xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x16x48xi32>
  %in32_zp = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
  %res = tosa.rescale %conv, %mult, %shift, %in32_zp, %zp
      scale32(false) rounding_mode<SINGLE_ROUND> per_channel(true) input_unsigned(false) output_unsigned(false)
      : (tensor<1x1x16x48xi32>, tensor<48xi16>, tensor<48xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x16x48xi8>
  return %res : tensor<1x1x16x48xi8>
}

func.func @u8_rescale(
    %input: tensor<1x16x48xi8>,
    %mult: tensor<48xi32>,
    %shift: tensor<48xi8>) -> tensor<1x16x48xi8> {
  %zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %res = tosa.rescale %input, %mult, %shift, %zp, %zp
      scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(true) input_unsigned(true) output_unsigned(true)
      : (tensor<1x16x48xi8>, tensor<48xi32>, tensor<48xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x16x48xi8>
  return %res : tensor<1x16x48xi8>
}

func.func @u8_scale16_zp0(
    %input: tensor<1x16x48xi8>,
    %mult: tensor<48xi16>,
    %shift: tensor<48xi8>) -> tensor<1x16x48xi8> {
  %zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %res = tosa.rescale %input, %mult, %shift, %zp, %zp
      scale32(false) rounding_mode<SINGLE_ROUND> per_channel(true) input_unsigned(true) output_unsigned(true)
      : (tensor<1x16x48xi8>, tensor<48xi16>, tensor<48xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x16x48xi8>
  return %res : tensor<1x16x48xi8>
}
