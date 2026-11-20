/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "runtime/sim/fpga/simulator.h"

// CoralNPU hardware:
#include "hw_sim/coralnpu_simulator.h"
#include "sw/utils/nexus_loader/spi_master.h"

// System / libftdi1:
#include <ftdi.h>

// Standard library:
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <utility>

namespace {

// FTDI USB Vendor ID.
constexpr uint16_t kFtdiVid = 0x0403;
// FT4232H Quad High-Speed USB-to-MPSSE bridge Product ID.
constexpr uint16_t kFtdiPid = 0x6011;

// libftdi1-backed FTDI MPSSE transport for Nexus FPGA boards.
struct FtdiImpl final : public FtdiInterface {
  struct ftdi_context* ftdi = nullptr;

  // Allocates a new libftdi context.
  FtdiImpl() { ftdi = ftdi_new(); }

  FtdiImpl(const FtdiImpl&) = delete;
  FtdiImpl& operator=(const FtdiImpl&) = delete;

  ~FtdiImpl() override {
    if (ftdi) {
      CloseUsb();
      ftdi_free(ftdi);
    }
  }

  // Closes the USB device handle if open.
  void CloseUsb() {
    if (ftdi && ftdi->usb_dev != nullptr) {
      if (ftdi_usb_close(ftdi) < 0) {
        std::fprintf(stderr,
                     "[CoralNPU FPGA] Error: ftdi_usb_close failed: %s\n",
                     ftdi_get_error_string(ftdi));
      }
    }
  }

  // Opens the FT4232H interface for |serial| and configures MPSSE SPI mode.
  bool Connect(const char* serial) {
    if (!ftdi) {
      std::fprintf(stderr, "[CoralNPU FPGA] Error: ftdi_new failed.\n");
      return false;
    }

    if (ftdi_set_interface(ftdi, INTERFACE_A) < 0) {
      std::fprintf(stderr,
                   "[CoralNPU FPGA] Error: ftdi_set_interface failed: %s\n",
                   ftdi_get_error_string(ftdi));
      return false;
    }

    if (ftdi_usb_open_desc(ftdi, kFtdiVid, kFtdiPid, /*description=*/nullptr,
                           serial && *serial ? serial : nullptr) < 0) {
      std::fprintf(stderr,
                   "[CoralNPU FPGA] Error: ftdi_usb_open_desc failed: %s\n",
                   ftdi_get_error_string(ftdi));
      return false;
    }

    if (ftdi_set_bitmode(ftdi, /*bitmask=*/0, BITMODE_RESET) < 0) {
      std::fprintf(
          stderr,
          "[CoralNPU FPGA] Error: ftdi_set_bitmode (RESET) failed: %s\n",
          ftdi_get_error_string(ftdi));
      CloseUsb();
      return false;
    }

    if (ftdi_set_bitmode(ftdi, kDirMask, BITMODE_MPSSE) < 0) {
      std::fprintf(
          stderr,
          "[CoralNPU FPGA] Error: ftdi_set_bitmode (MPSSE) failed: %s\n",
          ftdi_get_error_string(ftdi));
      CloseUsb();
      return false;
    }

    const uint8_t init_cmd[] = {
        MPSSE_DISABLE_CLK_DIV_5,
        MPSSE_ENABLE_3PHASE_CLK,
        MPSSE_SET_TCK_DIVISOR,
        0x00,
        0x00,
        MPSSE_DISABLE_3PHASE_CLK,
        MPSSE_SET_DATA_BITS_LOW,
        kCsHigh,
        kDirMask,
    };
    if (write_data(init_cmd, sizeof(init_cmd)) !=
        static_cast<int>(sizeof(init_cmd))) {
      std::fprintf(
          stderr,
          "[CoralNPU FPGA] Error: failed to write MPSSE init command: %s\n",
          ftdi_get_error_string(ftdi));
      CloseUsb();
      return false;
    }

    return true;
  }

  int write_data(const uint8_t* buf, int size) override {
    return ftdi ? ftdi_write_data(ftdi, buf, size) : -1;
  }

  int read_data(uint8_t* buf, int size) override {
    return ftdi ? ftdi_read_data(ftdi, buf, size) : -1;
  }

  int purge_buffers() override { return ftdi ? ftdi_tcioflush(ftdi) : -1; }
};

}  // namespace

extern "C" __attribute__((visibility("default"))) CoralNPUSimulator*
coralnpu_simulator_fpga_create(void) {
  const char* serial = std::getenv("CORALNPU_FPGA_SERIAL");
  if (!serial || !*serial) {
    std::fprintf(stderr,
                 "[CoralNPU FPGA] Error: set CORALNPU_FPGA_SERIAL to the "
                 "board's FTDI serial (e.g. Nexus-FTDI-12).\n");
    return nullptr;
  }

  auto ftdi = std::make_unique<FtdiImpl>();
  if (!ftdi->Connect(serial)) {
    std::fprintf(stderr,
                 "[CoralNPU FPGA] Notice: FPGA device not connected "
                 "(serial: %s).\n",
                 serial);
    return nullptr;
  }

  return coralnpu::CreateFpgaSimulator(std::move(ftdi)).release();
}
