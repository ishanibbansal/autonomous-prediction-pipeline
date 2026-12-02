#pragma once

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace prediction {

/// Incremental SHA-256. Used to identify the verified ONNX artifact. This is not
/// a general crypto API.
class Sha256 {
 public:
  Sha256() { reset(); }

  void reset() {
    length_bits_ = 0;
    buffer_used_ = 0;
    state_ = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
              0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  }

  void update(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    length_bits_ += static_cast<std::uint64_t>(size) * 8U;
    while (size > 0U) {
      const std::size_t space = 64U - buffer_used_;
      const std::size_t take = size < space ? size : space;
      for (std::size_t index = 0; index < take; ++index) {
        buffer_[buffer_used_ + index] = bytes[index];
      }
      buffer_used_ += take;
      bytes += take;
      size -= take;
      if (buffer_used_ == 64U) {
        compress(buffer_.data());
        buffer_used_ = 0;
      }
    }
  }

  std::array<std::uint8_t, 32> digest() const {
    Sha256 copy = *this;
    return copy.finish();
  }

  std::string hex_digest() const {
    const std::array<std::uint8_t, 32> bytes = digest();
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const std::uint8_t byte : bytes) {
      out << std::setw(2) << static_cast<unsigned>(byte);
    }
    return out.str();
  }

 private:
  static std::uint32_t rotr(std::uint32_t value, std::uint32_t count) {
    return (value >> count) | (value << (32U - count));
  }

  void compress(const std::uint8_t* block) {
    static constexpr std::uint32_t kConstants[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
        0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
        0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
        0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
        0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
        0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
        0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
        0xc67178f2U};
    std::uint32_t words[64];
    for (std::size_t index = 0; index < 16U; ++index) {
      words[index] = (static_cast<std::uint32_t>(block[index * 4U]) << 24U) |
                     (static_cast<std::uint32_t>(block[index * 4U + 1U]) << 16U) |
                     (static_cast<std::uint32_t>(block[index * 4U + 2U]) << 8U) |
                     static_cast<std::uint32_t>(block[index * 4U + 3U]);
    }
    for (std::size_t index = 16; index < 64U; ++index) {
      const std::uint32_t s0 = rotr(words[index - 15U], 7U) ^ rotr(words[index - 15U], 18U) ^
                               (words[index - 15U] >> 3U);
      const std::uint32_t s1 = rotr(words[index - 2U], 17U) ^ rotr(words[index - 2U], 19U) ^
                               (words[index - 2U] >> 10U);
      words[index] = words[index - 16U] + s0 + words[index - 7U] + s1;
    }
    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];
    for (std::size_t index = 0; index < 64U; ++index) {
      const std::uint32_t s1 = rotr(e, 6U) ^ rotr(e, 11U) ^ rotr(e, 25U);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = h + s1 + ch + kConstants[index] + words[index];
      const std::uint32_t s0 = rotr(a, 2U) ^ rotr(a, 13U) ^ rotr(a, 22U);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = s0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  void append_byte(std::uint8_t byte) {
    buffer_[buffer_used_] = byte;
    ++buffer_used_;
    if (buffer_used_ == 64U) {
      compress(buffer_.data());
      buffer_used_ = 0;
    }
  }

  std::array<std::uint8_t, 32> finish() {
    // Length is the original message, not the padding that follows it.
    const std::uint64_t message_bits = length_bits_;
    append_byte(0x80U);
    while (buffer_used_ != 56U) {
      append_byte(0);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
      append_byte(static_cast<std::uint8_t>((message_bits >> static_cast<unsigned>(shift)) & 0xffU));
    }
    std::array<std::uint8_t, 32> out{};
    for (std::size_t index = 0; index < 8U; ++index) {
      out[index * 4U] = static_cast<std::uint8_t>((state_[index] >> 24U) & 0xffU);
      out[index * 4U + 1U] = static_cast<std::uint8_t>((state_[index] >> 16U) & 0xffU);
      out[index * 4U + 2U] = static_cast<std::uint8_t>((state_[index] >> 8U) & 0xffU);
      out[index * 4U + 3U] = static_cast<std::uint8_t>(state_[index] & 0xffU);
    }
    return out;
  }

  std::array<std::uint32_t, 8> state_{};
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t buffer_used_{0};
  std::uint64_t length_bits_{0};
};

inline std::string sha256_hex(const std::string& bytes) {
  Sha256 hasher;
  hasher.update(bytes.data(), bytes.size());
  return hasher.hex_digest();
}

inline std::string sha256_file(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("sha256_file cannot open " + path);
  }
  Sha256 hasher;
  std::vector<char> chunk(1024U * 1024U);
  while (stream) {
    stream.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    const auto count = stream.gcount();
    if (count > 0) {
      hasher.update(chunk.data(), static_cast<std::size_t>(count));
    }
  }
  if (stream.bad()) {
    throw std::runtime_error("sha256_file failed while reading " + path);
  }
  return hasher.hex_digest();
}

}  // namespace prediction
